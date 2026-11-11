import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write as wavfile_write
import keyboard
import threading
import pyautogui
import pyperclip
from gui_app import RecordingIndicatorGUI
from audio_recorder import AudioRecorder
from recording_history import history_manager
from conversation_pipeline import process_conversation_transcription
import os # Import os module for path manipulation
from datetime import datetime
import json
import time
import winsound # Import winsound
from pathlib import Path
from subtitle_pipeline import (
    SubtitleJobOptions,
    create_subtitle_outputs,
    transcribe_with_subtitle_timestamps,
)

# --- Load transcription times from JSON file ---
TRANSCRIPTION_TIMES_FILE = "transcription_times.json"
FILE_SIZE_RANGES = ["0-1MB", "1-2MB", "2-5MB", "5-10MB", "10+MB"]
DEFAULT_ESTIMATE_SECONDS_PER_MB = 60  # Conservative initial estimate
PROJECT_DIRECTORY = Path(__file__).resolve().parent
BATCH_OUTPUT_DIRECTORY = PROJECT_DIRECTORY / "outputs"

def load_transcription_times():
    try:
        with open(TRANSCRIPTION_TIMES_FILE, "r") as f:
            data = json.load(f)
            if not isinstance(data, dict):
                return {range: [] for range in FILE_SIZE_RANGES}
            normalized = dict(data)
            for range_key in FILE_SIZE_RANGES:
                value = data.get(range_key, [])
                if isinstance(value, list):
                    normalized[range_key] = value
                elif value is None:
                    normalized[range_key] = []
                else:
                    normalized[range_key] = [value]
            return normalized
    except FileNotFoundError:
        return {range: [] for range in FILE_SIZE_RANGES}
    except json.JSONDecodeError:
        print("Error decoding transcription_times.json. Using default values.")
        return {range: [] for range in FILE_SIZE_RANGES}

def save_transcription_times(data):
    with open(TRANSCRIPTION_TIMES_FILE, "w") as f:
        json.dump(data, f, indent=4)

transcription_times = load_transcription_times()

# --- GUI Setup ---
def transcribe_audio_file_from_gui(file_path):
    """Transcribes the selected audio file when called from the GUI."""
    if os.path.exists(file_path):
        gui.log_message(f"GUI requested transcription of {file_path}")
        # Start transcription in a new thread to keep GUI responsive
        threading.Thread(target=lambda: _transcribe_and_update_gui(file_path, paste_to_cursor=False), daemon=True).start()
    else:
        gui.log_message(f"Error: {file_path} not found.")


def batch_transcribe_audio_files_from_gui(file_paths):
    """Queues selected files for sequential transcription in a background thread."""
    existing_files = [file_path for file_path in file_paths if os.path.isfile(file_path)]
    missing_files = len(file_paths) - len(existing_files)

    if missing_files:
        gui.log_message(f"Skipped {missing_files} file(s) that could not be found.")
    if not existing_files:
        gui.log_message("No valid audio files selected for batch transcription.")
        return

    gui.log_message(f"Added {len(existing_files)} file(s) to the transcription queue.")
    threading.Thread(
        target=lambda: _transcribe_batch_and_update_gui(existing_files),
        daemon=True,
    ).start()

def subtitle_video_from_gui(request):
    """Starts a timestamped subtitle/export job requested by the GUI."""
    video_path = request.get("video_path", "")
    if not os.path.isfile(video_path):
        gui.show_subtitle_error(f"Video not found: {video_path}")
        return
    threading.Thread(
        target=lambda: _create_video_subtitles(request), daemon=True
    ).start()


def preview_subtitle_pause_cuts(audio_path):
    """Return word timestamps so the editor can preview the exact cut plan."""
    if pipe is None:
        raise RuntimeError("The transcription model has not finished loading yet.")
    return transcribe_with_subtitle_timestamps(pipe, audio_path)


gui = RecordingIndicatorGUI(
    transcribe_callback=transcribe_audio_file_from_gui,
    batch_transcribe_callback=batch_transcribe_audio_files_from_gui,
    subtitle_callback=subtitle_video_from_gui,
    subtitle_preview_callback=preview_subtitle_pause_cuts,
)
# GUI will be run in the main thread

# --- Audio Recording Setup ---
current_model_id = "openai/whisper-large-v3"

def play_sound(filename):
    """Plays a WAV file using winsound."""
    try:
        winsound.PlaySound(filename, winsound.SND_FILENAME | winsound.SND_ASYNC)
    except Exception as e:
        gui.log_message(f"Could not play sound {filename}: {e}")

recorder = AudioRecorder(target_sample_rate=16000)
active_recording_entry_id = None
sample_rate = 16000

def is_recording():
    return recorder.is_recording

def on_hotkey():
    if recorder.is_recording:
        stop_recording()
    else:
        start_recording()

def start_recording():
    global active_recording_entry_id
    if not recorder.is_recording:
        play_sound("on.wav")
        mode = gui.get_recording_mode()
        entry_id = f"rec_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        active_recording_entry_id = entry_id
        
        history_manager.add_entry(
            entry_id=entry_id,
            mode=mode,
            duration=0,
            audio_path="",
            model=current_model_id,
            status="recording",
        )
        
        recorder.start_recording(mode=mode)
        gui.update_recording_ui(True)
        gui.log_message(f"Recording started ({mode.upper()} mode)... Press hotkey or Stop to finish.")

def stop_recording():
    global active_recording_entry_id
    if recorder.is_recording:
        play_sound("off.wav")
        gui.log_message("Recording stopped. Saving audio tracks...")
        gui.update_recording_ui(False)
        
        rec_data = recorder.stop_recording(filename_prefix=active_recording_entry_id)
        if not rec_data:
            gui.log_message("No audio captured.")
            return

        duration = rec_data.get("duration", 0)
        mixed_path = rec_data.get("mixed_path") or rec_data.get("audio_path")
        mic_path = rec_data.get("mic_path")
        desktop_path = rec_data.get("desktop_path")
        mode = rec_data.get("mode", "mic")
        
        history_manager.update_entry(
            active_recording_entry_id,
            duration=duration,
            audio_path=mixed_path,
            mic_path=mic_path,
            desktop_path=desktop_path,
            status="transcribing" if gui.get_auto_transcribe() else "recorded",
        )
        gui.log_message(f"Saved audio ({duration:.1f}s): {mixed_path}")
        
        if gui.history_window and gui.history_window.winfo_exists():
            gui.history_window._refresh_list()
            
        if gui.get_auto_transcribe():
            threading.Thread(
                target=lambda: _process_recording_job(active_recording_entry_id, rec_data),
                daemon=True,
            ).start()

def _process_recording_job(entry_id, rec_data):
    """Processes automatic transcription for single or dual conversation tracks."""
    gui.set_ui_enabled(False)
    gui.set_status("transcribing")
    gui.log_message(f"Auto-transcribing {entry_id} with {current_model_id}...")
    try:
        if pipe is None:
            raise RuntimeError("Transcription model has not finished loading.")

        mode = rec_data.get("mode", "mic")
        if mode == "both":
            mic_p = rec_data.get("mic_path")
            desk_p = rec_data.get("desktop_path")
            spk_count = gui.get_remote_speakers_count()

            result = process_conversation_transcription(
                transcribe_fn=transcribe_to_chunks,
                mic_audio_path=mic_p,
                desktop_audio_path=desk_p,
                remote_speaker_count=spk_count,
                log=gui.log_message,
            )

            history_manager.set_transcript_result(
                entry_id,
                segments=result["segments"],
                full_text=result["full_text"],
                speaker_map=result["speaker_map"],
                model_used=current_model_id,
            )

            gui.set_transcription_result(result["full_text"])
            gui.log_message("Conversation transcription and speaker diarization complete!")
            if gui.auto_copy_var.get():
                pyperclip.copy(result["full_text"])
                gui.log_message("Copied conversation to clipboard.")
        else:
            audio_p = rec_data.get("audio_path") or rec_data.get("mixed_path")
            segments = transcribe_to_chunks(audio_p)
            full_text = " ".join([s["text"] for s in segments if s.get("text")])

            history_manager.set_transcript_result(
                entry_id,
                segments=segments,
                full_text=full_text,
                model_used=current_model_id,
            )
            gui.set_transcription_result(full_text)
            gui.log_message("Transcription complete!")
            if gui.auto_copy_var.get():
                pyperclip.copy(full_text)
                gui.log_message("Copied text to clipboard.")

    except Exception as e:
        gui.log_message(f"Transcription error: {e}")
        history_manager.update_entry(entry_id, status="error", error=str(e))
    finally:
        gui.set_status("idle")
        gui.set_ui_enabled(True)
        if gui.history_window and gui.history_window.winfo_exists():
            gui.history_window._refresh_list()

def transcribe_to_chunks(audio_path):
    """Extracts timestamped chunks using the active transcription model."""
    if pipe is None:
        raise RuntimeError("Model not loaded.")
    try:
        res = pipe(audio_path, return_timestamps=True, chunk_length_s=30, batch_size=1)
        chunks = res.get("chunks", [])
        if chunks:
            segments = []
            for c in chunks:
                ts = c.get("timestamp")
                start = float(ts[0]) if (ts and ts[0] is not None) else 0.0
                end = float(ts[1]) if (ts and len(ts) > 1 and ts[1] is not None) else start + 1.5
                text = c.get("text", "").strip()
                if text:
                    segments.append({"start": start, "end": end, "text": text})
            if segments:
                return segments
        text = res.get("text", "").strip()
        return [{"start": 0.0, "end": 1.0, "text": text}] if text else []
    except Exception:
        res = pipe(audio_path)
        text = res.get("text", "").strip()
        return [{"start": 0.0, "end": 1.0, "text": text}] if text else []

def on_retranscribe_from_history(entry):
    def worker():
        rec_data = {
            "mode": entry.get("mode", "mic"),
            "mic_path": entry.get("mic_path"),
            "desktop_path": entry.get("desktop_path"),
            "audio_path": entry.get("audio_path"),
            "mixed_path": entry.get("audio_path"),
        }
        _process_recording_job(entry.get("id"), rec_data)
    threading.Thread(target=worker, daemon=True).start()

gui.set_stop_callback(stop_recording)
gui.set_toggle_recording_callback(on_hotkey)
gui.set_retranscribe_callback(on_retranscribe_from_history)

# --- Streaming Logic ---
import queue

# Queue for streaming chunks to prevent thread pile-up
streaming_queue = queue.Queue()

def streaming_worker():
    """Background thread that chunks audio and puts paths into a queue."""
    global is_recording, audio_data
    
    first_chunk_duration = 2 # Faster first response
    regular_chunk_duration = 5
    
    chunk_duration = first_chunk_duration
    last_chunk_index = 0
    is_first_chunk = True
    
    gui.log_message("Stream worker started.")
    
    # Start the consumer thread
    threading.Thread(target=streaming_consumer, daemon=True).start()
    
    next_process_time = time.time() + chunk_duration

    while is_recording:
        # Sleep in small increments to respond to stop_recording quicker
        while time.time() < next_process_time and is_recording:
            time.sleep(0.1)
        
        # Snapshot current audio data
        current_data = list(audio_data) # Copy list reference
        total_blocks = len(current_data)
        
        if total_blocks > last_chunk_index:
            new_blocks = current_data[last_chunk_index:]
            last_chunk_index = total_blocks
            
            if new_blocks:
                try:
                    chunk_array = np.concatenate(new_blocks, axis=0)
                    temp_chunk_file = f"temp_chunk_{int(time.time())}.wav"
                    wavfile_write(temp_chunk_file, sample_rate, chunk_array)
                    
                    # Put chunk path into queue
                    streaming_queue.put(temp_chunk_file)
                    
                except Exception as e:
                    print(f"Streaming Chunk Error: {e}")
        
        # Update scheduling
        if is_first_chunk:
            chunk_duration = regular_chunk_duration
            is_first_chunk = False
        next_process_time = time.time() + chunk_duration

    # --- Flush remaining audio on stop ---
    # When is_recording becomes False, we might have leftover audio since the last chunk.
    current_data = list(audio_data)
    total_blocks = len(current_data)
    if total_blocks > last_chunk_index:
        new_blocks = current_data[last_chunk_index:]
        if new_blocks:
            gui.log_message("Flushing final streaming chunk...")
            try:
                chunk_array = np.concatenate(new_blocks, axis=0)
                temp_chunk_file = f"temp_chunk_flush_{int(time.time())}.wav"
                wavfile_write(temp_chunk_file, sample_rate, chunk_array)
                streaming_queue.put(temp_chunk_file)
            except Exception as e:
                print(f"Streaming Flush Error: {e}")


def streaming_consumer():
    """Consumer thread that processes chunks sequentially from the queue."""
    while True: 
        try:
            # Block until an item is available, with timeout to check for exit
            chunk_path = streaming_queue.get(timeout=2) 
        except queue.Empty:
            if not is_recording and streaming_queue.empty():
                 break # Exit if recording stopped and queue is empty
            continue

        if chunk_path is None: continue

        _transcribe_chunk(chunk_path)
        streaming_queue.task_done()

def _transcribe_chunk(chunk_path):
    """Transcribes a single chunk and updates GUI without clearing text."""
    try:
        if pipe is None: 
            # If pipe isn't ready, just delete the chunk to prevent buildup
             try: os.remove(chunk_path)
             except: pass
             return
        
        # Load and transcribe
        import librosa 
        
        # Pipe can take filename directly
        result = pipe(chunk_path, return_timestamps=True)
        text = result['text'].strip()
        
        if text:
            gui.set_transcription_result(text)  # This appends by default
            
            # Paste words one by one if not focused on the app
            if not gui.is_transcription_text_focused():
                words = text.split()
                
                # Adaptive speed: If queue has pending items, speed up significantly
                queue_size = streaming_queue.qsize()
                base_delay = 0.05
                if queue_size > 0:
                     base_delay = 0.005 # 10x faster if we are lagging behind
                
                for word in words:
                    try:
                        pyperclip.copy(word)
                        # specialized paste for stability
                        pyautogui.hotkey('ctrl', 'v')
                        
                        # Only sleep if we aren't rushing
                        if base_delay > 0.01:
                             time.sleep(base_delay) # Small buffer for paste to register
                        else:
                             time.sleep(0.001) # Minimal sleep to prevent UI freeze
                             
                        pyautogui.write(" ")
                        
                        if base_delay > 0.01:
                            time.sleep(base_delay) # Delay between words for effect
                            
                    except Exception as paste_e:
                        print(f"Paste error: {paste_e}")
            
        # Cleanup
        try:
            os.remove(chunk_path)
        except: pass
        
    except Exception as e:
        print(f"Chunk Transcription Failed: {e}")

def _transcribe_and_update_gui(audio_filepath, paste_to_cursor=False, write_to_file=True):
    """Helper function to run transcription and update GUI."""
    gui.set_ui_enabled(False)
    gui.set_status("transcribing") # Add a new status for transcribing if needed, or use loading
    gui.update_progress(0) # Reset progress bar at the start of transcription
    try:
        transcribe_audio(audio_filepath, paste_to_cursor=paste_to_cursor, write_to_file=write_to_file, progress_callback=gui.update_progress)
    finally:
        gui.set_status("idle")
        gui.set_ui_enabled(True)
        gui.update_progress(0) # Reset progress bar after transcription is done
        gui.set_eta_seconds(None)


def _batch_output_paths(audio_filepaths):
    """Create unique output paths without overwriting previous batch results."""
    BATCH_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    planned_paths = set()
    output_paths = []

    for audio_filepath in audio_filepaths:
        base_name = Path(audio_filepath).stem
        candidate = BATCH_OUTPUT_DIRECTORY / f"{base_name}.txt"
        suffix = 2
        while candidate in planned_paths or candidate.exists():
            candidate = BATCH_OUTPUT_DIRECTORY / f"{base_name} ({suffix}).txt"
            suffix += 1
        planned_paths.add(candidate)
        output_paths.append(candidate)

    return output_paths


def _transcribe_batch_and_update_gui(audio_filepaths):
    """Process each selected file sequentially and save its transcript in outputs/."""
    gui.set_ui_enabled(False)
    gui.set_status("transcribing")
    gui.update_progress(0)

    try:
        output_paths = _batch_output_paths(audio_filepaths)
        total_files = len(audio_filepaths)
        for index, (audio_filepath, output_path) in enumerate(zip(audio_filepaths, output_paths), start=1):
            gui.log_message(f"Queue {index}/{total_files}: transcribing {audio_filepath}")

            def update_batch_progress(file_progress, completed=index - 1):
                overall_progress = int(((completed + (file_progress / 100)) / total_files) * 100)
                gui.update_progress(overall_progress)

            transcribe_audio(
                audio_filepath,
                paste_to_cursor=False,
                write_to_file=True,
                progress_callback=update_batch_progress,
                output_text_filename=output_path,
            )
    finally:
        gui.set_status("idle")
        gui.set_ui_enabled(True)
        gui.update_progress(0)
        gui.set_eta_seconds(None)

def _create_video_subtitles(request):
    """Transcribes a video's audio, builds subtitle files, and optionally burns them in."""
    gui.set_ui_enabled(False)
    gui.set_status("subtitling")
    gui.update_progress(0)
    try:
        if pipe is None:
            raise RuntimeError("The transcription model has not finished loading yet.")

        request = dict(request)
        preview_transcript = request.pop("_pause_preview_transcript", None)
        options = SubtitleJobOptions(**request)

        def transcribe_for_subtitles(audio_path):
            if isinstance(preview_transcript, dict):
                gui.log_message("Using the speech analysis already verified in the cut preview...")
                result = preview_transcript
            else:
                gui.log_message("Generating word-level timestamps with Whisper...")
                result = transcribe_with_subtitle_timestamps(
                    pipe,
                    audio_path,
                    log=gui.log_message,
                    progress=lambda value: gui.update_progress(8 + int(value * 0.5)),
                )
            text = result.get("text", "").strip()
            if text:
                gui.set_transcription_result(text)
            return result

        def update_subtitle_progress(value):
            gui.update_progress(value)
            if value >= 60:
                gui.set_status("rendering")

        outputs = create_subtitle_outputs(
            options,
            transcribe=transcribe_for_subtitles,
            progress=update_subtitle_progress,
            log=gui.log_message,
        )
        for output_path in outputs:
            gui.log_message(f"Created: {output_path}")
        gui.show_subtitle_success(outputs)
    except Exception as error:
        gui.log_message(f"Subtitle generation failed: {error}")
        gui.show_subtitle_error(str(error))
    finally:
        gui.set_status("idle")
        gui.set_ui_enabled(True)
        gui.set_eta_seconds(None)

def transcribe_audio(
    audio_filepath,
    paste_to_cursor=False,
    write_to_file=True,
    progress_callback=None,
    output_text_filename=None,
):
    """Transcribes the audio file at the given filepath.
    If paste_to_cursor is True, the transcribed text will be copied to clipboard and pasted.
    If write_to_file is True, the transcribed text will be written to a file.
    If progress_callback is provided, it will be called with the progress percentage.
    """
    gui.log_message("Transcribing...")
    try:
        global pipe
        import librosa
        if pipe is not None:
            # Load audio using librosa
            y, sr = librosa.load(audio_filepath)
            total_duration = librosa.get_duration(y=y, sr=sr)

            # Determine file size range
            file_size_bytes = os.path.getsize(audio_filepath)
            file_size_mb = file_size_bytes / (1024 * 1024)
            file_size_range = get_file_size_range(file_size_mb)

            estimated_total_time = estimate_transcription_time(file_size_mb)
            gui.set_eta_seconds(estimated_total_time)
            start_time = time.time()  # Record start time

            # Process audio in chunks to update progress
            all_outputs = []
            # Use a fixed chunk length as model.config.chunk_length_s might not be directly accessible
            fixed_chunk_length_s = 30
            chunk_size_samples = int(sr * fixed_chunk_length_s)
            num_chunks = int(np.ceil(total_duration / fixed_chunk_length_s))
            gui.log_message(f"Processing audio in {num_chunks} chunks of {fixed_chunk_length_s} seconds.")

            for i in range(num_chunks):
                start_sample = i * chunk_size_samples
                end_sample = min((i + 1) * chunk_size_samples, len(y))
                chunk_audio = y[start_sample:end_sample]

                chunk_output = pipe(
                    {"sampling_rate": sr, "raw": chunk_audio},
                    chunk_length_s=fixed_chunk_length_s,
                    batch_size=24,
                    return_timestamps=True,
                )
                all_outputs.append(chunk_output)

                # Update progress bar
                if progress_callback:
                    progress = int(((i + 1) / num_chunks) * 100)
                    progress_callback(progress)
                    elapsed = time.time() - start_time
                    if estimated_total_time is not None:
                        gui.set_eta_seconds(estimated_total_time - elapsed)

            # Combine outputs (simplified for demonstration, actual combining might be more complex)
            transcribed_text = " ".join([o['text'] for o in all_outputs if 'text' in o])

            end_time = time.time()  # Record end time
            transcription_time = end_time - start_time
            gui.log_message(f"Transcription completed in {transcription_time:.2f} seconds.")
            gui.set_eta_seconds(0)

            gui.log_message("\nTranscription:")
            # Format the output nicely
            if transcribed_text:  # Check if combined text is not empty
                # Update the dedicated transcription result box in the GUI
                try:
                    gui.set_transcription_result(transcribed_text)
                except Exception:
                    # Fallback to logging if GUI update fails
                    gui.log_message(transcribed_text)

                if paste_to_cursor:
                    if not gui.is_transcription_text_focused():
                        # Use pyperclip to copy the text to the clipboard
                        pyperclip.copy(transcribed_text)
                        # Use pyautogui to paste the text
                        pyautogui.hotkey('ctrl', 'v')
                    else:
                        gui.log_message("Skipped paste: transcription box is focused.")

                if write_to_file:
                    if output_text_filename is None:
                        # Keep the existing timestamped single-file output behavior.
                        os.makedirs("transcriptions", exist_ok=True)
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        output_path = Path("transcriptions") / f"transcription_{timestamp}.txt"
                    else:
                        output_path = Path(output_text_filename)
                        output_path.parent.mkdir(parents=True, exist_ok=True)

                    with open(output_path, "w", encoding="utf-8") as f:
                        f.write(transcribed_text)
                    gui.log_message(f"Transcription saved to {output_path}")

            else:
                gui.log_message("No transcription text found in outputs.")  # Print raw output if structure is unexpected
                if write_to_file and output_text_filename is not None:
                    output_path = Path(output_text_filename)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.write_text("", encoding="utf-8")
                    gui.log_message(f"Empty transcription saved to {output_path}")

            # Update transcription times
            if progress_callback is not None:
                try:
                    update_transcription_times(file_size_range, transcription_time)
                except Exception as update_e:
                    gui.log_message(f"Error updating transcription times: {update_e}")

        else:
            gui.log_message("Transcription pipeline not loaded.")
    except Exception as e:
        gui.log_message(f"Error during transcription: {e}")

def estimate_transcription_time(file_size_mb):
    """Estimates transcription time based on file size and learned data."""
    file_size_range = get_file_size_range(file_size_mb)
    if file_size_range in transcription_times and transcription_times[file_size_range]:
        average_time = sum(transcription_times[file_size_range]) / len(transcription_times[file_size_range])
        gui.log_message(f"Using learned average time for {file_size_range}: {average_time:.2f} seconds")
        return average_time
    else:
        estimated_time = file_size_mb * DEFAULT_ESTIMATE_SECONDS_PER_MB
        gui.log_message(f"No data for {file_size_range}. Using default estimate: {estimated_time:.2f} seconds")
        return estimated_time

def get_file_size_range(file_size_mb):
    """Returns the file size range based on file size in MB."""
    if file_size_mb <= 1:
        return "0-1MB"
    elif file_size_mb <= 2:
        return "1-2MB"
    elif file_size_mb <= 5:
        return "2-5MB"
    elif file_size_mb <= 10:
        return "5-10MB"
    else:
        return "10+MB"

def update_transcription_times(file_size_range, transcription_time):
    """Updates the transcription times data and saves it to the JSON file."""
    transcription_times.setdefault(file_size_range, [])
    transcription_times[file_size_range].append(transcription_time)
    save_transcription_times(transcription_times)
    gui.log_message(f"Updated transcription time for {file_size_range}: {transcription_time:.2f} seconds")




# --- Transcription Pipeline Setup ---
pipe = None  # Initialize pipe to None
current_model_id = "openai/whisper-large-v3"

def switch_model(new_model_id):
    gui.log_message(f"Switching transcription model to: {new_model_id}...")
    threading.Thread(target=lambda: load_pipeline(new_model_id), daemon=True).start()

gui.set_model_change_callback(switch_model)

def load_pipeline(target_model_id=None):
    """Loads the transcription pipeline in a separate thread."""
    global pipe
    try:
        gui.set_status("loading")
        gui.set_ui_enabled(False)
        gui.start_loading_animation("Loading transcription model...")
        gui.log_message("Loading transcription pipeline...")
        import torch
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        gui.log_message(f"Torch Version: {torch.__version__}")
        gui.log_message(f"CUDA Available: {torch.cuda.is_available()}")
        gui.log_message(f"Selected Device: {device_str}")
        
        if torch.cuda.is_available():
            gui.log_message(f"GPU Name: {torch.cuda.get_device_name(0)}")

        from transformers import (
            AutoModelForSpeechSeq2Seq,
            AutoProcessor,
            pipeline,
            logging as tf_logging,
        )
        from transformers.utils import is_flash_attn_2_available
        import warnings

        # Suppress specific cluttering warnings
        tf_logging.set_verbosity_error()
        warnings.filterwarnings("ignore", message=".*attention_mask.*")
        warnings.filterwarnings("ignore", message=".*sequentially on GPU.*")

        if target_model_id is None:
            target_model_id = gui.get_transcription_model() or "openai/whisper-large-v3"
        current_model_id = target_model_id

        if target_model_id == "openai/whisper-large-v3":
            model_load_kwargs = {
                "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
                "attn_implementation": "flash_attention_2" if is_flash_attn_2_available() else "sdpa",
            }
            try:
                model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    target_model_id, local_files_only=True, **model_load_kwargs
                )
                processor = AutoProcessor.from_pretrained(target_model_id, local_files_only=True)
                gui.log_message("Using cached Whisper model (no internet connection required).")
            except OSError:
                gui.log_message("Whisper model is not fully cached; downloading it now...")
                model = AutoModelForSpeechSeq2Seq.from_pretrained(target_model_id, **model_load_kwargs)
                processor = AutoProcessor.from_pretrained(target_model_id)

            pipe = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                device=device_str,
            )
        else:
            gui.log_message(f"Initializing {target_model_id} pipeline...")
            pipe = pipeline(
                "automatic-speech-recognition",
                model=target_model_id,
                device=device_str,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )

        gui.log_message(f"Transcription pipeline ({target_model_id}) loaded successfully.")
        gui.set_status("idle")
        gui.set_ui_enabled(True)
    except Exception as e:
        gui.log_message(f"Error loading {target_model_id}: {e}")
        if target_model_id != "openai/whisper-large-v3":
            gui.log_message("Falling back to OpenAI Whisper Large-v3...")
            return load_pipeline("openai/whisper-large-v3")
        gui.set_status("error")
        pipe = None
    finally:
        gui.stop_loading_animation()

# --- Main Execution ---
if __name__ == "__main__":
    gui.set_status("loading")
    gui.set_ui_enabled(False)
    gui.start_loading_animation("Loading transcription model...")

    # --- Hotkey Registration ---
    hotkey = gui.get_hotkey()
    if hotkey == 'ctrl+shift':
        gui.log_message("Ctrl+Shift is not a valid hotkey combination. Using Ctrl+Alt+R instead.")
        hotkey = 'ctrl+alt+r'
    gui.log_message(f"Press {hotkey.replace('+', '+')} to start/stop recording.")
    keyboard.add_hotkey(hotkey, on_hotkey)

    def _start_pipeline_thread():
        threading.Thread(target=load_pipeline, daemon=True).start()

    gui.root.after(100, _start_pipeline_thread)

    # --- Start the GUI main loop ---
    gui.run()
