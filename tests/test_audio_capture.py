import pyaudiowpatch as pyaudio
import time
import numpy as np

import pyaudiowpatch as pyaudio
import time
import numpy as np
import wave

def test_devices():
    p = pyaudio.PyAudio()
    try:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        print("WASAPI host index:", wasapi_info["index"])
        
        default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        print("Default Speakers:", default_speakers["name"])
        
        default_mic = p.get_device_info_by_index(wasapi_info["defaultInputDevice"])
        print("Default Mic:", default_mic["name"])
        
        loopback_dev = None
        for loopback in p.get_loopback_device_info_generator():
            if default_speakers["name"] in loopback["name"]:
                loopback_dev = loopback
                break
        if not loopback_dev:
            for loopback in p.get_loopback_device_info_generator():
                loopback_dev = loopback
                break
                
        print("Selected Loopback Device:", loopback_dev["name"] if loopback_dev else "None")
        return default_mic, loopback_dev
    finally:
        p.terminate()

def test_record_both():
    p = pyaudio.PyAudio()
    try:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        default_mic = p.get_device_info_by_index(wasapi_info["defaultInputDevice"])
        
        loopback_dev = None
        for loopback in p.get_loopback_device_info_generator():
            if default_speakers["name"] in loopback["name"]:
                loopback_dev = loopback
                break
                
        mic_chunks = []
        loopback_chunks = []
        
        mic_sr = int(default_mic["defaultSampleRate"])
        mic_ch = int(default_mic["maxInputChannels"])
        
        loop_sr = int(loopback_dev["defaultSampleRate"])
        loop_ch = int(loopback_dev["maxInputChannels"])
        
        def mic_callback(in_data, frame_count, time_info, status):
            mic_chunks.append(in_data)
            return (None, pyaudio.paContinue)
            
        def loop_callback(in_data, frame_count, time_info, status):
            loopback_chunks.append(in_data)
            return (None, pyaudio.paContinue)
            
        print(f"Opening Mic stream: {default_mic['name']}, sr={mic_sr}, ch={mic_ch}")
        mic_stream = p.open(
            format=pyaudio.paInt16,
            channels=mic_ch,
            rate=mic_sr,
            input=True,
            input_device_index=default_mic["index"],
            frames_per_buffer=1024,
            stream_callback=mic_callback,
        )
        
        print(f"Opening Loopback stream: {loopback_dev['name']}, sr={loop_sr}, ch={loop_ch}")
        loop_stream = p.open(
            format=pyaudio.paInt16,
            channels=loop_ch,
            rate=loop_sr,
            input=True,
            input_device_index=loopback_dev["index"],
            frames_per_buffer=1024,
            stream_callback=loop_callback,
        )
        
        # Test keeping an active silent playback stream to ensure WASAPI loopback clock is alive even in silence
        out_stream = p.open(
            format=pyaudio.paInt16,
            channels=2,
            rate=48000,
            output=True,
            output_device_index=default_speakers["index"],
        )
        
        def play_silence():
            silence_buf = b"\x00" * 2048
            while recording_active:
                out_stream.write(silence_buf)
                time.sleep(0.01)
                
        recording_active = True
        import threading
        t = threading.Thread(target=play_silence, daemon=True)
        t.start()
        
        print("Recording with callbacks + silence keeper for 1.5 seconds...")
        mic_stream.start_stream()
        loop_stream.start_stream()
        
        time.sleep(1.5)
        
        recording_active = False
        t.join(timeout=1.0)
        out_stream.stop_stream()
        out_stream.close()
            
        mic_stream.stop_stream()
        mic_stream.close()
        loop_stream.stop_stream()
        loop_stream.close()
        
        print(f"Done recording. Mic chunks={len(mic_chunks)}, Loopback chunks={len(loopback_chunks)}")
        
        # Test converting to numpy arrays and resampling to 16kHz
        import scipy.signal
        mic_raw = b"".join(mic_chunks)
        loop_raw = b"".join(loopback_chunks)
        
        mic_arr = np.frombuffer(mic_raw, dtype=np.int16).astype(np.float32) / 32768.0
        if mic_ch > 1:
            mic_arr = mic_arr.reshape(-1, mic_ch).mean(axis=1)
            
        loop_arr = np.frombuffer(loop_raw, dtype=np.int16).astype(np.float32) / 32768.0
        if loop_ch > 1:
            # Reshape into (samples, channels)
            loop_arr = loop_arr.reshape(-1, loop_ch)
            # Typically channels 0 and 1 are front left/right
            loop_arr = loop_arr[:, :2].mean(axis=1)
            
        print(f"Mic samples at {mic_sr}Hz: {len(mic_arr)}, Loopback samples at {loop_sr}Hz: {len(loop_arr)}")
        
        # Resample both to 16000 Hz
        target_sr = 16000
        mic_16k = scipy.signal.resample_poly(mic_arr, target_sr, mic_sr)
        loop_16k = scipy.signal.resample_poly(loop_arr, target_sr, loop_sr)
        
        # Match lengths
        min_len = min(len(mic_16k), len(loop_16k))
        mic_16k = mic_16k[:min_len]
        loop_16k = loop_16k[:min_len]
        mixed_16k = np.clip(0.5 * mic_16k + 0.5 * loop_16k, -1.0, 1.0)
        
        print(f"Resampled 16kHz samples: {min_len} ({min_len / target_sr:.2f}s)")
        print(f"Mic max amplitude: {np.abs(mic_16k).max():.4f}, Loop max amplitude: {np.abs(loop_16k).max():.4f}")
    finally:
        p.terminate()

if __name__ == "__main__":
    test_devices()
    test_record_both()

