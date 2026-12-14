import customtkinter as ctk
from tkinter import filedialog, Menu, messagebox
import threading
import sys
import logging
import time
import json
from pathlib import Path
from tkinter import ttk

from subtitle_style_editor import SubtitleStyleEditor
from history_window import HistoryWindow

class MiniOverlay(ctk.CTkToplevel):
    def __init__(self, master, stop_callback=None):
        super().__init__(master)
        self.stop_callback = stop_callback
        
        # Window setup
        self.overrideredirect(True)
        self.attributes('-topmost', True)
        self.resizable(False, False)
        
        # Dimensions
        self.width = 140
        self.height = 40
        
        # Position - Default to Top Right
        screen_width = self.winfo_screenwidth()
        x_pos = screen_width - self.width - 20
        y_pos = 20
        self.geometry(f"{self.width}x{self.height}+{x_pos}+{y_pos}")
        
        # Transparent background effect (pseudo-transparent)
        self.configure(fg_color='#1e1e1e')
        
        # Main container
        self.frame = ctk.CTkFrame(self, corner_radius=20, fg_color="#1e1e1e", border_width=1, border_color="#d63031")
        self.frame.pack(fill="both", expand=True)
        
        # Dragging bindings
        self.frame.bind("<Button-1>", self.start_move)
        self.frame.bind("<B1-Motion>", self.do_move)
        self.bind("<Button-1>", self.start_move)
        self.bind("<B1-Motion>", self.do_move)
        
        # UI Elements
        # Recording Dot (using text for simplicity)
        self.indicator = ctk.CTkLabel(self.frame, text="● REC", text_color="#d63031", font=("Arial", 12, "bold"))
        self.indicator.pack(side="left", padx=(15, 5))
        
        # Stop Button
        self.stop_btn = ctk.CTkButton(self.frame, text="Stop", width=50, height=24, 
                                      fg_color="#d63031", hover_color="#b71c1c", 
                                      font=("Arial", 10, "bold"),
                                      command=self.stop_action, corner_radius=12)
        self.stop_btn.pack(side="right", padx=(5, 10))
        
        # Context Menu for positioning
        self.context_menu = Menu(self.frame, tearoff=0)
        self.context_menu.add_command(label="Top Left", command=self.move_top_left)
        self.context_menu.add_command(label="Top Right", command=self.move_top_right)
        self.frame.bind("<Button-3>", self.show_context_menu)

    def start_move(self, event):
        self.x = event.x
        self.y = event.y

    def do_move(self, event):
        deltax = event.x - self.x
        deltay = event.y - self.y
        x = self.winfo_x() + deltax
        y = self.winfo_y() + deltay
        self.geometry(f"+{x}+{y}")
        
    def stop_action(self):
        if self.stop_callback:
            self.stop_callback()
            
    def show_context_menu(self, event):
        self.context_menu.tk_popup(event.x_root, event.y_root)
        
    def move_top_left(self):
        self.geometry(f"+20+20")
        
    def move_top_right(self):
        screen_width = self.winfo_screenwidth()
        x_pos = screen_width - self.width - 20
        self.geometry(f"+{x_pos}+20")

class RecordingIndicatorGUI:
    CONFIG_FILE = "config.json"
    TRANSCRIPTION_TIMES_FILE = "transcription_times.json"
    MIN_WINDOW_WIDTH = 1100
    MIN_WINDOW_HEIGHT = 700
    DEFAULT_WINDOWED_RESOLUTION = "1280x720"

    def __init__(
        self,
        transcribe_callback=None,
        batch_transcribe_callback=None,
        subtitle_callback=None,
        subtitle_preview_callback=None,
        clean_audio_callback=None,
    ):
        print("RecordingIndicatorGUI: Initializing GUI...")
        ctk.set_appearance_mode("System")  # Modes: "System" (default), "Dark", "Light"
        ctk.set_default_color_theme("blue")  # Themes: "blue" (default), "green", "dark-blue"

        self.root = ctk.CTk()
        self.transcribe_callback = transcribe_callback
        self.batch_transcribe_callback = batch_transcribe_callback
        self.subtitle_callback = subtitle_callback
        self.subtitle_preview_callback = subtitle_preview_callback
        self.clean_audio_callback = clean_audio_callback
        self.stop_recording_callback = None # Placeholder for stop callback
        self.overlay = None
        self._subtitle_error_dialog = None
        
        self.root.title("Recording Status and Settings")
        self.root.resizable(True, True)
        self.root.minsize(self.MIN_WINDOW_WIDTH, self.MIN_WINDOW_HEIGHT)

        # Load settings and set initial geometry
        settings = self._load_settings()
        self.current_resolution = self._normalize_resolution(settings.get("resolution", self.DEFAULT_WINDOWED_RESOLUTION))
        self.current_display_mode = settings.get("display_mode", "Fullscreen")
        self.current_hotkey = settings.get("hotkey", "ctrl+alt+r")
        self.subtitle_defaults = settings.get("subtitle_defaults", {})
        if not isinstance(self.subtitle_defaults, dict):
            self.subtitle_defaults = {}

        self.recording_mode = settings.get("recording_mode", "both")
        self.transcription_model = settings.get("transcription_model", "openai/whisper-large-v3")
        self.remote_speakers_count = int(settings.get("remote_speakers_count", 2))
        self.auto_transcribe = bool(settings.get("auto_transcribe", True))
        self.history_window = None
        self.toggle_recording_callback = None
        self.model_change_callback = None
        self.retranscribe_callback = None
        self._is_recording_active = False

        if self.current_display_mode == "Fullscreen":
            self.root.attributes('-fullscreen', True)
        else:
            self.root.geometry(self.current_resolution)
            self.center_window()

        # Bind <Escape> key to exit fullscreen and close app
        self.root.bind("<Escape>", self._on_escape_press)

        # Configure grid layout for responsiveness
        # Rows: 0 = top_frame (buttons/status),
        # 1 = transcription result (always visible),
        # 2 = progress bar / percentage,
        # 3 = main log (expandable)
        self.root.grid_rowconfigure(3, weight=1) # Make the log_text row expandable
        self.root.grid_columnconfigure(0, weight=1)

        # Top frame for status and buttons
        top_frame = ctk.CTkFrame(self.root, corner_radius=10)
        top_frame.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")
        top_frame.grid_columnconfigure(0, weight=1)
        for col in range(1, 12):
            top_frame.grid_columnconfigure(col, weight=0)

        self.status_label = ctk.CTkLabel(top_frame, text="Idle", font=ctk.CTkFont(size=20, weight="bold"))
        self.status_label.grid(row=0, column=0, padx=15, pady=15, sticky="w")

        # 1-Click Record / Stop Button
        self.record_button = ctk.CTkButton(
            top_frame,
            text="🔴 Record",
            width=95,
            command=self._on_record_button_toggle,
            fg_color="#e74c3c",
            hover_color="#c0392b",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.record_button.grid(row=0, column=1, padx=4, pady=15, sticky="e")

        # Audio Source Selector
        mode_display_map = {
            "both": "Both (Conversation)",
            "mic": "Microphone Only",
            "desktop": "Computer Audio Only",
        }
        self.audio_source_var = ctk.StringVar(value=mode_display_map.get(self.recording_mode, "Both (Conversation)"))
        self.audio_source_menu = ctk.CTkOptionMenu(
            top_frame,
            values=["Both (Conversation)", "Microphone Only", "Computer Audio Only"],
            variable=self.audio_source_var,
            command=self._on_audio_source_select,
            width=165,
            font=ctk.CTkFont(size=11),
        )
        self.audio_source_menu.grid(row=0, column=2, padx=4, pady=15, sticky="e")

        # History Button
        self.history_button = ctk.CTkButton(
            top_frame,
            text="📜 History",
            width=85,
            command=self.open_history,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#2c3e50",
            hover_color="#1a252f",
        )
        self.history_button.grid(row=0, column=3, padx=4, pady=15, sticky="e")

        # Transcribe audio file button
        self.transcribe_button = ctk.CTkButton(top_frame, text="Transcribe File", command=self._on_transcribe_button_press, font=ctk.CTkFont(size=12, weight="bold"), width=110)
        self.transcribe_button.grid(row=0, column=4, padx=4, pady=15, sticky="e")

        self.batch_transcribe_button = ctk.CTkButton(top_frame, text="Batch", command=self._on_batch_transcribe_button_press, font=ctk.CTkFont(size=12, weight="bold"), width=65)
        self.batch_transcribe_button.grid(row=0, column=5, padx=4, pady=15, sticky="e")

        self.subtitle_button = ctk.CTkButton(top_frame, text="Subtitle Video", command=self.open_subtitle_dialog, font=ctk.CTkFont(size=12, weight="bold"), width=105)
        self.subtitle_button.grid(row=0, column=6, padx=4, pady=15, sticky="e")

        self.settings_button = ctk.CTkButton(top_frame, text="⚙️ Settings", command=self.open_settings, font=ctk.CTkFont(size=12, weight="bold"), width=90)
        self.settings_button.grid(row=0, column=7, padx=4, pady=15, sticky="e")

        # Auto-copy toggle
        self._auto_copy_enabled = False
        self.auto_copy_var = ctk.BooleanVar(value=False)
        self.auto_copy_switch = ctk.CTkSwitch(top_frame, text="Auto-Copy", variable=self.auto_copy_var, command=self._on_auto_copy_toggle)
        self.auto_copy_switch.grid(row=0, column=8, padx=4, pady=15, sticky="e")

        # Streaming Mode Toggle
        self._streaming_mode_enabled = False
        self.streaming_mode_var = ctk.BooleanVar(value=False)
        self.streaming_mode_switch = ctk.CTkSwitch(top_frame, text="Stream", variable=self.streaming_mode_var, command=self._on_streaming_toggle)
        self.streaming_mode_switch.grid(row=0, column=9, padx=4, pady=15, sticky="e")

        # Close button
        close_button = ctk.CTkButton(top_frame, text="X", command=self.destroy, width=35, font=ctk.CTkFont(size=12, weight="bold"))
        close_button.grid(row=0, column=10, padx=4, pady=15, sticky="e")

        # Transcription result area: always visible below the buttons
        self.transcription_frame = ctk.CTkFrame(self.root, corner_radius=8)
        self.transcription_frame.grid(row=1, column=0, padx=15, pady=(5, 5), sticky="nsew")
        self.transcription_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(self.transcription_frame, text="Transcription Result:", font=ctk.CTkFont(size=14, weight="bold")).grid(row=0, column=0, sticky="w", padx=8, pady=(8, 0))
        # Make the transcription box editable so user can edit/annotate results
        self.transcription_text = ctk.CTkTextbox(self.transcription_frame, state='normal', wrap='word', height=120, font=ctk.CTkFont("Consolas", 12))
        self.transcription_text.grid(row=1, column=0, padx=8, pady=(5, 8), sticky="nsew")
        self._transcription_text_focused = False
        self.transcription_text.bind("<FocusIn>", self._on_transcription_focus_in, add="+")
        self.transcription_text.bind("<FocusOut>", self._on_transcription_focus_out, add="+")
        inner_textbox = getattr(self.transcription_text, "_textbox", None)
        if inner_textbox is not None:
            inner_textbox.bind("<FocusIn>", self._on_transcription_focus_in, add="+")
            inner_textbox.bind("<FocusOut>", self._on_transcription_focus_out, add="+")

        actions_frame = ctk.CTkFrame(self.transcription_frame, fg_color="transparent")
        actions_frame.grid(row=2, column=0, sticky="ew", padx=8, pady=(0, 8))
        self.clean_audio_button = ctk.CTkButton(
            actions_frame,
            text="Clean Audio File",
            command=self._on_clean_audio_button_press,
            state="normal" if clean_audio_callback is not None else "disabled",
        )
        self.clean_audio_button.pack(side="left")
        self.copy_transcription_button = ctk.CTkButton(actions_frame, text="Copy to Clipboard", command=self._copy_transcription_to_clipboard, width=160)
        self.clear_transcription_button = ctk.CTkButton(actions_frame, text="Clear Text", command=self._clear_transcription_text, width=100)
        self.clear_transcription_button.pack(side="right")
        self.copy_transcription_button.pack(side="right", padx=(0, 8))

        # Progress bar and percentage label
        self.progress_bar = ctk.CTkProgressBar(self.root, orientation="horizontal")
        self.progress_bar.grid(row=2, column=0, padx=15, pady=(0, 5), sticky="ew")
        self.progress_bar.set(0) # Initialize progress bar

        self.progress_percentage_label = ctk.CTkLabel(self.root, text="0%", font=ctk.CTkFont(size=12, weight="bold"))
        self.progress_percentage_label.grid(row=2, column=0, padx=15, pady=(0, 5), sticky="e") # Position percentage label

        self.eta_label = ctk.CTkLabel(self.root, text="ETA: --", font=ctk.CTkFont(size=12, weight="bold"))
        self.eta_label.grid(row=2, column=0, padx=15, pady=(0, 5), sticky="w")

        self._loading_animation_active = False
        self._loading_animation_job = None
        self._loading_animation_value = 0.0

        # Add a chat window (CTkTextbox) for logging
        self.log_text = ctk.CTkTextbox(self.root, state='disabled', wrap='word', font=ctk.CTkFont("Consolas", 12))
        self.log_text.grid(row=3, column=0, padx=15, pady=(0, 15), sticky="nsew")

        # Create a right-click context menu for copying
        self.context_menu = Menu(self.log_text, tearoff=0)
        self.context_menu.add_command(label="Copy", command=self._copy_selected_text)
        self.log_text.bind("<Button-3>", self._show_context_menu) # Bind right-click

        # Redirect stdout to the Text widget
        sys.stdout = TextRedirector(self.log_text, self.root)

        # Configure logging to also go to the Text widget (thread-safe via root.after)
        logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        self.log_handler = TextHandler(self.log_text, self.root)
        logging.getLogger().addHandler(self.log_handler)

    def set_stop_callback(self, callback):
        """Sets the callback function to be called when the stop button on the overlay is clicked."""
        self.stop_recording_callback = callback

    def _show_overlay(self):
        """Displays the mini recording overlay."""
        if self.overlay and self.overlay.winfo_exists():
            return
        
        # Ensure we're on the main thread
        try:
           self.overlay = MiniOverlay(self.root, stop_callback=self.stop_recording_callback)
        except Exception as e:
           print(f"Error creating overlay: {e}")

    def _hide_overlay(self):
        """Hides/destroys the mini recording overlay."""
        if self.overlay:
            try:
                self.overlay.destroy()
                self.overlay = None
            except Exception:
                self.overlay = None

    def _show_context_menu(self, event):
        """Displays the right-click context menu."""
        try:
            self.context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.context_menu.grab_release()

    def _copy_selected_text(self):
        """Copies the selected text from the log_text widget to the clipboard."""
        try:
            # Temporarily enable the widget to allow selection and copying
            self.log_text.configure(state='normal')
            selected_text = self.log_text.get(ctk.SEL_FIRST, ctk.SEL_LAST)
            self.root.clipboard_clear()
            self.root.clipboard_append(selected_text)
        except ctk.TclError:
            # No text selected
            pass
        finally:
            # Always set the state back to disabled
            self.log_text.configure(state='disabled')

    def schedule_on_main_thread(self, fn, *args):
        """Safely dispatch a callable onto the CustomTkinter main event loop."""
        try:
            self.root.after(0, lambda: fn(*args))
        except Exception:
            pass

    def _on_transcription_focus_in(self, _event=None):
        self._transcription_text_focused = True

    def _on_transcription_focus_out(self, _event=None):
        self._transcription_text_focused = False

    def _on_auto_copy_toggle(self):
        """Called when the auto-copy switch is toggled."""
        self._auto_copy_enabled = bool(self.auto_copy_var.get())
        if self._auto_copy_enabled:
            self.log_message("Auto-Copy for transcriptions: ON")
        else:
            self.log_message("Auto-Copy for transcriptions: OFF")

    def _on_streaming_toggle(self):
        """Called when the streaming mode switch is toggled."""
        self._streaming_mode_enabled = bool(self.streaming_mode_var.get())
        if self._streaming_mode_enabled:
            self.log_message("Streaming Mode: ON (Live chunked transcription)")
        else:
            self.log_message("Streaming Mode: OFF")

    def get_auto_copy(self) -> bool:
        """Thread-safe getter for the Auto-Copy toggle."""
        return self._auto_copy_enabled

    def get_streaming_mode(self) -> bool:
        """Thread-safe getter for the Stream toggle."""
        return self._streaming_mode_enabled

    def copy_text_to_clipboard(self, text: str, log: bool = True):
        """Thread-safe helper to copy arbitrary text to the system clipboard on the main thread."""
        if not text:
            return

        def _copy():
            try:
                self.root.clipboard_clear()
                self.root.clipboard_append(text)
                if log:
                    self.log_message("Transcription automatically copied to clipboard.")
            except Exception as e:
                self.log_message(f"Failed to copy transcription to clipboard: {e}")

        self.schedule_on_main_thread(_copy)

    def _copy_transcription_to_clipboard(self):
        """Copies the entire transcription result to the clipboard."""
        text = self.transcription_text.get("1.0", "end").strip()
        try:
            self.root.clipboard_clear()
            if text:
                self.root.clipboard_append(text)
                self.log_message("Transcription copied to clipboard.")
        except Exception as e:
            self.log_message(f"Failed to copy transcription to clipboard: {e}")

    def _clear_transcription_text(self):
        """Clears all text from the transcription editor."""
        try:
            self.transcription_text.delete("1.0", "end")
            self._stream_utterance_active = False
            self._stream_session_has_text = False
            inner = getattr(self.transcription_text, "_textbox", None)
            if inner is not None:
                try:
                    inner.mark_unset("stream_utterance_start")
                except Exception:
                    pass
            self.log_message("Transcription text cleared.")
        except Exception as e:
            self.log_message(f"Failed to clear transcription text: {e}")

    def log_message(self, message):
        """Logs a message to the CTkTextbox in a thread-safe way."""
        def insert_message():
            self.log_text.configure(state='normal')
            self.log_text.insert("end", message + '\n')
            self.log_text.see("end")
            self.log_text.configure(state='disabled')
        self.schedule_on_main_thread(insert_message)

    def begin_stream_session(self):
        """Reset per-recording live streaming markers safely on the main thread."""
        def _reset():
            self._stream_utterance_active = False
            self._stream_session_has_text = False
            inner = getattr(self.transcription_text, "_textbox", None)
            if inner is not None:
                try:
                    inner.mark_unset("stream_utterance_start")
                except Exception:
                    pass

        self.schedule_on_main_thread(_reset)

    def update_stream_utterance(self, text: str, is_final: bool = False):
        """Update the current live-streamed utterance in place in the transcription box.

        While speaking, intermediate previews replace only the active utterance
        range (from the `stream_utterance_start` Tk mark to the end of the text)
        so words refine cleanly without duplicates. When `is_final=True`, the
        utterance is committed and the next utterance appends after a space.
        """
        cleaned = (text or "").strip()

        def _apply():
            inner = getattr(self.transcription_text, "_textbox", None)
            mark_name = "stream_utterance_start"
            active = getattr(self, "_stream_utterance_active", False)
            session_has_text = getattr(self, "_stream_session_has_text", False)

            if not cleaned:
                if is_final:
                    self._stream_utterance_active = False
                    if inner is not None:
                        try:
                            inner.mark_unset(mark_name)
                        except Exception:
                            pass
                return

            if not active or inner is None:
                try:
                    current = self.transcription_text.get("1.0", "end").strip()
                except Exception:
                    current = ""

                if current:
                    separator = " " if session_has_text else "\n\n"
                    self.transcription_text.insert("end", separator)

                if inner is not None:
                    inner.mark_set(mark_name, "end-1c")
                    inner.mark_gravity(mark_name, "left")

                self.transcription_text.insert("end", cleaned)
                self._stream_utterance_active = not is_final
                self._stream_session_has_text = True
            else:
                try:
                    inner.delete(mark_name, "end-1c")
                    inner.insert(mark_name, cleaned)
                except Exception:
                    self.transcription_text.insert("end", " " + cleaned)

                if is_final:
                    self._stream_utterance_active = False
                    try:
                        inner.mark_unset(mark_name)
                    except Exception:
                        pass

            self.transcription_text.see("end")

        self.schedule_on_main_thread(_apply)

    def set_transcription_result(self, text):
        """Sets the transcription text in the dedicated transcription box.
        If auto-copy is enabled, also copies the text to the clipboard.
        This is thread-safe.
        """
        def insert_text():
            # Append the new transcription as a new paragraph
            try:
                current = self.transcription_text.get("1.0", "end").strip()
            except Exception:
                current = ""

            if current:
                # Ensure separation between entries
                self.transcription_text.insert("end", "\n\n" + text)
            else:
                self.transcription_text.insert("end", text)

            # Scroll to the end so the new transcription is visible
            self.transcription_text.see("end")

            # If auto-copy is enabled, copy the latest transcription text (not entire editor)
            if self._auto_copy_enabled:
                try:
                    self.root.clipboard_clear()
                    if text:
                        self.root.clipboard_append(text)
                        self.log_message("Transcription automatically copied to clipboard.")
                except Exception as e:
                    self.log_message(f"Failed to copy transcription to clipboard: {e}")

        self.schedule_on_main_thread(insert_text)

    def is_transcription_text_focused(self):
        """Return whether focus is anywhere inside the transcription textbox.

        Safe to call from worker threads: off the main thread it returns the
        focus state tracked via <FocusIn>/<FocusOut> bindings instead of
        touching Tk's C interpreter directly.
        """
        if threading.current_thread() is not threading.main_thread():
            return self._transcription_text_focused

        try:
            focused_widget = self.root.focus_get()
            if focused_widget is None:
                return False

            transcription_widget = self.transcription_text
            while focused_widget is not None:
                if focused_widget == transcription_widget:
                    return True

                parent_name = focused_widget.winfo_parent()
                if not parent_name:
                    break
                focused_widget = focused_widget.nametowidget(parent_name)

            return False
        except Exception:
            return False

    def get_hotkey(self):
        """Returns the current hotkey setting."""
        return self.current_hotkey

    def set_status(self, status):
        """Updates the status label text and color safely from any thread."""
        def update_label():
            if status == "recording":
                self.status_label.configure(text="Recording...", text_color="red")
                self._show_overlay()
            elif status == "loading":
                self.status_label.configure(text="Loading model...", text_color="orange")
                self._hide_overlay()
            elif status == "transcribing":
                self.status_label.configure(text="Transcribing...", text_color="orange")
                self._hide_overlay()
            elif status == "error":
                self.status_label.configure(text="Error - Model not loaded.", text_color="red")
                self._hide_overlay()
            elif status == "subtitling":
                self.status_label.configure(text="Creating subtitles...", text_color="orange")
                self._hide_overlay()
            elif status == "rendering":
                self.status_label.configure(text="Rendering video...", text_color="#3b8ed0")
                self._hide_overlay()
            else:
                self.status_label.configure(text="Idle", text_color=("black", "white"))
                self._hide_overlay()

        # Schedule the update_label function to run on the main CustomTkinter thread
        self.schedule_on_main_thread(update_label)

    def set_ui_enabled(self, enabled):
        """Enables or disables the main UI controls in a thread-safe way."""
        def update_buttons():
            state = "normal" if enabled else "disabled"
            self.transcribe_button.configure(state=state)
            self.batch_transcribe_button.configure(state=state)
            self.subtitle_button.configure(state=state)
            self.settings_button.configure(state=state)
        self.schedule_on_main_thread(update_buttons)

    def start_loading_animation(self, message="Loading...", interval_ms=120):
        """Starts an indeterminate progress animation on the progress bar."""
        def start():
            if self._loading_animation_active:
                self.progress_percentage_label.configure(text=message)
                return
            self._loading_animation_active = True
            self._loading_animation_value = 0.0
            self.progress_bar.set(0)
            self.progress_percentage_label.configure(text=message)
            self._schedule_loading_step(interval_ms)
        self.root.after(0, start)

    def _schedule_loading_step(self, interval_ms):
        if not self._loading_animation_active:
            return
        self._loading_animation_value = (self._loading_animation_value + 0.05) % 1.0
        self.progress_bar.set(self._loading_animation_value)
        self._loading_animation_job = self.root.after(interval_ms, self._schedule_loading_step, interval_ms)

    def stop_loading_animation(self):
        """Stops the loading animation and resets the progress indicators."""
        def stop():
            if not self._loading_animation_active:
                return
            self._loading_animation_active = False
            if self._loading_animation_job is not None:
                self.root.after_cancel(self._loading_animation_job)
                self._loading_animation_job = None
            self.progress_bar.set(0)
            self.progress_percentage_label.configure(text="0%")
            self.eta_label.configure(text="ETA: --")
        self.root.after(0, stop)

    def update_progress(self, progress):
        """Updates the progress bar value and percentage label."""
        def update():
            bounded = max(0, min(100, int(progress)))
            self.progress_bar.set(bounded / 100)
            self.progress_percentage_label.configure(text=f"{bounded}%")
        self.root.after(0, update)

    def set_eta_seconds(self, seconds_remaining):
        """Updates the ETA label based on remaining seconds."""
        def update_label():
            if seconds_remaining is None:
                self.eta_label.configure(text="ETA: --")
                return
            seconds = max(0, int(seconds_remaining))
            minutes, seconds = divmod(seconds, 60)
            hours, minutes = divmod(minutes, 60)
            if hours > 0:
                self.eta_label.configure(text=f"ETA: {hours}h {minutes}m")
            elif minutes > 0:
                self.eta_label.configure(text=f"ETA: {minutes}m {seconds}s")
            else:
                self.eta_label.configure(text=f"ETA: {seconds}s")
        self.root.after(0, update_label)

    def open_subtitle_dialog(self):
        """Open the modular, aspect-aware subtitle style editor."""
        SubtitleStyleEditor(
            self.root,
            self._submit_subtitle_job if self.subtitle_callback else None,
            saved_defaults=self.subtitle_defaults,
            pause_preview_callback=self.subtitle_preview_callback,
        )

    def _submit_subtitle_job(self, request):
        """Remember subtitle choices before starting the selected video job."""
        self.subtitle_defaults = {
            key: request[key]
            for key in (
                "preset",
                "style",
                "pause_removal",
                "burn_in",
                "export_srt",
                "export_vtt",
            )
            if key in request
        }
        self._save_settings()
        if self.subtitle_callback:
            self.subtitle_callback(request)

    def show_subtitle_success(self, output_paths):
        def show():
            rendered = "\n".join(str(path) for path in output_paths)
            messagebox.showinfo("Subtitles complete", f"Created:\n\n{rendered}", parent=self.root)
        self.root.after(0, show)

    def show_subtitle_error(self, error_message):
        self.root.after(0, lambda: self._show_copyable_error_dialog(error_message))

    def _show_copyable_error_dialog(self, error_message):
        if self._subtitle_error_dialog is not None and self._subtitle_error_dialog.winfo_exists():
            self._subtitle_error_dialog.destroy()

        error_text = str(error_message) or "No technical details were provided."
        dialog = ctk.CTkToplevel(self.root)
        self._subtitle_error_dialog = dialog
        dialog.title("Subtitle generation failed")
        dialog_width, dialog_height = 640, 390
        x = self.root.winfo_rootx() + max(0, (self.root.winfo_width() - dialog_width) // 2)
        y = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - dialog_height) // 2)
        dialog.geometry(f"{dialog_width}x{dialog_height}+{x}+{y}")
        dialog.minsize(520, 320)
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.grid_columnconfigure(0, weight=1)
        dialog.grid_rowconfigure(2, weight=1)

        def close_dialog():
            if dialog.winfo_exists():
                dialog.grab_release()
                dialog.destroy()
            self._subtitle_error_dialog = None

        heading = ctk.CTkLabel(
            dialog,
            text="Subtitle generation failed",
            text_color="#d63031",
            font=ctk.CTkFont(size=18, weight="bold"),
            anchor="w",
        )
        heading.grid(row=0, column=0, padx=20, pady=(20, 6), sticky="ew")

        explanation = ctk.CTkLabel(
            dialog,
            text="The video was not changed. You can copy the technical details below for troubleshooting.",
            justify="left",
            anchor="w",
            wraplength=590,
        )
        explanation.grid(row=1, column=0, padx=20, pady=(0, 12), sticky="ew")

        details = ctk.CTkTextbox(
            dialog,
            wrap="word",
            font=ctk.CTkFont("Consolas", 12),
            border_width=1,
            border_color="#3f3f3f",
        )
        details.grid(row=2, column=0, padx=20, pady=0, sticky="nsew")
        details.insert("1.0", error_text)
        details.configure(state="disabled")

        actions = ctk.CTkFrame(dialog, fg_color="transparent")
        actions.grid(row=3, column=0, padx=20, pady=20, sticky="e")

        copy_button = ctk.CTkButton(actions, text="Copy Error", width=120)

        def copy_error():
            self.root.clipboard_clear()
            self.root.clipboard_append(error_text)
            self.root.update_idletasks()
            copy_button.configure(text="Copied!")
            dialog.after(
                1600,
                lambda: copy_button.configure(text="Copy Error") if dialog.winfo_exists() else None,
            )

        copy_button.configure(command=copy_error)
        copy_button.pack(side="left", padx=(0, 10))
        ctk.CTkButton(
            actions,
            text="Close",
            width=100,
            fg_color="transparent",
            border_width=1,
            command=close_dialog,
        ).pack(side="left")

        dialog.protocol("WM_DELETE_WINDOW", close_dialog)
        dialog.bind("<Escape>", lambda _event: close_dialog())
        dialog.after(20, lambda: details.focus_set() if dialog.winfo_exists() else None)


    def _on_record_button_toggle(self):
        """Called when user clicks the 🔴 Record / ⏹ Stop button on the top bar."""
        if self.toggle_recording_callback:
            self.toggle_recording_callback()
        elif self._is_recording_active and self.stop_recording_callback:
            self.stop_recording_callback()

    def _on_audio_source_select(self, choice: str):
        """Called when user changes recording source from dropdown."""
        mapping = {
            "Both (Conversation)": "both",
            "Microphone Only": "mic",
            "Computer Audio Only": "desktop",
        }
        self.recording_mode = mapping.get(choice, "both")
        self._save_settings()
        self.log_message(f"Audio source set to: {choice}")

    def open_history(self):
        """Opens or focuses the Recording & Conversation History window."""
        if self.history_window and self.history_window.winfo_exists():
            self.history_window.lift()
            self.history_window.focus()
        else:
            self.history_window = HistoryWindow(
                self.root,
                on_retranscribe_callback=self.retranscribe_callback,
                get_active_model_callback=lambda: self.transcription_model,
            )

    def set_toggle_recording_callback(self, callback):
        self.toggle_recording_callback = callback

    def set_model_change_callback(self, callback):
        self.model_change_callback = callback

    def set_retranscribe_callback(self, callback):
        self.retranscribe_callback = callback

    def update_recording_ui(self, is_recording: bool):
        self._is_recording_active = is_recording

        def _update():
            if is_recording:
                self.record_button.configure(text="⏹ Stop", fg_color="#c0392b", hover_color="#962d22")
                self.set_status("recording")
            else:
                self.record_button.configure(text="🔴 Record", fg_color="#e74c3c", hover_color="#c0392b")
                self.set_status("idle")

        self.schedule_on_main_thread(_update)

    def refresh_history_window(self):
        """Refresh the History window if open, safely on the main Tk thread."""
        def _refresh():
            try:
                if self.history_window and self.history_window.winfo_exists():
                    self.history_window._refresh_list()
            except Exception:
                pass

        self.schedule_on_main_thread(_refresh)

    def get_recording_mode(self) -> str:
        return self.recording_mode

    def get_transcription_model(self) -> str:
        return self.transcription_model

    def get_remote_speakers_count(self) -> int:
        return self.remote_speakers_count

    def get_auto_transcribe(self) -> bool:
        return self.auto_transcribe

    def open_settings(self):
        """Opens the settings window."""
        settings_window = ctk.CTkToplevel(self.root)
        settings_window.title("Settings")
        settings_window.geometry("700x500") # Set a larger size for the settings window
        settings_window.transient(self.root) # Make it a modal window
        settings_window.grab_set() # Grab all events until it is destroyed

        # Configure grid layout for responsiveness
        settings_window.grid_rowconfigure(0, weight=1)
        settings_window.grid_columnconfigure(1, weight=1)

        # Left menu frame (for categories)
        menu_frame = ctk.CTkFrame(settings_window, width=150, corner_radius=10)
        menu_frame.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")
        menu_frame.grid_propagate(False) # Prevent frame from resizing to content

        # Right content frame (for settings pages)
        content_frame = ctk.CTkFrame(settings_window, corner_radius=10)
        content_frame.grid(row=0, column=1, padx=15, pady=15, sticky="nsew")
        content_frame.grid_rowconfigure(0, weight=1)
        content_frame.grid_columnconfigure(0, weight=1)

        # Menu buttons for categories
        self.settings_categories = ["Audio & Model", "General", "Display", "Transcription Times", "Payments"]
        self.menu_buttons = {}
        for i, category in enumerate(self.settings_categories):
            button = ctk.CTkButton(menu_frame, text=category, command=lambda cat=category: self.show_settings_page(content_frame, cat))
            button.grid(row=i, column=0, padx=10, pady=5, sticky="ew")
            self.menu_buttons[category] = button

        # --- Create settings pages (frames) ---
        self.pages = {}

        
        # Audio & Model Page
        audio_page = ctk.CTkFrame(content_frame, corner_radius=0, fg_color="transparent")
        audio_page.grid_columnconfigure(0, weight=1)
        audio_page.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(audio_page, text="Audio & Transcription Model Settings", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, columnspan=2, pady=15)

        # Recording Source
        ctk.CTkLabel(audio_page, text="Default Recording Source:").grid(row=1, column=0, padx=10, pady=6, sticky="w")
        src_map_rev = {"both": "Both (Conversation)", "mic": "Microphone Only", "desktop": "Computer Audio Only"}
        self.settings_src_var = ctk.StringVar(value=src_map_rev.get(self.recording_mode, "Both (Conversation)"))
        def _on_settings_src_change(val):
            src_map = {"Both (Conversation)": "both", "Microphone Only": "mic", "Computer Audio Only": "desktop"}
            self.recording_mode = src_map.get(val, "both")
            self.audio_source_var.set(val)
            self._save_settings()
        self.settings_src_menu = ctk.CTkOptionMenu(audio_page, values=["Both (Conversation)", "Microphone Only", "Computer Audio Only"], variable=self.settings_src_var, command=_on_settings_src_change)
        self.settings_src_menu.grid(row=1, column=1, padx=10, pady=6, sticky="ew")

        # Transcription Model Switcher
        ctk.CTkLabel(audio_page, text="Transcription Model:").grid(row=2, column=0, padx=10, pady=6, sticky="w")
        model_display_map = {
            "openai/whisper-large-v3": "OpenAI Whisper Large-v3",
            "nvidia/parakeet-tdt-0.6b-v3": "NVIDIA Parakeet TDT 0.6B v3",
        }
        self.settings_model_var = ctk.StringVar(value=model_display_map.get(self.transcription_model, "OpenAI Whisper Large-v3"))
        def _on_settings_model_change(val):
            rev_map = {
                "OpenAI Whisper Large-v3": "openai/whisper-large-v3",
                "NVIDIA Parakeet TDT 0.6B v3": "nvidia/parakeet-tdt-0.6b-v3",
            }
            new_id = rev_map.get(val, "openai/whisper-large-v3")
            if new_id != self.transcription_model:
                self.transcription_model = new_id
                self._save_settings()
                if self.model_change_callback:
                    self.model_change_callback(new_id)
        self.settings_model_menu = ctk.CTkOptionMenu(
            audio_page,
            values=["OpenAI Whisper Large-v3", "NVIDIA Parakeet TDT 0.6B v3"],
            variable=self.settings_model_var,
            command=_on_settings_model_change,
        )
        self.settings_model_menu.grid(row=2, column=1, padx=10, pady=6, sticky="ew")

        # Remote Speakers Count (for mediation/multi-party diarization)
        ctk.CTkLabel(audio_page, text="Remote Diarization Speakers:").grid(row=3, column=0, padx=10, pady=6, sticky="w")
        speaker_count_map = {1: "1 Remote Speaker", 2: "2 Speakers (Party A & B)", 3: "3 Remote Speakers"}
        self.settings_speaker_var = ctk.StringVar(value=speaker_count_map.get(self.remote_speakers_count, "2 Speakers (Party A & B)"))
        def _on_speaker_count_change(val):
            count = 2
            if "1" in val: count = 1
            elif "3" in val: count = 3
            self.remote_speakers_count = count
            self._save_settings()
        self.settings_speaker_menu = ctk.CTkOptionMenu(
            audio_page,
            values=["2 Speakers (Party A & B)", "1 Remote Speaker", "3 Remote Speakers"],
            variable=self.settings_speaker_var,
            command=_on_speaker_count_change,
        )
        self.settings_speaker_menu.grid(row=3, column=1, padx=10, pady=6, sticky="ew")

        # Auto-transcribe toggle
        ctk.CTkLabel(audio_page, text="Auto-Transcribe on Stop:").grid(row=4, column=0, padx=10, pady=6, sticky="w")
        self.auto_transcribe_var = ctk.BooleanVar(value=self.auto_transcribe)
        def _on_auto_transcribe_toggle():
            self.auto_transcribe = self.auto_transcribe_var.get()
            self._save_settings()
        self.auto_transcribe_switch = ctk.CTkSwitch(audio_page, text="Enabled", variable=self.auto_transcribe_var, command=_on_auto_transcribe_toggle)
        self.auto_transcribe_switch.grid(row=4, column=1, padx=10, pady=6, sticky="e")

        # Explanatory Info Box
        info_card = ctk.CTkFrame(audio_page, corner_radius=6, fg_color="#1e272e")
        info_card.grid(row=5, column=0, columnspan=2, padx=10, pady=(15, 5), sticky="ew")
        info_text = (
            "💡 Mediation Architecture:\n"
            "• Track 1: Microphone (Guaranteed 100% Mediator isolation - zero crosstalk).\n"
            "• Track 2: Computer Loopback (Captures remote participants).\n"
            "• Acoustic voice clustering separates remote speakers into Party A & Party B.\n"
            "• Use the 📜 History window to 1-click rename speakers to real names."
        )
        ctk.CTkLabel(info_card, text=info_text, justify="left", font=ctk.CTkFont(size=11), text_color="#d2dae2").pack(padx=12, pady=10)

        self.pages["Audio & Model"] = audio_page

        # General Page
        general_page = ctk.CTkFrame(content_frame, corner_radius=0, fg_color="transparent")
        general_page.grid_columnconfigure(0, weight=1)
        general_page.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(general_page, text="General Settings", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, columnspan=2, pady=20)

        # Hotkey Selector
        ctk.CTkLabel(general_page, text="Recording Hotkey:").grid(row=1, column=0, padx=10, pady=5, sticky="w")
        self.hotkey_options = ["ctrl+alt+r", "ctrl+shift"]
        self.hotkey_var = ctk.StringVar(value=self.current_hotkey)
        self.hotkey_menu = ctk.CTkOptionMenu(general_page, values=self.hotkey_options, variable=self.hotkey_var, command=self._set_hotkey)
        self.hotkey_menu.grid(row=1, column=1, padx=10, pady=5, sticky="ew")
        self.pages["General"] = general_page

        # Display Page
        display_page = ctk.CTkFrame(content_frame, corner_radius=0, fg_color="transparent")
        display_page.grid_columnconfigure(0, weight=1)
        display_page.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(display_page, text="Display Settings", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, columnspan=2, pady=20)

        # Fullscreen/Windowed Toggle
        ctk.CTkLabel(display_page, text="Display Mode:").grid(row=1, column=0, padx=10, pady=5, sticky="w")
        self.display_mode_switch = ctk.CTkSwitch(display_page, text="Fullscreen", command=self._toggle_fullscreen)
        self.display_mode_switch.grid(row=1, column=1, padx=10, pady=5, sticky="e")
        if self.current_display_mode == "Fullscreen":
            self.display_mode_switch.select()

        # Resolution Selector (for windowed mode)
        ctk.CTkLabel(display_page, text="Resolution:").grid(row=2, column=0, padx=10, pady=5, sticky="w")
        self.resolution_options = self._get_available_resolutions()
        self.resolution_var = ctk.StringVar(value=self.current_resolution)
        self.resolution_menu = ctk.CTkOptionMenu(display_page, values=self.resolution_options, variable=self.resolution_var, command=self._set_resolution)
        self.resolution_menu.grid(row=2, column=1, padx=10, pady=5, sticky="ew")
        self.pages["Display"] = display_page

        # Payments Page
        payments_page = ctk.CTkFrame(content_frame, corner_radius=0, fg_color="transparent")
        ctk.CTkLabel(payments_page, text="Payments Settings Page", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, pady=20)
        ctk.CTkLabel(payments_page, text="- Stripe Payment Method").grid(row=1, column=0, pady=5, sticky="w")
        self.pages["Payments"] = payments_page

        # Transcription Times Page
        transcription_page = ctk.CTkFrame(content_frame, corner_radius=0, fg_color="transparent")
        self._create_transcription_times_page(transcription_page)
        self.pages["Transcription Times"] = transcription_page

        # Show the default page (General) initially
        if self.settings_categories:
            self.show_settings_page(content_frame, self.settings_categories[0])

    def _on_clean_audio_button_press(self):
        """Choose a recording and a destination, then clean it in the background."""
        source = filedialog.askopenfilename(
            parent=self.root,
            title="Select Audio to Clean",
            filetypes=[
                ("Audio Files", "*.wav *.mp3 *.m4a *.flac *.ogg *.opus *.aac *.webm"),
                ("All Files", "*.*"),
            ],
        )
        if not source:
            return

        recording = Path(source)
        destination = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save Cleaned Audio",
            initialdir=str(recording.parent),
            initialfile=f"{recording.stem}_cleaned.wav",
            defaultextension=".wav",
            filetypes=[("WAV Audio", "*.wav")],
            confirmoverwrite=False,
        )
        if not destination:
            return

        self.clean_audio_button.configure(text="Cleaning Audio...", state="disabled")
        self.log_message(f"Cleaning audio: {recording.name}")

        def clean():
            try:
                output_path = self.clean_audio_callback(source, destination)
            except Exception as error:
                self.schedule_on_main_thread(self._finish_audio_cleanup, None, str(error))
            else:
                self.schedule_on_main_thread(self._finish_audio_cleanup, output_path, None)

        try:
            threading.Thread(target=clean, daemon=True).start()
        except RuntimeError as error:
            self._finish_audio_cleanup(None, str(error))

    def _finish_audio_cleanup(self, output_path, error):
        self.clean_audio_button.configure(text="Clean Audio File", state="normal")
        if error is not None:
            self.log_message(f"Audio cleanup failed: {error}")
            messagebox.showerror("Audio Cleanup Failed", error, parent=self.root)
        else:
            self.log_message(f"Saved cleaned audio: {output_path}")
            messagebox.showinfo(
                "Audio Cleanup Complete", f"Saved cleaned audio to\n{output_path}", parent=self.root
            )

    def _on_transcribe_button_press(self):
        """Handles the transcribe audio file button press, opening a file dialog."""
        file_path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio Files", "*.wav *.mp3"), ("All Files", "*.*")]
        )
        if file_path:
            if self.transcribe_callback:
                # Pass the selected file path to the callback
                self.transcribe_callback(file_path)
            else:
                print("Transcribe callback not set.")
        else:
            print("No audio file selected.")

    def _on_batch_transcribe_button_press(self):
        """Selects multiple audio files and sends them to the batch queue."""
        file_paths = filedialog.askopenfilenames(
            title="Select Audio Files for Batch Transcription",
            filetypes=[
                ("Audio Files", "*.wav *.mp3 *.m4a *.flac *.ogg *.aac"),
                ("All Files", "*.*"),
            ],
        )
        if file_paths:
            if self.batch_transcribe_callback:
                self.batch_transcribe_callback(list(file_paths))
            else:
                print("Batch transcribe callback not set.")

    def show_settings_page(self, container_frame, category):
        """Shows the selected settings page and hides others."""
        # Hide all pages
        for page in self.pages.values():
            page.grid_forget() # Use grid_forget for CustomTkinter

        # Show the selected page
        page = self.pages.get(category)
        if page:
            page.grid(row=0, column=0, sticky="nsew") # Use grid for CustomTkinter

    def _on_escape_press(self, event=None):
        """Handles the Escape key press to exit fullscreen or close the app."""
        if self.root.attributes('-fullscreen'):
            self.root.attributes('-fullscreen', False)
            self.current_display_mode = "Windowed"
            self.root.geometry(self.current_resolution)
            self.center_window()
            self.display_mode_switch.deselect() # Update switch state
        else:
            self.destroy() # Close the app if not in fullscreen

    def _toggle_fullscreen(self):
        """Toggles between fullscreen and windowed mode."""
        is_fullscreen = not self.root.attributes('-fullscreen')
        self.root.attributes('-fullscreen', is_fullscreen)
        if is_fullscreen:
            self.current_display_mode = "Fullscreen"
        else:
            self.current_display_mode = "Windowed"
            self.current_resolution = self._normalize_resolution(self.current_resolution)
            self.root.geometry(self.current_resolution)
            self.center_window()
        if hasattr(self, "resolution_var"):
            self.resolution_var.set(self.current_resolution)
        self._save_settings()

    def _create_transcription_times_page(self, parent_frame):
        """Creates the content for the Transcription Times settings page."""
        ctk.CTkLabel(parent_frame, text="Transcription Time Estimates", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=20)

        tree_frame = ctk.CTkFrame(parent_frame)
        tree_frame.pack(fill="both", expand=True, padx=10, pady=10)

        style = ttk.Style()
        style.theme_use("default")
        style.configure("Treeview",
                        background="#2a2d2e",
                        foreground="white",
                        rowheight=25,
                        fieldbackground="#343638",
                        bordercolor="#343638",
                        borderwidth=0)
        style.map('Treeview', background=[('selected', '#22559b')])
        style.configure("Treeview.Heading",
                        background="#565b5e",
                        foreground="white",
                        relief="flat")
        style.map("Treeview.Heading",
                  background=[('active', '#3484F0')])

        tree = ttk.Treeview(tree_frame, columns=("Model Size", "Average Time"), show='headings')
        tree.heading("Model Size", text="Model Size")
        tree.heading("Average Time", text="Average Time (seconds)")
        tree.pack(fill="both", expand=True)

        try:
            with open(self.TRANSCRIPTION_TIMES_FILE, 'r') as f:
                times = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            times = {}

        # Support size-bucket lists: {"0-1MB": [..], "1-2MB": [..], ...}
        if isinstance(times, dict):
            for bucket, values in times.items():
                if isinstance(values, list) and values:
                    avg_time = sum(values) / len(values)
                    tree.insert("", "end", values=(bucket, f"{avg_time:.2f}"))
                elif isinstance(values, list):
                    tree.insert("", "end", values=(bucket, "—"))
                else:
                    try:
                        tree.insert("", "end", values=(bucket, f"{float(values):.2f}"))
                    except (TypeError, ValueError):
                        tree.insert("", "end", values=(bucket, "—"))

    def _parse_resolution(self, resolution):
        """Parses a resolution string into width and height integers."""
        try:
            width_str, height_str = resolution.lower().split("x")
            return int(width_str), int(height_str)
        except (ValueError, AttributeError):
            return self.MIN_WINDOW_WIDTH, self.MIN_WINDOW_HEIGHT

    def _normalize_resolution(self, resolution):
        """Clamps a resolution string so it respects the minimum window size."""
        width, height = self._parse_resolution(resolution)
        width = max(width, self.MIN_WINDOW_WIDTH)
        height = max(height, self.MIN_WINDOW_HEIGHT)
        return f"{width}x{height}"

    def _get_available_resolutions(self):
        """Returns a list of common resolutions, including current screen resolution."""
        resolutions = [
            f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}",
            "1920x1080", "1600x900", "1366x768", "1280x720", "1024x768"
        ]
        normalized = {self._normalize_resolution(value) for value in resolutions}
        ordered = sorted(normalized, key=lambda x: (int(x.split('x')[0]), int(x.split('x')[1])), reverse=True)
        if self.current_resolution in ordered:
            ordered.remove(self.current_resolution)
        ordered.insert(0, self.current_resolution)
        return ordered
    def _set_resolution(self, new_resolution):
        """Sets the window resolution and updates current_resolution."""
        normalized = self._normalize_resolution(new_resolution)
        self.current_resolution = normalized
        if self.current_display_mode == "Windowed":
            self.root.geometry(self.current_resolution)
            self.center_window()
        if hasattr(self, "resolution_var"):
            self.resolution_var.set(self.current_resolution)
        self._save_settings()
    def _set_hotkey(self, new_hotkey):
        """Sets the hotkey and updates current_hotkey."""
        self.current_hotkey = new_hotkey
        self._save_settings()

    def _load_settings(self):
        """Loads settings from the config file."""
        try:
            with open(self.CONFIG_FILE, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {} # Return empty dict if file not found or invalid

    def _save_settings(self):
        """Saves current settings to the config file."""
        settings = self._load_settings()
        settings.update({
            "resolution": self._normalize_resolution(self.current_resolution),
            "display_mode": self.current_display_mode,
            "hotkey": self.current_hotkey,
            "subtitle_defaults": self.subtitle_defaults,
            "recording_mode": getattr(self, "recording_mode", "both"),
            "transcription_model": getattr(self, "transcription_model", "openai/whisper-large-v3"),
            "remote_speakers_count": getattr(self, "remote_speakers_count", 2),
            "auto_transcribe": getattr(self, "auto_transcribe", True),
        })
        with open(self.CONFIG_FILE, 'w') as f:
            json.dump(settings, f, indent=4)

    def run(self):
        print("RecordingIndicatorGUI: Running main loop...")
        """Runs the CustomTkinter main loop."""
        self.root.mainloop()

    def center_window(self):
        """Centers the main CustomTkinter window on the screen."""
        self.root.update_idletasks() # Update "requested" geometry
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')

    def destroy(self):
        """Destroys the CustomTkinter window."""
        # Restore stdout before destroying to prevent errors
        sys.stdout = sys.__stdout__
        logging.getLogger().removeHandler(self.log_handler)
        self.root.destroy()

# Custom class to redirect stdout to a CustomTkinter CTkTextbox widget
class TextRedirector:
    def __init__(self, widget, root):
        self.widget = widget
        self.root = root
        self.stdout = sys.__stdout__ # Keep a reference to original stdout

    def write(self, text):
        if self.stdout:
            self.stdout.write(text) # Write to original stdout as well
        try:
            self.root.after(0, self._insert_text, text) # Schedule insert on main thread
        except Exception:
            pass

    def _insert_text(self, text):
        try:
            self.widget.configure(state='normal')
            self.widget.insert("end", text) # Use "end" for CTkTextbox
            self.widget.see("end") # Auto-scroll to the end
            self.widget.configure(state='disabled')
        except Exception:
            pass

    def flush(self):
        if self.stdout:
            self.stdout.flush()

# Custom logging handler to redirect log messages to a CustomTkinter CTkTextbox widget
class TextHandler(logging.Handler):
    def __init__(self, text_widget, root=None):
        super().__init__()
        self.text_widget = text_widget
        self.root = root

    def emit(self, record):
        msg = self.format(record)

        def _insert():
            try:
                self.text_widget.configure(state='normal')
                self.text_widget.insert("end", msg + '\n') # Use "end" for CTkTextbox
                self.text_widget.see("end")
                self.text_widget.configure(state='disabled')
            except Exception:
                pass

        if self.root is not None:
            try:
                self.root.after(0, _insert)
                return
            except Exception:
                return
        if threading.current_thread() is threading.main_thread():
            _insert()
