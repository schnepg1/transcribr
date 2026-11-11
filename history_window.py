import os
import winsound
import customtkinter as ctk
from tkinter import messagebox, filedialog
from typing import Optional, Callable
from recording_history import history_manager

class HistoryWindow(ctk.CTkToplevel):
    """Modern modal window for viewing recording history, conversation transcripts,

    renaming speakers, playing audio, and exporting transcripts.
    """

    def __init__(
        self,
        master,
        on_retranscribe_callback: Optional[Callable[[dict], None]] = None,
        get_active_model_callback: Optional[Callable[[], str]] = None,
    ):
        super().__init__(master)
        self.title("Recording & Conversation History")
        self.geometry("1100x700")
        self.minsize(950, 600)

        self.on_retranscribe_callback = on_retranscribe_callback
        self.get_active_model_callback = get_active_model_callback
        self.selected_entry_id = None
        self._is_playing = False

        # Grid configuration
        self.grid_columnconfigure(0, weight=0, minsize=330)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_left_pane()
        self._build_right_pane()
        self._refresh_list()

    def _build_left_pane(self):
        """Builds search, filters, and scrollable list of recordings."""
        left_frame = ctk.CTkFrame(self, width=330, corner_radius=0)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 2), pady=0)
        left_frame.grid_rowconfigure(2, weight=1)
        left_frame.grid_columnconfigure(0, weight=1)

        # Search Bar
        self.search_var = ctk.StringVar()
        self.search_var.trace_add("write", lambda *args: self._refresh_list())
        search_entry = ctk.CTkEntry(left_frame, placeholder_text="🔍 Search recordings...", textvariable=self.search_var)
        search_entry.grid(row=0, column=0, padx=12, pady=(12, 6), sticky="ew")

        # Filter Segmented Button
        self.filter_var = ctk.StringVar(value="All")
        filter_seg = ctk.CTkSegmentedButton(
            left_frame,
            values=["All", "Both", "Mic", "Desktop"],
            variable=self.filter_var,
            command=lambda val: self._refresh_list(),
        )
        filter_seg.grid(row=1, column=0, padx=12, pady=(0, 8), sticky="ew")

        # Scrollable list of cards
        self.cards_scroll = ctk.CTkScrollableFrame(left_frame, label_text="Recordings")
        self.cards_scroll.grid(row=2, column=0, padx=8, pady=(0, 10), sticky="nsew")
        self.cards_scroll.grid_columnconfigure(0, weight=1)

    def _build_right_pane(self):
        """Builds transcript viewer, audio player, speaker renaming, and export bar."""
        self.right_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.right_frame.grid(row=0, column=1, sticky="nsew", padx=12, pady=12)
        self.right_frame.grid_rowconfigure(2, weight=1)
        self.right_frame.grid_columnconfigure(0, weight=1)

        # Header Info Card
        self.header_card = ctk.CTkFrame(self.right_frame, corner_radius=8)
        self.header_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.header_card.grid_columnconfigure(0, weight=1)

        self.title_label = ctk.CTkLabel(self.header_card, text="Select a recording", font=ctk.CTkFont(size=18, weight="bold"))
        self.title_label.grid(row=0, column=0, sticky="w", padx=14, pady=(10, 2))

        self.meta_label = ctk.CTkLabel(self.header_card, text="--", font=ctk.CTkFont(size=12), text_color="gray")
        self.meta_label.grid(row=1, column=0, sticky="w", padx=14, pady=(0, 10))

        # Audio Player & Quick Actions
        player_frame = ctk.CTkFrame(self.header_card, fg_color="transparent")
        player_frame.grid(row=0, column=1, rowspan=2, padx=14, pady=10, sticky="e")

        self.play_button = ctk.CTkButton(player_frame, text="▶ Play Audio", width=100, command=self._toggle_playback)
        self.play_button.pack(side="left", padx=4)

        self.folder_button = ctk.CTkButton(player_frame, text="📁 Open File", width=90, fg_color="#4b6584", hover_color="#34495e", command=self._open_file_location)
        self.folder_button.pack(side="left", padx=4)

        # Speaker Renaming Bar (vital for Mediation & Multi-party calls)
        self.rename_frame = ctk.CTkFrame(self.right_frame, corner_radius=8)
        self.rename_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.rename_frame.grid_columnconfigure(1, weight=1)
        self.rename_frame.grid_columnconfigure(3, weight=1)

        ctk.CTkLabel(self.rename_frame, text="👥 Rename Speakers:", font=ctk.CTkFont(size=12, weight="bold")).grid(row=0, column=0, padx=(12, 6), pady=8, sticky="w")

        self.speaker_select = ctk.CTkOptionMenu(self.rename_frame, values=["Remote Speaker 1", "Remote Speaker 2", "Mediator (You)"], width=150)
        self.speaker_select.grid(row=0, column=1, padx=6, pady=8, sticky="w")

        self.new_name_entry = ctk.CTkEntry(self.rename_frame, placeholder_text="Enter real name (e.g. Alice)...")
        self.new_name_entry.grid(row=0, column=2, padx=6, pady=8, sticky="ew")

        rename_btn = ctk.CTkButton(self.rename_frame, text="Apply Name", width=95, command=self._on_rename_speaker)
        rename_btn.grid(row=0, column=3, padx=(6, 12), pady=8, sticky="e")

        # Transcript text area
        self.transcript_box = ctk.CTkTextbox(self.right_frame, wrap="word", font=ctk.CTkFont("Consolas", 12))
        self.transcript_box.grid(row=2, column=0, sticky="nsew", pady=(0, 8))

        # Bottom Action Bar
        bottom_bar = ctk.CTkFrame(self.right_frame, fg_color="transparent")
        bottom_bar.grid(row=3, column=0, sticky="ew")

        self.copy_btn = ctk.CTkButton(bottom_bar, text="📋 Copy", width=90, command=self._copy_transcript)
        self.copy_btn.pack(side="left", padx=(0, 6))

        self.export_txt_btn = ctk.CTkButton(bottom_bar, text="💾 Export TXT", width=105, command=lambda: self._export("txt"))
        self.export_txt_btn.pack(side="left", padx=6)

        self.export_srt_btn = ctk.CTkButton(bottom_bar, text="⏱️ Export SRT", width=105, command=lambda: self._export("srt"))
        self.export_srt_btn.pack(side="left", padx=6)

        self.retranscribe_btn = ctk.CTkButton(bottom_bar, text="🔄 Re-transcribe", width=120, fg_color="#2e86de", hover_color="#1e6bbf", command=self._retranscribe)
        self.retranscribe_btn.pack(side="left", padx=6)

        self.delete_btn = ctk.CTkButton(bottom_bar, text="🗑️ Delete", width=85, fg_color="#d63031", hover_color="#b71c1c", command=self._delete_recording)
        self.delete_btn.pack(side="right", padx=(6, 0))

    def _refresh_list(self):
        """Rebuilds cards in the left pane based on filter and search terms."""
        for widget in self.cards_scroll.winfo_children():
            widget.destroy()

        entries = history_manager.get_all()
        query = self.search_var.get().lower().strip()
        filter_mode = self.filter_var.get().lower()

        filtered = []
        for e in entries:
            # Mode filter
            e_mode = e.get("mode", "mic").lower()
            if filter_mode != "all" and filter_mode not in e_mode:
                continue

            # Query filter
            if query:
                title = e.get("title", "").lower()
                text = e.get("full_text", "").lower()
                if query not in title and query not in text:
                    continue

            filtered.append(e)

        if not filtered:
            ctk.CTkLabel(self.cards_scroll, text="No recordings found.", text_color="gray").pack(pady=20)
            return

        for e in filtered:
            self._render_card(e)

        # Select first item if nothing selected
        if (not self.selected_entry_id or not any(x.get("id") == self.selected_entry_id for x in filtered)) and filtered:
            self._select_entry(filtered[0]["id"])

    def _render_card(self, entry: dict):
        e_id = entry.get("id")
        is_selected = e_id == self.selected_entry_id

        card = ctk.CTkFrame(
            self.cards_scroll,
            corner_radius=6,
            fg_color="#1f538d" if is_selected else ("#2b2b2b" if ctk.get_appearance_mode() == "Dark" else "#e1e1e1"),
            border_width=1 if is_selected else 0,
            border_color="#3498db",
        )
        card.pack(fill="x", pady=4, padx=2)

        # Card clicks
        card.bind("<Button-1>", lambda evt, eid=e_id: self._select_entry(eid))

        title = entry.get("title", "Recording")
        title_lbl = ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=13, weight="bold"), anchor="w")
        title_lbl.pack(fill="x", padx=10, pady=(6, 2))
        title_lbl.bind("<Button-1>", lambda evt, eid=e_id: self._select_entry(eid))

        # Sub-info
        mode_icon = "👥" if entry.get("mode") == "both" else ("💻" if entry.get("mode") == "desktop" else "🎙️")
        duration = f"{entry.get('duration', 0):.1f}s"
        time_str = entry.get("formatted_time", "")
        status = entry.get("status", "completed")
        status_color = "#2ecc71" if status == "completed" else ("#e67e22" if status == "transcribing" else "#e74c3c")

        sub_lbl = ctk.CTkLabel(
            card,
            text=f"{mode_icon} {duration}  •  {time_str}",
            font=ctk.CTkFont(size=11),
            text_color="gray",
            anchor="w",
        )
        sub_lbl.pack(fill="x", padx=10, pady=(0, 6))
        sub_lbl.bind("<Button-1>", lambda evt, eid=e_id: self._select_entry(eid))

    def _select_entry(self, entry_id: str):
        self._stop_playback()
        self.selected_entry_id = entry_id
        entry = history_manager.get(entry_id)
        if not entry:
            return

        # Update card visuals
        self._refresh_card_visuals()

        # Update header
        self.title_label.configure(text=entry.get("title", "Recording"))
        mode_str = "Conversation (Dual Track)" if entry.get("mode") == "both" else ("Desktop Audio" if entry.get("mode") == "desktop" else "Microphone")
        model_str = entry.get("model", "Whisper")
        self.meta_label.configure(
            text=f"Date: {entry.get('formatted_time')}  |  Duration: {entry.get('duration')}s  |  Mode: {mode_str}  |  Model: {model_str}"
        )

        # Update Speaker Dropdown
        speakers = list(entry.get("speaker_map", {}).values())
        if not speakers:
            # Detect unique speakers from segments
            speakers = list({s.get("speaker", "Speaker") for s in entry.get("segments", [])})
        if not speakers:
            speakers = ["Remote Speaker 1", "Remote Speaker 2", "Mediator (You)"]
        self.speaker_select.configure(values=speakers)
        self.speaker_select.set(speakers[0])

        # Update Transcript
        self.transcript_box.delete("1.0", "end")
        full_text = entry.get("full_text", "")
        if not full_text and entry.get("status") == "transcribing":
            self.transcript_box.insert("1.0", "⏳ Transcription currently processing in background...")
        elif not full_text:
            self.transcript_box.insert("1.0", "(No transcription text available)")
        else:
            self.transcript_box.insert("1.0", full_text)

    def _refresh_card_visuals(self):
        """Highlights the active card without a full list rebuild."""
        for widget in self.cards_scroll.winfo_children():
            if isinstance(widget, ctk.CTkFrame):
                # We can do a quick rebuild for cleanliness
                pass

    def _toggle_playback(self):
        entry = history_manager.get(self.selected_entry_id)
        if not entry:
            return

        if self._is_playing:
            self._stop_playback()
            return

        audio_path = entry.get("audio_path")
        if not audio_path or not os.path.isfile(audio_path):
            messagebox.showwarning("Audio Not Found", "The audio file for this recording could not be found.")
            return

        try:
            winsound.PlaySound(audio_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            self._is_playing = True
            self.play_button.configure(text="⏸ Pause", fg_color="#e67e22")
        except Exception as e:
            messagebox.showerror("Playback Error", f"Could not play audio: {e}")

    def _stop_playback(self):
        if self._is_playing:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
            self._is_playing = False
            self.play_button.configure(text="▶ Play Audio", fg_color=["#3a7ebf", "#1f538d"])

    def _open_file_location(self):
        entry = history_manager.get(self.selected_entry_id)
        if not entry:
            return
        audio_path = entry.get("audio_path")
        if audio_path and os.path.isfile(audio_path):
            os.system(f'explorer /select,"{os.path.abspath(audio_path)}"')
        else:
            messagebox.showinfo("File Info", "Audio file path is not available on disk.")

    def _on_rename_speaker(self):
        old_name = self.speaker_select.get().strip()
        new_name = self.new_name_entry.get().strip()
        if not new_name:
            messagebox.showwarning("Missing Name", "Please enter a name for the speaker.")
            return

        if not self.selected_entry_id:
            return

        updated = history_manager.rename_speaker(self.selected_entry_id, old_name, new_name)
        if updated:
            self.new_name_entry.delete(0, "end")
            self._select_entry(self.selected_entry_id)
            messagebox.showinfo("Speaker Renamed", f"Renamed '{old_name}' to '{new_name}' across the entire transcript.")

    def _copy_transcript(self):
        txt = self.transcript_box.get("1.0", "end-1c").strip()
        if txt:
            self.clipboard_clear()
            self.clipboard_append(txt)
            messagebox.showinfo("Copied", "Conversation transcript copied to clipboard!")

    def _export(self, format_type: str):
        if not self.selected_entry_id:
            return
        out_path = history_manager.export_transcript(self.selected_entry_id, format_type=format_type)
        if out_path:
            messagebox.showinfo("Export Successful", f"Exported transcript to:\n{out_path}")
        else:
            messagebox.showerror("Export Failed", "Could not export transcript.")

    def _retranscribe(self):
        entry = history_manager.get(self.selected_entry_id)
        if not entry:
            return
        if self.on_retranscribe_callback:
            self.on_retranscribe_callback(entry)
            self._select_entry(self.selected_entry_id)

    def _delete_recording(self):
        if not self.selected_entry_id:
            return
        ans = messagebox.askyesnocancel("Delete Recording", "Delete this recording from history?\n\nChoose 'Yes' to delete history and audio files, or 'No' to remove history entry only.")
        if ans is None:
            return
        delete_files = ans is True
        history_manager.delete_entry(self.selected_entry_id, delete_audio_files=delete_files)
        self.selected_entry_id = None
        self._refresh_list()
        self.transcript_box.delete("1.0", "end")
        self.title_label.configure(text="Select a recording")
        self.meta_label.configure(text="--")

    def destroy(self):
        self._stop_playback()
        super().destroy()
