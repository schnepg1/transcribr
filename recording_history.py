import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

RECORDINGS_DIR = Path("recordings")
HISTORY_FILE = RECORDINGS_DIR / "history.json"

class RecordingHistoryManager:
    """Manages persistent history for recordings and transcriptions."""

    def __init__(self, history_file: Path = HISTORY_FILE):
        self.history_file = Path(history_file)
        self._lock = threading.Lock()
        self._ensure_storage()

    def _ensure_storage(self):
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.history_file.exists():
            self._save_raw([])

    def _load_raw(self) -> List[Dict[str, Any]]:
        if not self.history_file.exists():
            return []
        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_raw(self, data: List[Dict[str, Any]]):
        temp_file = self.history_file.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        temp_file.replace(self.history_file)

    def get_all(self) -> List[Dict[str, Any]]:
        """Returns all entries sorted newest to oldest."""
        with self._lock:
            entries = self._load_raw()
            return sorted(entries, key=lambda x: x.get("timestamp", ""), reverse=True)

    def get(self, entry_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for item in self._load_raw():
                if item.get("id") == entry_id:
                    return item
        return None

    def add_entry(
        self,
        entry_id: str,
        mode: str,
        duration: float,
        audio_path: str,
        mic_path: Optional[str] = None,
        desktop_path: Optional[str] = None,
        model: str = "openai/whisper-large-v3",
        status: str = "recording",
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates and saves a new history record."""
        now = datetime.now()
        mode_label = "Conversation" if mode == "both" else ("Desktop" if mode == "desktop" else "Microphone")
        if not title:
            title = f"{mode_label} - {now.strftime('%b %d, %H:%M')}"

        entry = {
            "id": entry_id,
            "title": title,
            "timestamp": now.isoformat(),
            "formatted_time": now.strftime("%Y-%m-%d %H:%M:%S"),
            "duration": round(duration, 2),
            "mode": mode,
            "audio_path": audio_path,
            "mic_path": mic_path,
            "desktop_path": desktop_path,
            "model": model,
            "status": status,
            "speaker_map": {
                "Mediator (You)": "Mediator (You)",
                "Remote Speaker 1": "Remote Speaker 1",
                "Remote Speaker 2": "Remote Speaker 2",
            },
            "segments": [],
            "full_text": "",
            "error": None,
        }

        with self._lock:
            entries = self._load_raw()
            entries.append(entry)
            self._save_raw(entries)

        return entry

    def update_entry(self, entry_id: str, **kwargs) -> Optional[Dict[str, Any]]:
        """Update fields of an existing entry."""
        with self._lock:
            entries = self._load_raw()
            target = None
            for item in entries:
                if item.get("id") == entry_id:
                    target = item
                    break

            if target is None:
                return None

            for key, val in kwargs.items():
                target[key] = val

            self._save_raw(entries)
            return target

    def set_transcript_result(
        self,
        entry_id: str,
        segments: List[Dict[str, Any]],
        full_text: str,
        speaker_map: Optional[Dict[str, str]] = None,
        model_used: Optional[str] = None,
    ):
        """Updates entry with finished transcription and segments."""
        with self._lock:
            entries = self._load_raw()
            target = None
            for item in entries:
                if item.get("id") == entry_id:
                    target = item
                    break

            if not target:
                return

            target["status"] = "completed"
            target["segments"] = segments
            target["full_text"] = full_text
            if speaker_map:
                target["speaker_map"] = speaker_map
            if model_used:
                target["model"] = model_used

            self._save_raw(entries)

    def rename_speaker(self, entry_id: str, old_speaker: str, new_speaker: str) -> Optional[Dict[str, Any]]:
        """Rename a speaker in an entry, updating all segments and the formatted full text."""
        with self._lock:
            entries = self._load_raw()
            target = None
            for item in entries:
                if item.get("id") == entry_id:
                    target = item
                    break

            if not target:
                return None

            speaker_map = target.get("speaker_map", {})
            speaker_map[old_speaker] = new_speaker
            target["speaker_map"] = speaker_map

            # Update segment speaker labels
            updated_segments = []
            for seg in target.get("segments", []):
                s = dict(seg)
                if s.get("speaker") == old_speaker:
                    s["speaker"] = new_speaker
                updated_segments.append(s)
            target["segments"] = updated_segments

            # Rebuild full_text
            lines = []
            for seg in updated_segments:
                spk = seg.get("speaker", "Speaker")
                start = seg.get("start", 0.0)
                txt = seg.get("text", "").strip()
                mm = int(start // 60)
                ss = int(start % 60)
                lines.append(f"[{mm:02d}:{ss:02d}] [{spk}]: {txt}")

            target["full_text"] = "\n".join(lines) if lines else target.get("full_text", "")
            self._save_raw(entries)
            return target

    def delete_entry(self, entry_id: str, delete_audio_files: bool = False) -> bool:
        """Deletes an entry from history and optionally removes audio files from disk."""
        with self._lock:
            entries = self._load_raw()
            target = None
            remaining = []
            for item in entries:
                if item.get("id") == entry_id:
                    target = item
                else:
                    remaining.append(item)

            if not target:
                return False

            if delete_audio_files:
                for key in ("audio_path", "mic_path", "desktop_path"):
                    p = target.get(key)
                    if p and os.path.isfile(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass

            self._save_raw(remaining)
            return True

    def export_transcript(self, entry_id: str, format_type: str = "txt", output_dir: Optional[Path] = None) -> Optional[Path]:
        """Exports the transcript as a .txt or .srt file."""
        entry = self.get(entry_id)
        if not entry:
            return None

        out_dir = Path(output_dir) if output_dir else RECORDINGS_DIR / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_title = "".join(c for c in entry.get("title", entry_id) if c.isalnum() or c in (" ", "-", "_")).strip()

        if format_type.lower() == "srt":
            out_file = out_dir / f"{safe_title}.srt"
            segments = entry.get("segments", [])
            lines = []
            for idx, seg in enumerate(segments, start=1):
                start = seg.get("start", 0.0)
                end = seg.get("end", start + 2.0)
                spk = seg.get("speaker", "")
                txt = seg.get("text", "")
                label = f"[{spk}]: {txt}" if spk else txt

                sh, sm, ss, sms = int(start // 3600), int((start % 3600) // 60), int(start % 60), int((start % 1) * 1000)
                eh, em, es, ems = int(end // 3600), int((end % 3600) // 60), int(end % 60), int((end % 1) * 1000)

                lines.append(f"{idx}\n{sh:02d}:{sm:02d}:{ss:02d},{sms:03d} --> {eh:02d}:{em:02d}:{es:02d},{ems:03d}\n{label}\n")

            out_file.write_text("\n".join(lines), encoding="utf-8")
            return out_file

        elif format_type.lower() == "json":
            out_file = out_dir / f"{safe_title}.json"
            out_file.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
            return out_file

        else:  # TXT
            out_file = out_dir / f"{safe_title}.txt"
            content = f"Title: {entry.get('title')}\nDate: {entry.get('formatted_time')}\nDuration: {entry.get('duration')}s\nModel: {entry.get('model')}\n\n"
            content += entry.get("full_text", "")
            out_file.write_text(content, encoding="utf-8")
            return out_file

history_manager = RecordingHistoryManager()
