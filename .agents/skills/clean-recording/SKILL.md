---
name: clean-recording
description: Clean a local audio recording by isolating foreground speech with Inworld Voice Isolator. Use for reducing background noise, music, or room sound in a recording and returning a separate cleaned WAV.
---

# Clean a recording

Run the command from the repository root that contains `voice_isolation.py`. Use the project virtual environment's Python (`.\venv\Scripts\python.exe` on Windows when present, or `python` with the environment active).

```powershell
python -m voice_isolation "path/to/recording.wav" "path/to/recording cleaned.wav" --json
```

- Use the requested local recording and output path. If no output path was specified, omit it to write `<input-stem>_cleaned.wav` beside the original. If that name is already taken, choose a fresh filename.
- If dependencies are missing, run `python -m pip install -r requirements-voice-isolation.txt` with the same interpreter. The first run downloads the model weights. Audio processing stays local. M4A and WebM decoding requires FFmpeg on `PATH`.
- Let the process finish. If automatic device selection fails with a GPU or memory error, retry once with `--device cpu`. After a successful run, check that `output_path` from stdout exists and return that path to the user. The result is a mono, 48 kHz float WAV.

Inworld emphasizes foreground voices. For meetings and interviews, overlapping quieter speakers can be attenuated. Keep the original available for comparison.
