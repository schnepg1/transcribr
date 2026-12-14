# TranscribR

A desktop app for recording, transcribing, and subtitling audio/video with Whisper.

## Installation and Setup

To set up and run this application on your computer, please follow these steps:

### Prerequisites

*   **Python 3.8 or higher**: If you don't have Python installed, you can download it from the official website: [https://www.python.org/downloads/](https://www.python.org/downloads/)
    *   **Important for Windows users**: When installing Python, make sure to check the box that says "Add Python to PATH" during the installation process.

### Steps

1.  **Open Command Prompt (CMD) or PowerShell**:
    *   On Windows, search for "cmd" or "PowerShell" in the Start menu and open it.
    *   Navigate to the directory where you have downloaded or cloned this project. You can do this using the `cd` command. For example, if your project is in `C:\Users\YourName\Downloads\insanelyfastwhispertest`, you would type:
        ```bash
        cd C:\Users\YourName\Downloads\insanelyfastwhispertest
        ```

2.  **Create a Virtual Environment (Recommended)**:
    A virtual environment helps manage project dependencies without interfering with other Python projects.
    ```bash
    python -m venv venv
    ```

3.  **Activate the Virtual Environment**:
    *   **On Windows (Command Prompt):**
        ```bash
        venv\Scripts\activate.bat
        ```
    *   **On Windows (PowerShell):**
        ```powershell
        .\venv\Scripts\Activate.ps1
        ```
    You should see `(venv)` at the beginning of your command prompt line, indicating that the virtual environment is active.

4.  **Install Required Libraries**:
    All necessary Python libraries are listed in `requirements.txt`. Install them using pip:
    ```bash
    pip install -r requirements.txt
    ```
    This step might take some time as it downloads and installs large machine learning libraries like `torch` and `transformers`.

5.  **Run the Application**:
    Once all dependencies are installed, you can start the application:
    ```bash
    python main.py
    ```

## How to Use the Application

*   The GUI window will appear.
*   **Start/Stop Recording**: Press `Ctrl + Alt + R` on your keyboard to start or stop audio recording.
*   **Transcribe Audio File**: Click the "Transcribe Audio File" button to select an existing audio file (`.wav` or `.mp3`) for transcription.
*   **Subtitle Video**: Click "Subtitle Video", choose a video and a Long-form or Short-form preset, then export a burned-in MP4, SRT, VTT, and timestamped JSON transcript.
    * Long-form uses a stable lower subtitle rail.
    * Short-form highlights each spoken word and places caption groups around the detected speaker when the optional video dependencies are installed.
    * The Subtitle Style Studio previews the selected video's aspect ratio and provides Clean, Bold Pop, Minimal, and Boxed visual presets.
    * Font, responsive size, nine-point placement, vertical offset, colors, outline, background opacity, and entry effects can be adjusted before rendering.
    * Choose **Auto: place around speaker** to retain face-aware short-form placement, or select a fixed grid position for consistent placement.
    * Enable **Cut waveform-confirmed quiet pauses** to scan the complete audio track with adaptive waveform energy while reliable word timestamps protect speech. Minimum quiet-pause length and speech padding are adjustable, leading and trailing pauses are included, and all caption timestamps are remapped to the edited timeline.
    * Rich styling is burned into the MP4 and saved in the timestamped JSON. SRT and VTT exports remain portable plain-text captions.
*   **Settings**: Click the "⚙️ Settings" button to adjust display settings or view transcription time estimates.
*   **Exit Fullscreen**: If in fullscreen mode, press `Esc` to exit fullscreen.
*   **Close Application**: Click the "X" button in the top right of the application window to close it.

## Clean a recording with Inworld Voice Isolator

With Python 3.10 or later, install the optional dependency from the project folder in your virtual environment.

```powershell
python -m pip install -r requirements-voice-isolation.txt
```

In the desktop app, click **Clean Audio File** below the transcription box, select a recording, and choose where to save the cleaned WAV. The app shows the saved path when cleanup finishes.

To clean a recording from the terminal, run the following command.

```powershell
python -m voice_isolation "recordings/my recording.wav" "recordings/my recording cleaned.wav" --json
```

The command runs the Inworld Voice Isolator recording model locally. The first run downloads and caches the 256 MB checkpoint. [Inworld model card](https://huggingface.co/inworld/voice-isolator)

The output is a mono, 48 kHz float WAV. Omit the output path to create `<input-stem>_cleaned.wav` next to the original. Choose a new filename if the output already exists. `--json` prints the absolute path in the `output_path` field and errors go to stderr with a nonzero exit code.

WAV, FLAC, MP3, and Ogg inputs use libsndfile. Install FFmpeg on `PATH` to read formats such as M4A and WebM. Device selection is automatic. Use `--device cpu` to force CPU or `--checkpoint path/to/denoiser.safetensors` to use a local copy of the model.

Python callers can reuse a loaded model across recordings.

```python
from voice_isolation import VoiceCleaner

cleaner = VoiceCleaner()
cleaned = cleaner.clean_file("recordings/my recording.wav")
```

For an agent working in this repository, use the [clean-recording skill](.agents/skills/clean-recording/SKILL.md).

## Troubleshooting

*   **"Could not get source code" or installation errors**: If you encounter errors during `pip install`, especially on Windows, it might be related to how Python was installed (e.g., via Windows Store). Ensure Python is added to your system's PATH.
*   **No sound playback**: The application uses `winsound` for playing "on" and "off" sounds. This is a Windows-specific module. If you are not on Windows, these sounds will not play, but the core transcription functionality will still work.
*   **GPU not detected**: The application attempts to use a CUDA-enabled GPU if available. If not, it automatically falls back to CPU. Transcription on CPU will be significantly slower.
*   **Video rendering unavailable**: Install FFmpeg and FFprobe and make sure both commands are available on `PATH`.
*   **Enable face-aware short-form placement**: Install the optional video dependencies with `pip install -r requirements-video.txt`. Without OpenCV, short-form captions use deterministic safe-zone placement instead.
