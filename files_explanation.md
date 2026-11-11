# Project File Explanations

This document explains what each file in this project does in simple terms.

## Core Files (The "Brain" and "Face")

*   **`main.py`**: This is the "brain" of the application. It handles the actual recording of your voice, listens for the keyboard shortcut (Ctrl+Alt+R), and runs the powerful AI (Whisper) that turns your speech into text.
*   **`gui_app.py`**: This is the "face" of the application. It creates the window you see on your screen, with the buttons, progress bars, and the area where your transcribed text appears.

## Settings and Data (The "Memory")

*   **`config.json`**: This file remembers your preferences, like whether the window should be fullscreen and what size it should be.
*   **`transcription_times.json`**: The app uses this to learn how fast your computer works. It remembers how long previous transcriptions took so it can give you a better estimate (ETA) next time.
*   **`requirements.txt`**: Think of this as a "grocery list" of all the special software tools (libraries) the app needs to run correctly.

## Helpers and Shortcuts

*   **`start_app.bat`**: A simple shortcut script. You can double-click this to start the app easily without having to type any commands.
*   **`main.spec`**: A set of technical instructions used to bundle all these files together into a single "Main.exe" file that can be shared with others.
*   **`README.md`**: The main instruction manual for the project, explaining how to set it up and use it.

## Sounds and Audio

*   **`on.wav`**: The "beep" you hear when you start recording.
*   **`off.wav`**: The "beep" you hear when you stop recording.
*   **`recorded_audio.wav`**: A temporary file where your voice is stored immediately after you finish talking, just before it's turned into text.
*   **`transcription_job.wav`**: Another temporary file used by the app to process audio and turn it into text.

## Folders (The "Storage")

*   **`transcriptions/`**: This is your digital notebook. Every time the app turns your speech into text, it saves a copy here with a timestamp so you don't lose it.
*   **`venv/`**: Short for "Virtual Environment." It's a private folder where the app keeps all its specific "grocery list" items so they don't get mixed up with other software on your computer.
*   **`build/` and `dist/`**: These folders are automatically created when the app is being turned into a standalone `.exe`. The final finished app lives in the `dist/` folder.
*   **`.vscode/`**: Contains settings for the code editor used to build this app.
*   **`.git/`**: A hidden folder that keeps track of all the changes made to the code over time.
