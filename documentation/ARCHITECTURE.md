# System Architecture & Technical Documentation

This document describes the design, audio routing pipeline, speaker diarization engine, and model inference architecture of the Insanely Fast Whisper application.

---

## 1. End-to-End System Architecture

The application replaces external recording tools (like OBS Studio) with a self-contained, low-latency audio capture and automatic speech recognition pipeline.

![End-to-End System Architecture](./system_architecture.svg)

### Mermaid Diagram Source
```mermaid
flowchart TD
    subgraph AudioEngine [1. Audio Capture Engine]
        WASAPI[pyaudiowpatch WASAPI Loopback] --> TrackR[Right: Computer Audio]
        MIC[pyaudiowpatch Input Stream] --> TrackL[Left: Microphone Audio]
        TrackL --> Syncer[Stereo Synchronizer & Mixer]
        TrackR --> Syncer
        Syncer --> WAV[WAV File Generator]
    end

    subgraph ProcessingEngine [2. Processing & Intelligence]
        WAV --> AutoQ[Background Task Queue]
        AutoQ --> ModeCheck{Dual Track or Mono?}
        ModeCheck -->|Dual Track| Diarize[Channel-Isolated Diarizer]
        ModeCheck -->|Single Track| Standard[Direct Transcription]
        Diarize --> ModelRouter{Active Model}
        Standard --> ModelRouter
        ModelRouter -->|Whisper| WModel[Whisper Large-v3]
        ModelRouter -->|Parakeet| PModel[Parakeet TDT]
    end

    subgraph Storage & UI [3. Storage & User Interface]
        WModel --> HistStore[(recordings/history.json)]
        PModel --> HistStore
        HistStore --> HistUI[Recording History Dialog / Tab]
        HistUI --> Actions[Play Audio / Copy Text / Export SRT-TXT / Re-transcribe]
    end
```

---

## 2. Audio Capture Engine (`audio_recorder.py`)

### Problem Solved
Traditional setups required running OBS Studio in parallel with a virtual audio cable to capture both computer sound (Zoom, Google Meet, YouTube) and a microphone. This often introduced driver conflicts, audio clock drift, and significant CPU overhead.

### Technical Solution
* **Windows WASAPI Loopback via `pyaudiowpatch`:** Directly hooks into the Windows Audio Session API to intercept whatever audio plays through the default speakers or headphones.
* **The "Silence Freeze" Keep-Alive:** By default, Windows WASAPI loopback stops sending audio buffers if nothing is playing through the system speakers (e.g. during a pause in conversation). `audio_recorder.py` runs a background zero-sample keep-alive output stream to keep the WASAPI hardware clock ticking in real-time, preventing timestamp drift.
* **Synchronized Dual-Stream Resampling:**
  * Input channels (e.g. 7.1 surround sound or stereo) are downmixed to clean mono.
  * Polyphase resampling (`scipy.signal.resample_poly`) converts varying hardware sample rates (44.1 kHz, 48 kHz, 96 kHz) to uniform 16,000 Hz float32 arrays required by Whisper and Parakeet.
* **Three Recording Modes:**
  1. **Both (Conversation / Mediation Mode):** Records your microphone on Track 1 and computer sound on Track 2.
  2. **Computer Audio Only:** Intercepts system sound (calls, video streams, webinars).
  3. **Microphone Only:** Standard dictation.

---

## 3. 2-Tier Hybrid Diarization for Mediation & Multi-Party Calls

In mediation, legal interviews, or multi-party video conferences, a mediator speaks with two or more participants over a remote call (e.g. Zoom or Microsoft Teams).

![2-Tier Hybrid Diarization Architecture for Mediation](./mediation_diarization.svg)

### Mermaid Diagram Source
```mermaid
flowchart TD
    subgraph AudioCapture [Tier 1: Physical Hardware Separation]
        M[Your Microphone] -->|Track 1| You["You (Mediator) - 100% Isolated"]
        PC[WASAPI Loopback] -->|Track 2| Remote["Remote Track (Party A + Party B)"]
    end

    subgraph Diarization [Tier 2: Remote Acoustic Diarization]
        Remote --> VAD[Speech Segment Detection]
        VAD --> Embed[Voiceprint Extraction / Clustering]
        Embed --> S1["Party A (Speaker 1)"]
        Embed --> S2["Party B (Speaker 2)"]
    end

    subgraph MergedTranscript [Chronological Conversation]
        You --> Chrono[Time-Aligned Conversation Merger]
        S1 --> Chrono
        S2 --> Chrono
        Chrono --> Output["Formatted Transcript with 3 Distinct Speakers"]
    end
```

### Why Traditional Diarization Fails in Meetings
When all participants are mixed into a single audio track, machine-learning diarization models often confuse the mediator with remote participants when voices overlap or sound similar.

### The 2-Tier Hybrid Advantage
1. **Tier 1 (Hardware-Locked Mediator Isolation):**
   * The mediator's voice is captured on **Track 1 (`rec_id_mic.wav`)**.
   * Because it is physically isolated from the computer audio, there is **zero crosstalk and zero possibility of misattribution**, even if both parties interrupt the mediator.
2. **Tier 2 (Remote Multi-Speaker Acoustic Clustering):**
   * The computer audio track contains only the remote parties (Party A and Party B).
   * For each timestamped speech segment, the pipeline extracts a **51-dimensional acoustic voiceprint**:
     * 20 MFCC coefficients (mean & standard deviation) for vocal timbre
     * Spectral centroid (mean & standard deviation) for pitch frequency
     * Spectral contrast (7 frequency bands) for harmonic distribution
     * Root-mean-square (RMS) energy
   * An Agglomerative Clustering model with a cosine similarity metric clusters the utterances into distinct speakers (`Remote Speaker 1` and `Remote Speaker 2`).
3. **Chronological Alignment:**
   * Speech segments from Track 1 and Track 2 are merged by timestamp order into a unified, formatted conversation transcript:
     ```text
     [00:03] [Mediator (You)]: Welcome both of you. Let's start with party A's statement.
     [00:08] [Remote Speaker 1]: Thank you. The agreed delivery date was the 15th.
     [00:14] [Remote Speaker 2]: That's not what was in the contract clause.
     [00:20] [Mediator (You)]: Let's review the document together.
     ```

---

## 4. Persistent Recording History & Speaker Renaming

Stored in [`recordings/history.json`](file:///g:/Coding/Projects/insanelyfastwhispertest/recordings/history.json) and managed through [`history_window.py`](file:///g:/Coding/Projects/insanelyfastwhispertest/history_window.py):

* **Search & Filter:** Instant search across recording titles, audio modes, and spoken keywords.
* **Integrated Audio Playback:** Listen to the synchronized mixed audio directly within the app using the `▶ Play Audio` / `⏸ Pause` controls or open the file folder.
* **1-Click Speaker Renaming:** Click on `Remote Speaker 1`, type `Sarah (Party A)`, and apply. Every segment and timestamp across the entire meeting updates instantly.
* **Export Options:** One-click export to:
  * Plain text (`.txt`)
  * Timestamped subtitles (`.srt`)
  * Full metadata and segment structure (`.json`)

---

## 5. Model Switcher: Whisper Large-v3 vs. NVIDIA Parakeet TDT

The application features a runtime model switcher accessible via `⚙️ Settings -> Audio & Model`:

| Feature | OpenAI Whisper Large-v3 | NVIDIA Parakeet TDT 0.6B v3 |
| :--- | :--- | :--- |
| **Model Architecture** | Encoder-Decoder Transformer (~1.55B params) | FastConformer Token-and-Duration Transducer (~600M params) |
| **Throughput / Speed** | ~146× Real-Time Factor (GPU) | **~3,330× Real-Time Factor (GPU, up to 20× faster)** |
| **English WER** | ~7.44% | **~6.32% (Higher accuracy on fast speech)** |
| **Meeting Audio WER** | ~15.95% (AMI benchmark) | **~11.39% (Significantly better on conversational speech)** |
| **Language Coverage** | 99+ Languages + Built-in Translation | 25 European Languages (v3) |
| **Best Used For** | Subtitle video burning, non-European languages, translation | Ultra-fast meeting transcripts, interviews, daily dictation |
