from pathlib import Path
from typing import Callable, Dict, List, Optional, Any
import numpy as np
import librosa
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

def extract_voice_features(y: np.ndarray, sr: int) -> np.ndarray:
    """Extracts an acoustic voiceprint feature vector for an audio segment."""
    if len(y) < int(sr * 0.1):  # Less than 100ms
        return np.zeros(51, dtype=np.float32)

    try:
        # 1. 20 MFCCs (captures vocal tract shape / timbre)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        # 2. Spectral centroid (brightness / pitch register)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        cent_mean = np.array([np.mean(centroid)])
        cent_std = np.array([np.std(centroid)])

        # 3. Spectral contrast (harmonic vs noise distribution, 7 bands)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        contrast_mean = np.mean(contrast, axis=1)

        # 4. Root-mean-square energy
        rms = librosa.feature.rms(y=y)
        rms_mean = np.array([np.mean(rms)])
        rms_std = np.array([np.std(rms)])

        features = np.concatenate([mfcc_mean, mfcc_std, cent_mean, cent_std, contrast_mean, rms_mean, rms_std])
        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return np.zeros(51, dtype=np.float32)

def cluster_remote_speakers(
    audio_path: str,
    segments: List[Dict[str, Any]],
    n_speakers: int = 2,
    log: Optional[Callable[[str], None]] = None,
) -> List[Dict[str, Any]]:
    """Clusters segments of the remote computer track into distinct speaker labels (e.g.

    Remote Speaker 1 vs Remote Speaker 2).
    """
    if not segments or n_speakers <= 1 or len(segments) < n_speakers:
        for s in segments:
            s["speaker"] = "Remote Speaker 1"
        return segments

    try:
        y, sr = librosa.load(audio_path, sr=16000)
    except Exception as e:
        if log:
            log(f"Warning: Could not load remote audio for clustering: {e}")
        for s in segments:
            s["speaker"] = "Remote Speaker 1"
        return segments

    features_list = []
    valid_indices = []

    for idx, seg in enumerate(segments):
        start_sec = seg.get("start", 0.0)
        end_sec = seg.get("end", start_sec + 0.5)
        start_sample = max(0, int(start_sec * sr))
        end_sample = min(len(y), int(end_sec * sr))

        if end_sample > start_sample:
            seg_audio = y[start_sample:end_sample]
            feat = extract_voice_features(seg_audio, sr)
            features_list.append(feat)
            valid_indices.append(idx)

    if len(features_list) < n_speakers:
        for s in segments:
            s["speaker"] = "Remote Speaker 1"
        return segments

    X = np.array(features_list)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Cluster using Agglomerative Clustering (effective for acoustic feature vectors)
    n_clusters = min(n_speakers, len(X))
    clustering = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine", linkage="average")
    labels = clustering.fit_predict(X_scaled)

    # Map cluster IDs to stable labels ordered by first appearance in conversation
    cluster_order = {}
    next_speaker_num = 1
    for label in labels:
        if label not in cluster_order:
            cluster_order[label] = f"Remote Speaker {next_speaker_num}"
            next_speaker_num += 1

    for i, idx in enumerate(valid_indices):
        segments[idx]["speaker"] = cluster_order.get(labels[i], "Remote Speaker 1")

    return segments

def format_conversation(segments: List[Dict[str, Any]]) -> str:
    """Formats segments into a clean, human-readable conversation transcript."""
    lines = []
    for s in segments:
        spk = s.get("speaker", "Speaker")
        start = s.get("start", 0.0)
        txt = s.get("text", "").strip()
        if not txt:
            continue
        mm = int(start // 60)
        ss = int(start % 60)
        lines.append(f"[{mm:02d}:{ss:02d}] [{spk}]: {txt}")
    return "\n".join(lines)

def process_conversation_transcription(
    transcribe_fn: Callable[[str], List[Dict[str, Any]]],
    mic_audio_path: str,
    desktop_audio_path: str,
    remote_speaker_count: int = 2,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Transcribes both tracks, isolates the Mediator on Track 1, performs acoustic

    diarization on Track 2, and merges all utterances chronologically.
    """
    if log:
        log("Transcribing Track 1 (Microphone / Mediator)...")
    mic_raw_segments = transcribe_fn(mic_audio_path)
    mic_segments = []
    for s in mic_raw_segments:
        txt = s.get("text", "").strip()
        if txt:
            mic_segments.append({
                "speaker": "Mediator (You)",
                "start": s.get("start", 0.0),
                "end": s.get("end", s.get("start", 0.0) + 1.0),
                "text": txt,
                "track": "mic",
            })

    if log:
        log("Transcribing Track 2 (Computer / Remote Audio)...")
    desktop_raw_segments = transcribe_fn(desktop_audio_path)
    desktop_segments = []
    for s in desktop_raw_segments:
        txt = s.get("text", "").strip()
        if txt:
            desktop_segments.append({
                "speaker": "Remote Speaker",
                "start": s.get("start", 0.0),
                "end": s.get("end", s.get("start", 0.0) + 1.0),
                "text": txt,
                "track": "desktop",
            })

    # Diarize remote speakers if enabled
    if remote_speaker_count > 1 and desktop_segments:
        if log:
            log(f"Separating {remote_speaker_count} remote participants via voice clustering...")
        desktop_segments = cluster_remote_speakers(
            desktop_audio_path,
            desktop_segments,
            n_speakers=remote_speaker_count,
            log=log,
        )

    # Merge chronologically
    all_segments = mic_segments + desktop_segments
    all_segments.sort(key=lambda x: x.get("start", 0.0))

    full_text = format_conversation(all_segments)

    speaker_map = {"Mediator (You)": "Mediator (You)"}
    for i in range(1, max(2, remote_speaker_count) + 1):
        speaker_map[f"Remote Speaker {i}"] = f"Remote Speaker {i}"

    return {
        "segments": all_segments,
        "full_text": full_text,
        "speaker_map": speaker_map,
    }
