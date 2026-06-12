"""
=============================================================================
DEEPFAKE AUDIO DETECTION — Inference Script
=============================================================================
Usage:
    python predict.py  --audio path/to/audio.wav
    python predict.py  --audio path/to/audio.wav  --model models/deepfake_detector.pkl
    python predict.py  --folder path/to/test_folder/  --output results.csv
=============================================================================
"""

import argparse
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import librosa

warnings.filterwarnings("ignore")


# ─── Feature extraction (mirrors train.py) ────────────────────────────────────
SR          = 16000
DURATION    = 4.0
N_MFCC      = 40
N_FFT       = 2048
HOP_LENGTH  = 512

from scipy.stats import skew, kurtosis


def load_audio(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True, duration=DURATION)
    target_len = int(SR * DURATION)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="reflect")
    else:
        y = y[:target_len]
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    return y


def extract_features(y: np.ndarray) -> np.ndarray:
    feats = []

    mfcc   = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    delta1 = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    for coeff_mat in [mfcc, delta1, delta2]:
        feats += list(np.mean(coeff_mat, axis=1))
        feats += list(np.std(coeff_mat, axis=1))

    spec_centroid  = librosa.feature.spectral_centroid(y=y, sr=SR)
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=SR)
    spec_rolloff   = librosa.feature.spectral_rolloff(y=y, sr=SR, roll_percent=0.85)
    spec_flatness  = librosa.feature.spectral_flatness(y=y)
    zcr            = librosa.feature.zero_crossing_rate(y)

    for feat in [spec_centroid, spec_bandwidth, spec_rolloff, spec_flatness, zcr]:
        feats += [float(np.mean(feat)), float(np.std(feat))]

    mel    = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=128, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    feats += [float(np.mean(mel_db)), float(np.std(mel_db)),
              float(skew(mel_db.ravel())), float(kurtosis(mel_db.ravel()))]

    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)
    feats += [float(np.mean(rms)), float(np.std(rms))]

    try:
        f0     = librosa.yin(y, fmin=50, fmax=500, sr=SR)
        voiced = f0[f0 > 0]
        feats += [float(np.mean(voiced)) if len(voiced) else 0.0,
                  float(np.std(voiced))  if len(voiced) else 0.0,
                  float(len(voiced) / len(f0))]
    except Exception:
        feats += [0.0, 0.0, 0.0]

    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=SR)
        feats.append(float(tempo))
    except Exception:
        feats.append(0.0)

    frame_energy  = np.sum(librosa.util.frame(y, frame_length=512, hop_length=256) ** 2, axis=0)
    frame_energy  = frame_energy / (frame_energy.sum() + 1e-12)
    entropy       = -np.sum(frame_energy * np.log(frame_energy + 1e-12))
    silence_ratio = np.mean(np.abs(y) < 0.01)
    feats += [float(entropy), float(silence_ratio)]

    chroma = librosa.feature.chroma_stft(y=y, sr=SR, n_fft=N_FFT)
    feats += [float(np.mean(chroma)), float(np.std(chroma)),
              float(np.max(chroma)),  float(np.min(chroma)),
              float(np.median(chroma))]

    try:
        tonal = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=SR)
        feats += [float(np.mean(tonal)), float(np.std(tonal))]
    except Exception:
        feats += [0.0, 0.0]

    return np.array(feats, dtype=np.float32)


# ─── Prediction ───────────────────────────────────────────────────────────────
LABEL_MAP = {0: "Deepfake (AI-Generated)", 1: "Genuine (Human)"}
CONFIDENCE_THRESHOLD = 0.50  # P(real) > 0.5 → Genuine


def predict_single(path: str, model) -> dict:
    """
    Predict a single audio file.
    Returns:
        {
          "file"       : path,
          "prediction" : "Genuine (Human)" | "Deepfake (AI-Generated)",
          "confidence" : 0.92,   # confidence in the prediction
          "p_real"     : 0.92,   # raw P(Genuine)
          "p_fake"     : 0.08,
          "latency_ms" : 45,
        }
    """
    t0 = time.time()
    audio = load_audio(path)
    feats = extract_features(audio).reshape(1, -1)

    probs      = model.predict_proba(feats)[0]
    p_fake     = float(probs[0])
    p_real     = float(probs[1])
    pred_label = 1 if p_real >= CONFIDENCE_THRESHOLD else 0

    latency = int((time.time() - t0) * 1000)

    return {
        "file"        : path,
        "prediction"  : LABEL_MAP[pred_label],
        "confidence"  : round(max(p_real, p_fake) * 100, 2),
        "p_real"      : round(p_real * 100, 2),
        "p_fake"      : round(p_fake * 100, 2),
        "latency_ms"  : latency,
    }


def predict_folder(folder: str, model) -> list:
    """Run inference on all audio files in a folder."""
    AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg"}
    paths = [str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in AUDIO_EXT]
    if not paths:
        print(f"[WARN] No audio files found in {folder}")
        return []

    print(f"[Predict] Running inference on {len(paths)} files…")
    results = []
    for i, p in enumerate(paths, 1):
        try:
            r = predict_single(p, model)
            results.append(r)
            print(f"  [{i:4d}/{len(paths)}]  {os.path.basename(p):<40s}  "
                  f"{r['prediction']}  ({r['confidence']:.1f}%)")
        except Exception as e:
            print(f"  [Skip] {p}: {e}")

    return results


def print_result(r: dict):
    label_color = "\033[92m" if "Genuine" in r["prediction"] else "\033[91m"
    reset = "\033[0m"
    print("\n" + "─" * 55)
    print(f"  File       : {os.path.basename(r['file'])}")
    print(f"  Prediction : {label_color}{r['prediction']}{reset}")
    print(f"  Confidence : {r['confidence']:.1f}%")
    print(f"    P(Genuine) = {r['p_real']:.1f}%")
    print(f"    P(Deepfake)= {r['p_fake']:.1f}%")
    print(f"  Latency    : {r['latency_ms']} ms")
    print("─" * 55 + "\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Deepfake Audio Detector — Mars Open Project 2026"
    )
    parser.add_argument("--audio",  type=str, help="Path to a single audio file")
    parser.add_argument("--folder", type=str, help="Path to folder of audio files")
    parser.add_argument("--model",  type=str, default="models/deepfake_detector.pkl",
                        help="Path to trained model pkl")
    parser.add_argument("--output", type=str, default=None,
                        help="Save folder-mode results to a CSV file")
    args = parser.parse_args()

    if not args.audio and not args.folder:
        parser.print_help()
        sys.exit(1)

    # Load model
    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        print("  Train the model first:  python train.py")
        sys.exit(1)

    print(f"[Load] Model ← {args.model}")
    with open(args.model, "rb") as f:
        model = pickle.load(f)

    # Single file mode
    if args.audio:
        if not os.path.exists(args.audio):
            print(f"[ERROR] Audio file not found: {args.audio}")
            sys.exit(1)
        r = predict_single(args.audio, model)
        print_result(r)

    # Folder mode
    if args.folder:
        results = predict_folder(args.folder, model)
        if results and args.output:
            import csv
            with open(args.output, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            print(f"\n[Save] Results → {args.output}")

        # Summary
        if results:
            n_real = sum(1 for r in results if "Genuine" in r["prediction"])
            n_fake = len(results) - n_real
            avg_conf = np.mean([r["confidence"] for r in results])
            print(f"\n[Summary] {len(results)} files")
            print(f"  Genuine    : {n_real}")
            print(f"  Deepfake   : {n_fake}")
            print(f"  Avg Conf   : {avg_conf:.1f}%")


if __name__ == "__main__":
    main()
