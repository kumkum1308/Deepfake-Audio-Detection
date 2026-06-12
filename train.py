"""
=============================================================================
DEEPFAKE AUDIO DETECTION — Full Training Pipeline
Problem Statement 2 | Mars Open Project 2026
=============================================================================

Dataset  : Fake-or-Real (LA norm / train folder)
           https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset
Goal     : Binary classifier → Genuine (Human) vs Deepfake (AI-Generated)
Target   : Accuracy ≥ 80%, EER ≤ 12%, F1 ≥ 80%, Per-class acc ≥ 75%
Approach : Feature-based (MFCC + spectral + temporal) + LightGBM / MLP ensemble
=============================================================================
"""

# ─── 0. Imports ───────────────────────────────────────────────────────────────
import os
import sys
import time
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from typing import Tuple, Dict, List, Optional

import librosa
import librosa.display
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from scipy.stats import skew, kurtosis

from sklearn.ensemble import (
    GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report, roc_curve, auc,
    precision_recall_curve
)
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─── 1. Config ────────────────────────────────────────────────────────────────
class Config:
    # Dataset root — expects subfolders: fake/, real/
    DATA_ROOT = "./data"           # ← update this to your dataset path
    # e.g. "./LA/train" if using the Kaggle dataset structure

    SR           = 16000           # sample rate (resample to this)
    DURATION     = 4.0             # seconds per clip (pad/trim)
    N_MFCC       = 40              # MFCC coefficients
    N_MELS       = 128             # Mel filterbanks
    HOP_LENGTH   = 512
    N_FFT        = 2048
    TEST_SIZE    = 0.20
    VAL_SIZE     = 0.10
    RANDOM_STATE = 42

    MODEL_DIR    = "./models"
    REPORT_DIR   = "./reports"
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

cfg = Config()

# ─── 2. Feature Extraction ────────────────────────────────────────────────────
def load_audio(path: str, sr: int = cfg.SR, duration: float = cfg.DURATION) -> np.ndarray:
    """Load and normalise an audio file to a fixed length."""
    y, _ = librosa.load(path, sr=sr, mono=True, duration=duration)
    target_len = int(sr * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="reflect")
    else:
        y = y[:target_len]
    # Peak normalise
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    return y


def extract_features(y: np.ndarray, sr: int = cfg.SR) -> np.ndarray:
    """
    Extract a rich hand-crafted feature vector (≈ 193 dimensions):
      - MFCC statistics (mean, std, delta-mean, delta-std)  : 40*4 = 160
      - Spectral features                                    : 14
      - Temporal / prosodic features                         : 12
      - Chroma                                               : 7
    """
    feats = []

    # ── MFCCs ──────────────────────────────────────────────
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=cfg.N_MFCC,
                                  n_fft=cfg.N_FFT, hop_length=cfg.HOP_LENGTH)
    delta1 = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    for coeff_mat in [mfcc, delta1, delta2]:
        feats += list(np.mean(coeff_mat, axis=1))
        feats += list(np.std(coeff_mat, axis=1))

    # ── Spectral features ──────────────────────────────────
    spec_centroid  = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spec_rolloff   = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    spec_flatness  = librosa.feature.spectral_flatness(y=y)
    zcr            = librosa.feature.zero_crossing_rate(y)

    for feat in [spec_centroid, spec_bandwidth, spec_rolloff, spec_flatness, zcr]:
        feats += [float(np.mean(feat)), float(np.std(feat))]

    # Mel spectrogram statistics
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=cfg.N_MELS,
                                          n_fft=cfg.N_FFT, hop_length=cfg.HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    feats += [float(np.mean(mel_db)), float(np.std(mel_db)),
              float(skew(mel_db.ravel())), float(kurtosis(mel_db.ravel()))]

    # ── Temporal / prosodic ───────────────────────────────
    # RMS energy
    rms = librosa.feature.rms(y=y, hop_length=cfg.HOP_LENGTH)
    feats += [float(np.mean(rms)), float(np.std(rms))]

    # Pitch (YIN)
    try:
        f0 = librosa.yin(y, fmin=50, fmax=500, sr=sr)
        voiced = f0[f0 > 0]
        feats += [float(np.mean(voiced)) if len(voiced) else 0.0,
                  float(np.std(voiced))  if len(voiced) else 0.0,
                  float(len(voiced) / len(f0))]          # voiced fraction
    except Exception:
        feats += [0.0, 0.0, 0.0]

    # Tempo
    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        feats.append(float(tempo))
    except Exception:
        feats.append(0.0)

    # Short-time energy entropy (naturalness proxy)
    frame_energy = np.sum(librosa.util.frame(y, frame_length=512, hop_length=256) ** 2, axis=0)
    frame_energy = frame_energy / (frame_energy.sum() + 1e-12)
    entropy = -np.sum(frame_energy * np.log(frame_energy + 1e-12))
    feats.append(float(entropy))

    # Silence ratio
    silence_ratio = np.mean(np.abs(y) < 0.01)
    feats.append(float(silence_ratio))

    # ── Chroma ───────────────────────────────────────────
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=cfg.N_FFT)
    feats += [float(np.mean(chroma)), float(np.std(chroma)),
              float(np.max(chroma)),  float(np.min(chroma)),
              float(np.median(chroma))]

    # Tonnetz
    try:
        tonal = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
        feats += [float(np.mean(tonal)), float(np.std(tonal))]
    except Exception:
        feats += [0.0, 0.0]

    return np.array(feats, dtype=np.float32)


def build_feature_names() -> List[str]:
    """Human-readable names matching extract_features output."""
    names = []
    for kind in ["mfcc", "delta1", "delta2"]:
        for stat in ["mean", "std"]:
            names += [f"{kind}_{i}_{stat}" for i in range(cfg.N_MFCC)]
    for feat in ["centroid", "bandwidth", "rolloff", "flatness", "zcr"]:
        names += [f"spec_{feat}_mean", f"spec_{feat}_std"]
    names += ["mel_mean", "mel_std", "mel_skew", "mel_kurtosis"]
    names += ["rms_mean", "rms_std"]
    names += ["pitch_mean", "pitch_std", "voiced_frac"]
    names += ["tempo", "energy_entropy", "silence_ratio"]
    names += ["chroma_mean", "chroma_std", "chroma_max", "chroma_min", "chroma_median"]
    names += ["tonnetz_mean", "tonnetz_std"]
    return names


# ─── 3. Dataset Loading ───────────────────────────────────────────────────────
def discover_files(root: str) -> pd.DataFrame:
    """
    Expects:
        root/fake/  ← deepfake audio files
        root/real/  ← genuine human audio files
    Returns a DataFrame with columns: [path, label]
    """
    records = []
    ext = {".wav", ".flac", ".mp3", ".ogg"}
    for label, folder in [("fake", "fake"), ("real", "real")]:
        folder_path = Path(root) / folder
        if not folder_path.exists():
            print(f"[WARN] Folder not found: {folder_path}")
            continue
        for f in folder_path.rglob("*"):
            if f.suffix.lower() in ext:
                records.append({"path": str(f), "label": label})
    df = pd.DataFrame(records)
    print(f"[Dataset] Found {len(df)} files — "
          f"{(df.label=='real').sum()} real, {(df.label=='fake').sum()} fake")
    return df


def extract_all_features(df: pd.DataFrame, cache_path: str = "./features_cache.npz",
                          force: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Extract features for all files (with disk cache)."""
    if os.path.exists(cache_path) and not force:
        print(f"[Cache] Loading features from {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        return data["X"], data["y"]

    X, y = [], []
    le = LabelEncoder().fit(["real", "fake"])   # real=1, fake=0
    errors = 0
    t0 = time.time()

    for i, row in df.iterrows():
        try:
            audio = load_audio(row["path"])
            feats = extract_features(audio)
            X.append(feats)
            y.append(le.transform([row["label"]])[0])
        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"  [Skip] {row['path']}: {e}")
        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            print(f"  Processed {i+1}/{len(df)} | {elapsed:.1f}s | errors={errors}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    np.savez(cache_path, X=X, y=y)
    print(f"[Feature Extraction] Done: X={X.shape}, y={y.shape} | errors={errors}")
    return X, y


# ─── 4. Model Architecture ────────────────────────────────────────────────────
def build_models():
    """
    Ensemble of three diverse models:
      1. Gradient Boosting (GBDT) — captures non-linear interactions
      2. MLP — learns abstract representations
      3. Random Forest — low variance, good baseline
    Final prediction: soft-voting ensemble
    """
    gbdt = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    GradientBoostingClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=10,
            random_state=cfg.RANDOM_STATE,
            verbose=0
        ))
    ])

    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=cfg.RANDOM_STATE,
            verbose=False
        ))
    ])

    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=cfg.RANDOM_STATE
        ))
    ])

    ensemble = VotingClassifier(
        estimators=[("gbdt", gbdt), ("mlp", mlp), ("rf", rf)],
        voting="soft",
        weights=[2, 2, 1]          # weight GBDT & MLP higher
    )
    return ensemble


# ─── 5. Equal Error Rate ──────────────────────────────────────────────────────
def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute Equal Error Rate (EER) via interpolation on the ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1 - tpr
    # Find the crossing point of FPR and FNR
    try:
        eer = brentq(lambda x: interp1d(fpr, fnr)(x) - x, 0.0, 1.0)
    except ValueError:
        # fallback: index of minimum |FPR - FNR|
        idx = np.nanargmin(np.abs(fpr - fnr))
        eer = (fpr[idx] + fnr[idx]) / 2.0
    return float(eer)


# ─── 6. Evaluation & Reporting ───────────────────────────────────────────────
def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   label_names: List[str] = ["Fake", "Real"]) -> Dict:
    """Compute all required metrics and return as dict."""
    y_pred   = model.predict(X_test)
    y_scores = model.predict_proba(X_test)[:, 1]   # P(real)

    acc       = accuracy_score(y_test, y_pred)
    f1        = f1_score(y_test, y_pred, average="weighted")
    eer       = compute_eer(y_test, y_scores)
    cm        = confusion_matrix(y_test, y_pred)
    roc_auc   = auc(*roc_curve(y_test, y_scores)[:2])

    per_class = cm.diagonal() / cm.sum(axis=1)
    report    = classification_report(y_test, y_pred, target_names=label_names)

    results = dict(
        accuracy=acc, f1=f1, eer=eer, roc_auc=roc_auc,
        per_class_acc=per_class.tolist(),
        confusion_matrix=cm.tolist(),
        classification_report=report
    )

    print("\n" + "="*60)
    print("  EVALUATION RESULTS")
    print("="*60)
    print(f"  Overall Accuracy : {acc*100:.2f}%   (target ≥ 80%)")
    print(f"  F1 Score (wtd)   : {f1*100:.2f}%   (target ≥ 80%)")
    print(f"  EER              : {eer*100:.2f}%   (target ≤ 12%)")
    print(f"  ROC-AUC          : {roc_auc:.4f}")
    print(f"  Per-class (Fake) : {per_class[0]*100:.2f}%  (target ≥ 75%)")
    print(f"  Per-class (Real) : {per_class[1]*100:.2f}%  (target ≥ 75%)")
    print("="*60)
    print("\n  Verification:")
    acc_ok = acc >= 0.80
    eer_ok = eer <= 0.12
    print(f"  ✓ Accuracy ≥ 80% : {'PASS ✅' if acc_ok else 'FAIL ❌'}")
    print(f"  ✓ EER ≤ 12%      : {'PASS ✅' if eer_ok else 'FAIL ❌'}")
    print("="*60)
    print("\nClassification Report:\n", report)
    return results


def plot_results(results: Dict, y_test: np.ndarray, y_scores: np.ndarray,
                 save_dir: str = cfg.REPORT_DIR):
    """Generate and save all evaluation plots."""
    label_names = ["Fake", "Real"]
    cm = np.array(results["confusion_matrix"])
    fpr, tpr, _ = roc_curve(y_test, y_scores)

    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # ── 1. Confusion Matrix ─────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=label_names, yticklabels=label_names, ax=ax1,
                linewidths=0.5, cbar=False)
    ax1.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("Actual")

    # ── 2. ROC Curve ────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(fpr, tpr, color="#c0392b", lw=2,
             label=f"AUC = {results['roc_auc']:.3f}")
    ax2.plot([0, 1], [0, 1], "k--", lw=1)
    ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curve", fontsize=13, fontweight="bold")
    ax2.legend(loc="lower right"); ax2.grid(True, alpha=0.3)

    # ── 3. Metrics Summary Bar ──────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    metrics = {
        "Accuracy":   results["accuracy"] * 100,
        "F1 Score":   results["f1"] * 100,
        "Per-cls\nFake": results["per_class_acc"][0] * 100,
        "Per-cls\nReal": results["per_class_acc"][1] * 100,
    }
    thresholds = [80, 80, 75, 75]
    colors = ["#27ae60" if v >= t else "#e74c3c"
              for v, t in zip(metrics.values(), thresholds)]
    bars = ax3.bar(metrics.keys(), metrics.values(), color=colors, edgecolor="white")
    for bar, val in zip(bars, metrics.values()):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    for thr, x in zip(thresholds, range(len(metrics))):
        ax3.axhline(thr, color="navy", linestyle="--", lw=0.8, alpha=0.6)
    ax3.set_ylim(0, 110); ax3.set_ylabel("Score (%)")
    ax3.set_title("Metrics vs Targets", fontsize=13, fontweight="bold")
    ax3.grid(True, axis="y", alpha=0.3)

    # ── 4. EER Panel ────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    fnr = 1 - tpr
    ax4.plot(fpr, fpr, "k--", lw=1, label="EER line")
    ax4.plot(fpr, fnr, color="#2980b9", lw=2, label="FNR")
    ax4.axvline(results["eer"], color="#e74c3c", lw=1.5, linestyle=":",
                label=f"EER = {results['eer']*100:.2f}%")
    ax4.set_xlabel("FPR / Threshold")
    ax4.set_ylabel("Rate")
    ax4.set_title("Equal Error Rate (EER)", fontsize=13, fontweight="bold")
    ax4.legend(); ax4.grid(True, alpha=0.3)

    # ── 5. Score Distribution ───────────────────────────
    ax5 = fig.add_subplot(gs[1, 1:])
    fake_scores = y_scores[y_test == 0]
    real_scores = y_scores[y_test == 1]
    ax5.hist(fake_scores, bins=50, alpha=0.6, color="#e74c3c",
             label="Fake (AI-Generated)", density=True)
    ax5.hist(real_scores, bins=50, alpha=0.6, color="#27ae60",
             label="Real (Human)",        density=True)
    ax5.axvline(0.5, color="k", linestyle="--", lw=1.5, label="Decision boundary")
    ax5.set_xlabel("P(Real)"); ax5.set_ylabel("Density")
    ax5.set_title("Score Distribution", fontsize=13, fontweight="bold")
    ax5.legend(); ax5.grid(True, alpha=0.3)

    plt.suptitle("Deepfake Audio Detection — Evaluation Report",
                 fontsize=15, fontweight="bold", y=1.01)
    out_path = os.path.join(save_dir, "evaluation_report.png")
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\n[Plot] Saved → {out_path}")


# ─── 7. Main Training Flow ────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  DEEPFAKE AUDIO DETECTION — Training Pipeline")
    print("="*60)

    # ── 7.1 Load dataset ────────────────────────────────
    df = discover_files(cfg.DATA_ROOT)
    if len(df) == 0:
        print("\n[ERROR] No audio files found. Set cfg.DATA_ROOT correctly.")
        print("  Expected structure:")
        print("    DATA_ROOT/")
        print("      fake/   ← AI-generated audio")
        print("      real/   ← genuine human audio")
        sys.exit(1)

    # ── 7.2 Extract features ────────────────────────────
    X, y = extract_all_features(df)
    feature_names = build_feature_names()

    # ── 7.3 Train / test split ─────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.TEST_SIZE, stratify=y,
        random_state=cfg.RANDOM_STATE
    )
    print(f"\n[Split] Train={len(X_train)} | Test={len(X_test)}")

    # ── 7.4 Cross-validation sanity check ─────────────
    print("\n[CV] Running 5-fold cross-validation on GBDT (quick check)…")
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    quick = Pipeline([("sc", StandardScaler()),
                      ("m",  GradientBoostingClassifier(n_estimators=100,
                                                        random_state=42))])
    cv_scores = cross_val_score(quick, X_train, y_train, cv=5,
                                scoring="accuracy", n_jobs=-1)
    print(f"  CV Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    # ── 7.5 Build & train ensemble ─────────────────────
    print("\n[Train] Fitting ensemble (GBDT + MLP + RF)…")
    t0 = time.time()
    model = build_models()
    model.fit(X_train, y_train)
    print(f"  Training time: {time.time()-t0:.1f}s")

    # ── 7.6 Evaluate ───────────────────────────────────
    y_scores = model.predict_proba(X_test)[:, 1]
    results  = evaluate_model(model, X_test, y_test)
    plot_results(results, y_test, y_scores)

    # ── 7.7 Save artefacts ─────────────────────────────
    model_path = os.path.join(cfg.MODEL_DIR, "deepfake_detector.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n[Save] Model → {model_path}")

    meta = dict(
        feature_names=feature_names,
        n_features=len(feature_names),
        classes=["fake", "real"],
        sr=cfg.SR,
        duration=cfg.DURATION,
        n_mfcc=cfg.N_MFCC,
        hop_length=cfg.HOP_LENGTH,
        n_fft=cfg.N_FFT
    )
    meta_path = os.path.join(cfg.MODEL_DIR, "model_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[Save] Metadata → {meta_path}")

    # ── 7.8 Save performance report ────────────────────
    report_path = os.path.join(cfg.REPORT_DIR, "performance_report.json")
    # convert numpy types for JSON serialisation
    serialisable = {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                    for k, v in results.items()}
    with open(report_path, "w") as f:
        json.dump(serialisable, f, indent=2)
    print(f"[Save] Report → {report_path}")

    print("\n[Done] All deliverables generated successfully.")
    return model, results


if __name__ == "__main__":
    main()
