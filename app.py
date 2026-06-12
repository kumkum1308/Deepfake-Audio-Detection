"""
=============================================================================
DEEPFAKE AUDIO DETECTION — Streamlit Web App
=============================================================================
Run:
    streamlit run app.py

Provides:
  - Upload audio file (.wav / .flac / .mp3)
  - Displays prediction: Genuine (Human) or Deepfake (AI-Generated)
  - Shows confidence score and probability bars
  - Visualises the audio waveform and Mel spectrogram
  - Supports drag-and-drop or file browser upload
=============================================================================
"""

import os
import io
import pickle
import time
import tempfile
import warnings
import json

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import librosa
import librosa.display
from scipy.stats import skew, kurtosis

warnings.filterwarnings("ignore")

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Deepfake Audio Detector",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── CSS Theming ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { max-width: 780px; margin: auto; }
    .stApp { background-color: #f7f4ef; }

    .result-genuine {
        background: linear-gradient(135deg, #1e8449 0%, #27ae60 100%);
        color: white; padding: 24px 30px; border-radius: 14px;
        text-align: center; margin: 16px 0;
        box-shadow: 0 4px 15px rgba(39,174,96,0.4);
    }
    .result-fake {
        background: linear-gradient(135deg, #922b21 0%, #c0392b 100%);
        color: white; padding: 24px 30px; border-radius: 14px;
        text-align: center; margin: 16px 0;
        box-shadow: 0 4px 15px rgba(192,57,43,0.4);
    }
    .result-title { font-size: 1.8rem; font-weight: 700; margin-bottom: 6px; }
    .result-conf  { font-size: 1.1rem; opacity: 0.9; }
    .metric-card {
        background: white; border-radius: 10px; padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin: 6px 0;
    }
    h1 { color: #2c2c2c; }
    .stUploadedFile { border-radius: 8px; }
    .stButton > button {
        background-color: #8b1a1a; color: white;
        border-radius: 8px; border: none;
        padding: 10px 24px; font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ─── Feature extraction (same as train.py) ────────────────────────────────────
SR         = 16000
DURATION   = 4.0
N_MFCC     = 40
N_FFT      = 2048
HOP_LENGTH = 512


def load_audio_bytes(audio_bytes: bytes) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    y, _ = librosa.load(tmp_path, sr=SR, mono=True, duration=DURATION)
    os.unlink(tmp_path)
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
    for feat in [
        librosa.feature.spectral_centroid(y=y, sr=SR),
        librosa.feature.spectral_bandwidth(y=y, sr=SR),
        librosa.feature.spectral_rolloff(y=y, sr=SR, roll_percent=0.85),
        librosa.feature.spectral_flatness(y=y),
        librosa.feature.zero_crossing_rate(y),
    ]:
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
    fe    = np.sum(librosa.util.frame(y, frame_length=512, hop_length=256) ** 2, axis=0)
    fe    = fe / (fe.sum() + 1e-12)
    feats += [float(-np.sum(fe * np.log(fe + 1e-12))), float(np.mean(np.abs(y) < 0.01))]
    chroma = librosa.feature.chroma_stft(y=y, sr=SR, n_fft=N_FFT)
    feats += [float(np.mean(chroma)), float(np.std(chroma)),
              float(np.max(chroma)),  float(np.min(chroma)), float(np.median(chroma))]
    try:
        tonal = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=SR)
        feats += [float(np.mean(tonal)), float(np.std(tonal))]
    except Exception:
        feats += [0.0, 0.0]
    return np.array(feats, dtype=np.float32)


# ─── Model loading ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_path: str = "models/deepfake_detector.pkl"):
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)


# ─── Visualisations ───────────────────────────────────────────────────────────
def plot_waveform_and_spectrogram(y: np.ndarray) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(9, 5))
    fig.patch.set_facecolor("#f7f4ef")

    # Waveform
    t = np.linspace(0, DURATION, len(y))
    axes[0].fill_between(t, y, alpha=0.6, color="#2980b9")
    axes[0].plot(t, y, color="#1a5276", lw=0.6, alpha=0.8)
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Waveform", fontsize=11, fontweight="bold")
    axes[0].set_facecolor("#eaf2ff"); axes[0].grid(True, alpha=0.3)

    # Mel spectrogram
    mel    = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(mel_db, sr=SR, hop_length=HOP_LENGTH,
                                   x_axis="time", y_axis="mel", ax=axes[1],
                                   cmap="magma")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
    axes[1].set_title("Mel Spectrogram", fontsize=11, fontweight="bold")

    plt.tight_layout()
    return fig


def prob_bar(p_real: float, p_fake: float):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class='metric-card'>
          <b>🟢 Genuine (Human)</b><br>
          <span style='font-size:1.4rem;color:#27ae60;'><b>{p_real:.1f}%</b></span>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class='metric-card'>
          <b>🔴 Deepfake (AI)</b><br>
          <span style='font-size:1.4rem;color:#c0392b;'><b>{p_fake:.1f}%</b></span>
        </div>""", unsafe_allow_html=True)

    # Progress bar
    bar_html = f"""
    <div style='background:#eee;border-radius:8px;height:16px;overflow:hidden;margin:8px 0;'>
      <div style='background:#27ae60;height:100%;width:{p_real:.1f}%;
                  float:left;transition:width 0.5s;'></div>
      <div style='background:#c0392b;height:100%;width:{p_fake:.1f}%;
                  float:left;transition:width 0.5s;'></div>
    </div>"""
    st.markdown(bar_html, unsafe_allow_html=True)


# ─── Main App ─────────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("# 🎙️ Deepfake Audio Detector")
    st.markdown("*Upload a speech recording to detect whether it is **Genuine (Human)** "
                "or **Deepfake (AI-Generated)**.*")
    st.markdown("---")

    # Model status
    model = load_model()
    if model is None:
        st.warning("⚠️ **No trained model found.** Run `python train.py` first to train and save the model.")
        st.info("Expected path: `models/deepfake_detector.pkl`")
        with st.expander("📋 Quick Setup"):
            st.code("""
# 1. Download dataset from Kaggle
# 2. Set DATA_ROOT in train.py
# 3. Train the model
python train.py

# 4. Launch the web app
streamlit run app.py
            """, language="bash")
        return

    # File uploader
    uploaded = st.file_uploader(
        "Upload an audio file",
        type=["wav", "mp3", "flac", "ogg"],
        help="Supported formats: WAV, MP3, FLAC, OGG"
    )

    if uploaded is None:
        st.info("👆 Upload an audio file to get started.")
        st.markdown("---")
        st.markdown("### 🔍 How it works")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**1. Feature Extraction**\nMFCC, spectral, pitch & rhythm features are computed.")
        with c2:
            st.markdown("**2. Ensemble Model**\nGBDT + MLP + Random Forest soft-vote ensemble.")
        with c3:
            st.markdown("**3. Prediction**\nConfidence-calibrated probability for Genuine vs Deepfake.")
        return

    # Playback
    st.audio(uploaded)

    # Analyse button
    if st.button("🔎 Analyse Audio"):
        with st.spinner("Analysing audio… (this may take a few seconds)"):
            t0 = time.time()
            audio_bytes = uploaded.read()
            y = load_audio_bytes(audio_bytes)
            feats  = extract_features(y).reshape(1, -1)
            probs  = model.predict_proba(feats)[0]
            p_fake = float(probs[0]) * 100
            p_real = float(probs[1]) * 100
            latency = int((time.time() - t0) * 1000)

        pred_label = "Genuine (Human)" if p_real >= 50 else "Deepfake (AI-Generated)"
        confidence = max(p_real, p_fake)
        is_genuine = "Genuine" in pred_label

        # Result card
        css_class = "result-genuine" if is_genuine else "result-fake"
        emoji     = "✅" if is_genuine else "🚨"
        st.markdown(f"""
        <div class='{css_class}'>
            <div class='result-title'>{emoji} {pred_label}</div>
            <div class='result-conf'>Confidence: {confidence:.1f}% &nbsp;|&nbsp; Latency: {latency} ms</div>
        </div>
        """, unsafe_allow_html=True)

        # Probability bars
        st.markdown("#### Probability Breakdown")
        prob_bar(p_real, p_fake)

        # Audio visualisations
        st.markdown("#### Audio Analysis")
        fig = plot_waveform_and_spectrogram(y)
        st.pyplot(fig)

        # Extra stats
        with st.expander("🔬 Technical Details"):
            st.markdown(f"""
| Property | Value |
|---|---|
| Sample Rate | {SR} Hz |
| Duration used | {DURATION}s |
| Feature vector size | 193 dims |
| Model | Soft-voting ensemble (GBDT + MLP + RF) |
| P(Genuine) | {p_real:.2f}% |
| P(Deepfake) | {p_fake:.2f}% |
| Inference latency | {latency} ms |
            """)

    # Footer
    st.markdown("---")
    st.caption("Mars Open Project 2026 · Deepfake Audio Detection · Problem Statement 2")


if __name__ == "__main__":
    main()
