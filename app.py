import gradio as gr
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

df = pd.read_csv("mock_ppg_dataset.csv")

with open("ppg_xgb_model.pkl", "rb") as f:
    artifact = pickle.load(f)

model = artifact["model"]
scaler = artifact["scaler"]
feature_names = artifact["feature_names"]

def parse_signal(txt):
    return np.array([float(x) for x in txt.split()])


def bandpass_filter(sig, low=0.5, high=8, fs=100, order=4):
    nyq = fs / 2
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, sig)


def extract_features(signal):
    feats = {
        "mean": np.mean(signal),
        "std": np.std(signal),
        "ptp": np.ptp(signal),
        "energy": np.sum(signal ** 2),
    }

    peaks, _ = find_peaks(signal, distance=40)
    feats["heart_rate"] = len(peaks) * (60 / 8)

    return feats


def inspect_segment(seg_id, random_pick):
    if random_pick:
        row = df.sample(1).iloc[0]
        seg_id = row["id"]
    else:
        seg_id = f"seg_{int(seg_id):03d}"
        row = df[df["id"] == seg_id]
        if row.empty:
            return None, f"❌ Segment '{seg_id}' not found", "", ""
        row = row.iloc[0]

    raw = parse_signal(row["signal"])
    filtered = bandpass_filter(raw)

    fig = plt.figure(figsize=(10, 4))
    t = np.linspace(0, 8, len(raw))

    plt.plot(t, raw, alpha=0.4, label="Raw")
    plt.plot(t, filtered, linewidth=2, label="Filtered")

    plt.title(f"Segment {seg_id}")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.legend()

    feats = extract_features(filtered)
    X_df = pd.DataFrame([feats], columns=feature_names)
    X_scaled = scaler.transform(X_df)

    proba = model.predict_proba(X_scaled)[0]
    prob_noisy = float(proba[0])
    prob_clean = float(proba[1])

    pred = "✔ CLEAN" if prob_clean >= 0.5 else "❌ NOISY"

    prob_text = (
        f"### Prediction Probabilities\n"
        f"- **Clean:** {prob_clean:.3f}\n"
        f"- **Noisy:** {prob_noisy:.3f}"
    )

    return fig, pred, prob_text, f"Features: {feats}"


demo = gr.Interface(
    fn=inspect_segment,
    inputs=[
        gr.Number(label="Enter Segment ID (int)", value=1),
        gr.Checkbox(label="Pick Random ID Instead", value=False)
    ],
    outputs=[
        gr.Plot(label="Waveform"),
        gr.Textbox(label="Prediction"),
        gr.Markdown(label="Probabilities"),
        gr.Markdown(label="Feature Summary")
    ],
    title="PPG Clean/Noisy Classifier — Interactive Demo",
    description="Visualize raw + filtered PPG signals and classify signal quality."
)

demo.launch(share=True)
