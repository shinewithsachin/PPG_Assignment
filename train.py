import pandas as pd
import numpy as np
import logging
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier
import pickle

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ppg")

FS = 100             # sampling rate (Hz)
LOW = 0.5            # Hz
HIGH = 8.0           # Hz
WIN = 8              # dataset-dependent; unclear so leaving as given
PK_DIST = 20         # not ideal—depends on sampling rate, but keeping original behavior


def bandpass(x, fs=FS, low=LOW, high=HIGH):
    ny = fs / 2
    b, a = butter(3, [low / ny, high / ny], btype="band")
    try:
        return filtfilt(b, a, x)
    except Exception:
        return x


def extract_feats(s):
    out = {}
    out["mean"] = float(np.mean(s))
    out["std"] = float(np.std(s))
    out["rng"] = float(np.ptp(s))
    out["eng"] = float(np.sum(s * s))

    try:
        pks, _ = find_peaks(s, distance=PK_DIST)
        hr = len(pks) * (60.0 / WIN)
    except Exception:
        hr = 0.0

    out["hr"] = hr
    return out


df = pd.read_csv("mock_ppg_dataset.csv")

def parse_signal(x):
    try:
        return np.array([float(v) for v in x.split()])
    except:
        return np.array([])

df["arr"] = df["signal"].apply(parse_signal)

rows = []
for _, r in df.iterrows():
    arr = r["arr"]
    if len(arr) == 0:
        continue
    f = bandpass(arr)
    feats = extract_feats(f)
    feats["id"] = r["id"]
    feats["label"] = 1 if r["label"] == "clean" else 0
    rows.append(feats)

feat_df = pd.DataFrame(rows)

X = feat_df.drop(["id", "label"], axis=1)
y = feat_df["label"]

X_tr, X_va, y_tr, y_va = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipe = Pipeline([
    ("sc", StandardScaler()),
    ("clf", XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss"
    ))
])

pipe.fit(X_tr, y_tr)

pred = pipe.predict(X_va)
print("acc:", accuracy_score(y_va, pred))
print("f1:", f1_score(y_va, pred))
print(classification_report(y_va, pred))

art = {
    "model": pipe.named_steps["clf"],
    "scaler": pipe.named_steps["sc"],
    "features": list(X.columns)
}

with open("ppg_xgb_model.pkl", "wb") as f:
    pickle.dump(art, f)

print("saved ppg_xgb_model.pkl")
