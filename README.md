

# 🚀 PPG Signal Quality Classifier Training

This repository contains the training script for a machine learning model designed to classify the quality of **Photoplethysmography (PPG)** signals. The goal is to distinguish between **clean** and **noisy/artifact-filled** PPG recordings, which is crucial for reliable heart rate monitoring and physiological analysis.

The training pipeline includes signal processing for noise reduction, feature extraction, and training an **XGBoost Classifier** on the extracted features.

## 🔬 Signal Processing Basics

The PPG signal is a volume change in blood, and its characteristic waveform is often distorted by motion artifacts, poor sensor contact, or external noise. The signal processing steps aim to enhance the periodic component of the PPG.

### 1\. Bandpass Filtering

  * **Purpose:** To isolate the frequency range containing the pulsatile component of the PPG signal (i.e., the heart rate).
  * **Filter Type:** A 3rd-order **Butterworth Bandpass Filter** is used. \* **Parameters:**
      * **Sampling Rate ($FS$):** $100\ Hz$
      * **Low Cutoff ($LOW$):** $0.5\ Hz$ (corresponding to $\approx 30$ beats per minute)
      * **High Cutoff ($HIGH$):** $8.0\ Hz$ (corresponding to $\approx 480$ beats per minute—a generous upper limit)
  * **Function:** `bandpass(x, fs=FS, low=LOW, high=HIGH)` utilizes `scipy.signal.butter` and `scipy.signal.filtfilt` to apply the filter. `filtfilt` ensures **zero-phase distortion**, which is important to maintain the shape of the waveform peaks.

### 2\. Feature Extraction

Features are extracted from the **filtered** signal to capture characteristics related to signal quality and heart rate.

| Feature Name | Description | Sensibility |
| :--- | :--- | :--- |
| **`mean`** | Mean of the signal values. | Measures the DC offset/baseline of the filtered signal. |
| **`std`** | Standard deviation of the signal. | Measures the **variability** or AC component amplitude; clean signals should have consistent pulsation. |
| **`rng`** | Peak-to-peak range. | Measures the maximum amplitude swing. |
| **`eng`** | Signal energy ($\sum x^2$). | Measures the total power of the signal. |
| **`hr`** | Estimated Heart Rate (BPM). | Calculated from the number of peaks found over the $WIN$ second window. A **reasonable and consistent HR** is a strong indicator of a clean signal. |

  * **Peak Detection:** `scipy.signal.find_peaks` is used. A hardcoded `PK_DIST=20` is used, which is highly dependent on the $FS$ ($20$ samples at $100\ Hz$ is $0.2$ seconds). This distance is intended to prevent detecting multiple points on a single pulse wave.

-----

## 💻 ML Pipeline Quality

The process follows standard machine learning best practices to ensure a robust and evaluable model.

### 1\. Data Preparation and Splitting

  * **Input Data:** `mock_ppg_dataset.csv` (assumed to contain a `signal` column of space-separated float values and a `label` column of "clean" or "noisy").
  * **Label Encoding:** "clean" is mapped to $1$ and "noisy" to $0$.
  * **Train/Validation Split:** The dataset is split using `train_test_split` with a ratio of **$80\%$ training and $20\%$ validation** (`test_size=0.2`).
  * **Stratification:** `stratify=y` is used to ensure the **proportion of clean vs. noisy labels** is the same in both the training and validation sets, addressing potential **class imbalance**.
  * **Random State:** `random_state=42` is set for **reproducibility**.

### 2\. Model and Training

  * **Pipeline:** A `sklearn.pipeline.Pipeline` is used to sequence two critical steps:
    1.  **Scaling (`sc`):** `StandardScaler` is applied to normalize the features (mean of 0, standard deviation of 1). This is important for gradient-based models, though XGBoost is less sensitive than other methods.
    2.  **Classifier (`clf`):** **XGBoost Classifier (`XGBClassifier`)** is chosen as a high-performance, tree-based ensemble method.
  * **Hyperparameters:**
      * `n_estimators=300`, `learning_rate=0.05`, `max_depth=4`: These are reasonable, balanced settings chosen to mitigate **overfitting** while providing strong performance. The lower learning rate and moderate max depth are good strategies against overfitting deep decision trees.
      * `eval_metric="logloss"`: Appropriate metric for a binary classification problem.

### 3\. Evaluation and Artifact Saving

  * **Metrics:** The model is evaluated on the validation set using:
      * **Accuracy:** Overall correct predictions.
      * **F1-Score:** The harmonic mean of precision and recall, a robust metric for classification, especially in the presence of **class imbalance**.
      * **Classification Report:** Provides per-class precision, recall, and F1-score.
  * **Artifacts:** The trained `pipe` object is disassembled, and the trained `scaler` and `model` (along with the list of `features`) are saved to a pickle file (`ppg_xgb_model.pkl`) for later deployment.

-----

## 🛠️ Cloud & Tooling

To provide an end-to-end, runnable environment and a user-friendly interface:

  * **End-to-end Run:** The training script can be executed successfully in environments like **Google Colab** or a standalone **Jupyter Notebook** after uploading `train.py` and the mock dataset.
  * **Clean Repository:** All necessary files (`train.py`, `mock_ppg_dataset.csv`, `README.md`) should be organized in a Git repository for clarity and version control.
  * **Modern Tool Integration (Example):**
    A separate script, e.g., `app.py`, can utilize the saved `ppg_xgb_model.pkl` and integrate with a tool like **Gradio** to create a simple web interface. This interface would allow a user to:
    1.  Upload a raw PPG signal file.
    2.  View the filtered signal and extracted features.
    3.  Get the model's prediction on signal quality (Clean/Noisy).

-----

## 📝 Code Quality & Documentation

  * **Readability:** The code uses **meaningful variable names** (`bandpass`, `extract_feats`, `PK_DIST`) and follows standard Python conventions.
  * **Structure:** The logic is broken down into modular functions (`bandpass`, `extract_feats`, `parse_signal`), improving testability and clarity.
  * **Logging:** Basic logging (`logging.basicConfig`) is included, though currently only used for initialization, it sets the stage for more detailed run logs.
  * **Constants:** Key parameters ($FS, LOW, HIGH$, etc.) are defined as **global constants** at the top for easy configuration.
  * **Documentation:** Clear comments explain the purpose of complex steps (like the parameters of `bandpass`) and critical decisions (like using `stratify`).

**Example of Docstring/Comment Clarity:**

```python
def bandpass(x, fs=FS, low=LOW, high=HIGH):
    ny = fs / 2
    b, a = butter(3, [low / ny, high / ny], btype="band")
    try:
        # filtfilt applies the filter forward and backward for zero-phase distortion
        return filtfilt(b, a, x)
    except Exception:
        return x
```
