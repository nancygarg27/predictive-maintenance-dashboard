# Predictive Maintenance Dashboard

An end-to-end machine learning system that predicts machine failure from real-time telemetry data, built on the **AI4I 2020 Predictive Maintenance Dataset**. The project covers the full ML lifecycle — data cleaning, class imbalance handling, model training, a REST API, and an interactive dashboard.

## Problem

Industrial equipment failure is rare but costly. In this dataset, only **339 out of 10,000** machine readings (3.4%) resulted in failure — a highly imbalanced classification problem. The goal is to catch as many real failures as possible (high recall) without drowning operators in false alarms.

## Approach

- **Data cleaning:** Dropped identifier columns (`UDI`, `Product ID`) that don't generalize, and encoded the categorical `Type` feature (Low/Medium/High product variant).
- **Class imbalance:** Applied **SMOTE** (Synthetic Minority Over-sampling) on the training set only, to avoid leaking synthetic samples into the test set.
- **Model:** `RandomForestClassifier` (scikit-learn), trained on telemetry features — air/process temperature, rotational speed, torque, and tool wear.
- **Leakage prevention:** Excluded failure-mode indicator columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from the feature set, since these describe *how* a failure happened and would leak the target.

## Results

| Metric | Score |
|---|---|
| Accuracy | 96.5% |
| Precision (failure class) | 0.45 |
| **Recall (failure class)** | **0.69** |
| F1-score (failure class) | 0.54 |

**Confusion Matrix (test set, 2000 samples):**

|  | Predicted: No Failure | Predicted: Failure |
|---|---|---|
| **Actual: No Failure** | 1887 | 52 |
| **Actual: Failure** | 19 | 42 |

> Accuracy alone is misleading on imbalanced data — a model that always predicts "no failure" would score ~96.6% while catching zero real failures. The metric that matters here is **recall on the failure class**: this model correctly identifies **42 of 61** real failures in the test set.

**Top predictive features:**
1. Rotational speed (rpm)
2. Torque (Nm)
3. Tool wear (min)
4. Product quality type
5. Air / process temperature

## Architecture

```
ai4i2020.csv → eda.py (train + save model) → machine.pkl, label_encoder.pkl
                                                        ↓
                                              api.py (FastAPI backend)
                                                        ↓
                                          frontend.py (Streamlit dashboard)
```

## Getting Started

### 1. Clone and install dependencies
```bash
git clone <your-repo-url>
cd <repo-name>
pip install -r requirements.txt
```

### 2. Train the model (optional — pretrained `.pkl` files are included)
```bash
python eda.py
```

### 3. Start the API
```bash
uvicorn api:app --reload
```
API docs available at `http://127.0.0.1:8000/docs`

### 4. Launch the dashboard
```bash
streamlit run frontend.py
```

## 🖥️ Dashboard Preview

**Telemetry input form:**

![Dashboard input form](screenshots/dashboard-input.png)

**Prediction output:**

![Dashboard prediction result](screenshots/dashboard-result.png)

## Project Structure

```
├── ai4i2020.csv          # Source dataset
├── eda.py                # Data cleaning + model training
├── api.py                # FastAPI backend
├── frontend.py            # Streamlit dashboard
├── machine.pkl            # Trained RandomForest model
├── label_encoder.pkl      # Fitted LabelEncoder for Type
├── requirements.txt
└── README.md
```

## Tech Stack

- **ML:** scikit-learn, imbalanced-learn (SMOTE), pandas
- **Backend:** FastAPI, Pydantic
- **Frontend:** Streamlit
- **Model persistence:** pickle

## Notes

- The dataset is publicly available on [Kaggle / UCI ML Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).
- This project is for educational/demonstration purposes and is not intended for deployment in a real industrial setting without further validation.

## License

MIT