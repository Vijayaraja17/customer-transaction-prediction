"""Portable inference from the fitted Gaussian Naive Bayes model parameters."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "model.json"
def load_model(path=MODEL_PATH):
    return json.loads(Path(path).read_text())

def predict_scores(values, model):
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 200 or not np.isfinite(x).all():
        raise ValueError("Each customer must have exactly 200 finite numeric features.")
    means = np.asarray(model["mean"], dtype=np.float64)
    var = np.asarray(model["variance"], dtype=np.float64)
    priors = np.asarray(model["prior"], dtype=np.float64)
    logp = np.column_stack([
        np.log(priors[k]) - 0.5 * (np.log(2*np.pi*var[k]) + (x-means[k])**2/var[k]).sum(axis=1)
        for k in (0,1)
    ])
    delta = np.clip(logp[:,0] - logp[:,1], -709, 709)
    return 1/(1+np.exp(delta))

def score_frame(df, model):
    missing = [f for f in model['features'] if f not in df.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} features: {', '.join(missing[:10])}")
    if not 1 <= len(df) <= 50000:
        raise ValueError("Provide between 1 and 50,000 customers.")
    values = df[model["features"]].apply(pd.to_numeric, errors="coerce").to_numpy()
    result = pd.DataFrame({"ID_code":df["ID_code"].astype(str).to_numpy() if "ID_code" in df else [f"customer_{i+1}" for i in range(len(df))],
                           "transaction_score":predict_scores(values,model)})
    result["predicted_target"]=(result.transaction_score>=model["threshold"]).astype(int)
    return result.sort_values("transaction_score",ascending=False).reset_index(drop=True)
