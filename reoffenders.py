import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from src.data import load_data
from src.preprocessing import (
    clean_dataset,
    drop_duplicate_rows,
    split_features_target,
    build_preprocessor,
    split_dev_test,
)

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

df_raw = load_data(config["data"]["path"])
df_clean = clean_dataset(df_raw, config["diagnostics"])
df_clean = drop_duplicate_rows(df_clean, config["diagnostics"].get("id_column"))

mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
X, y, extras = split_features_target(df_clean, config["data"], mnar_sources)

X_dev, _, y_dev, _, _, _ = split_dev_test(
    X,
    y,
    extras,
    test_size=config["test_set"]["size"],
    random_state=config["test_set"]["random_state"],
)

prep = build_preprocessor(config["preprocessing"])
Z = prep.fit_transform(X_dev, y_dev)

y_arr = np.asarray(y_dev)

detectors = {
    "isolation_forest": -IsolationForest(random_state=42).fit(Z).score_samples(Z),
    "lof (k=20)": -LocalOutlierFactor(n_neighbors=20).fit(Z).negative_outlier_factor_,
}

for name, scores in detectors.items():
    cut = np.percentile(scores, 95)
    top5 = scores >= cut
    rest = ~top5

    print(f"\n--- {name} ---")
    print(f"Top 5% threshold : {cut:.4f} (n={top5.sum()} rows)")
    print(f"Reoffend top 5%  : {y_arr[top5].mean():.3f}")
    print(f"Reoffend rest 95%: {y_arr[rest].mean():.3f}")
    print(f"Overall mean     : {y_arr.mean():.3f}")

    print(f"Top 5% counts    : {int(y_arr[top5].sum())}/{top5.sum()} reoffenders")
    print(f"Rest 95% counts  : {int(y_arr[rest].sum())}/{rest.sum()} reoffenders") 