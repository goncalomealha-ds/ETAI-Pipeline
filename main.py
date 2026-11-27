"""
Entry point for the baseline predictive pipeline.

Run with:
    python main.py [config_file.yaml]

This orchestrates the full pipeline:
    load config -> load data -> diagnose/clean (week 3) -> split features/target
    -> leak-safe train/test split -> preprocess + train (week 3's encoder/scaler pair)
    -> evaluate (accuracy, fairness) -> save results -> predict new data (Option A)
"""
import yaml
import sys
import optuna
import os
import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from datetime import datetime

from src.data import load_data
from src.preprocessing import (
    clean_dataset, drop_duplicate_rows, split_features_target, build_preprocessor, split_dev_test,
)
from src.model import build_model, build_pipeline
from src.evaluate import (
    cross_validate_pipeline, cv_report, oof_classification_report, fairness_report, build_scorers,
)
from src.results import save_run, save_scores
from src.tuning import tune_pipeline, nested_cross_validate, tuning_report

import shutil
import tempfile


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    # Read the configuration file passed via argument or use the default one
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_file)

    print(f"Running pipeline with config: {config_file}")
    output_dir = config.get("output", {}).get("results_dir", "results")
    print(f"Output directory: {output_dir}")

    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]

    df_raw = load_data(config["data"]["path"])
    df_clean = clean_dataset(df_raw, config["diagnostics"])
    df_clean = drop_duplicate_rows(df_clean, config["diagnostics"].get("id_column"))

    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
    X, y, extras = split_features_target(df_clean, config["data"], mnar_sources)

    # From here on, every decision uses the development set only; the test set stays locked.
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = split_dev_test(
        X, y, extras,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"],
    )
    cv_config = config["cv"]
    shuffle = cv_config.get("shuffle", True)
    cv = StratifiedKFold(
        n_splits=cv_config["n_splits"],
        shuffle=shuffle,
        random_state=cv_config.get("random_state") if shuffle else None,
    )
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    print(
        f"Model: {model_type}   |   selection metric: {selection_metric}   |   "
        f"{cv_config['n_splits']}-fold CV"
    )
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_test)} test rows locked away (not used)")

    # 1. Feature selection, anomaly configuration, and cache directory creation
    selection_config = config.get("feature_selection", {})
    anomaly_config = config.get("anomaly", {})
    anomaly_method = anomaly_config.get("method", "none")
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")

    try:
        # 2. Pass selection_config, anomaly_config, and memory=cache_dir to the pipelines
        pipeline = build_pipeline(
            config["preprocessing"],
            config["model"],
            selection_config,
            memory=cache_dir,
            anomaly_config=anomaly_config,
        )
        floor_pipeline = build_pipeline(
            config["preprocessing"],
            {"type": "dummy"},
            selection_config,
            memory=cache_dir,
            anomaly_config=anomaly_config,
        )

        floor_scores, _ = cross_validate_pipeline(
            floor_pipeline, X_dev, y_dev, cv,
            {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs,
        )
        fold_scores, oof_proba = cross_validate_pipeline(
            pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs,
        )
        floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

        print(f"\nDefault hyperparameters ({config_file})")
        print(
            f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
            f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}"
        )
        report = (
            f"Hyperparameters from {config_file}: {config['model'].get('params')}\n\n"
            + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
            + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}"
        )
        final_scores = fold_scores

        tuning_config = config.get("tuning", {})
        tuning_enabled = tuning_config.get("enabled", False)
        study = None
        if tuning_enabled:
            search_spaces = tuning_config.get("search_spaces") or {}
            if model_type not in search_spaces:
                raise ValueError(
                    f"tuning is enabled but {config_file} has no tuning.search_spaces for "
                    f"'{model_type}'. Add one, or set tuning.enabled: false."
                )
            search_space = search_spaces[model_type].copy()

            # 3. If feature selection is active, combine selector parameters into the joint tuning space
            if selection_config.get("enabled", False):
                search_space.update(selection_config.get("search_space", {}))

            n_trials = tuning_config["n_trials"]
            tuning_seed = tuning_config["random_state"]
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            inner_cv = StratifiedKFold(
                n_splits=tuning_config["n_splits"],
                shuffle=True,
                random_state=tuning_seed,
            )

            # Honest estimate on the same outer folds; its out-of-fold probabilities feed the reports.
            print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
            final_scores, oof_proba = nested_cross_validate(
                pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric,
                search_space, n_trials, tuning_seed, n_jobs=n_jobs,
            )
            print(
                f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
                f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)"
            )
            report += "\n\n" + cv_report(
                final_scores, metrics, selection_metric,
                "Nested cross-validation (the tuning procedure, estimated honestly)",
            )

            # The hyperparameters that are kept: the same procedure, once, on all development rows.
            pipeline, study = tune_pipeline(
                pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                search_space, n_trials, tuning_seed, n_jobs=n_jobs,
            )
            print("  Chosen hyperparameters:")
            for name, value in study.best_params.items():
                clean_name = name.replace("model__", "").replace("select__", "select: ").replace("anomaly__", "anomaly: ")
                print(
                    f"    {clean_name:<20s} {value:.4g}"
                    if isinstance(value, float)
                    else f"    {clean_name:<20s} {value}"
                )
            report += "\n\n" + tuning_report(study, final_scores, selection_metric)

        print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
        for name in metrics:
            print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
        report += "\n\n" + oof_classification_report(y_dev, oof_proba)
        report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"])

        # Train the final model on all development data rows
        pipeline.fit(X_dev, y_dev)
        refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."
        report += "\n" + refit + "\n"

        # 4. Inspect and present the features kept by the selector (passing through anomaly if present)
        if "select" in pipeline.named_steps:
            feature_names = pipeline.named_steps["prep"].get_feature_names_out()
            if "anomaly" in pipeline.named_steps:
                feature_names = pipeline.named_steps["anomaly"].get_feature_names_out(feature_names)
            kept_mask = pipeline.named_steps["select"].get_support()
            kept_features = list(feature_names[kept_mask])
            print(f"\nFeatures kept ({len(kept_features)} of {len(feature_names)}): {kept_features}")
            report += f"\nFeatures kept ({len(kept_features)} of {len(feature_names)}):\n{kept_features}\n"

        # 5. Record anomaly method and feature_selection details in the run record and scoreboard
        row = {
            "run": run,
            "data": config["data"]["path"],
            "model": model_type,
            "tuned": tuning_enabled,
            "anomaly": anomaly_method,
            "feature_selection": selection_config.get("enabled", False),
            "encoder": config["preprocessing"]["encoder"],
            "scaler": config["preprocessing"]["scaler"],
            "params": str(config["model"].get("params")),
            "tuned_params": str(study.best_params) if tuning_enabled else "",
            "metric": selection_metric,
            "mean": final_scores["validation"].mean(),
            "std": final_scores["validation"].std(ddof=1),
            "untuned": untuned,
            "floor": floor,
            **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)},
        }
        runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
        same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
        board_cols = [
            "run", "model", "tuned", "anomaly", "feature_selection",
            "encoder", "scaler", "mean", "std", "untuned", "floor",
        ]
        board = (
            same.sort_values("mean", ascending=False)[board_cols]
            .rename(columns={"mean": selection_metric})
            .to_string(index=False, float_format=lambda v: f"{v:.3f}")
        )
        print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
        report += f"\nScoreboard:\n{board}\n"

        path = save_run(output_dir, config, report)
        print(f"\n{refit}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}")

        # --- NEW: Prediction on new inference data if specified in config ---
        new_path = config["data"].get("new_path")
        if new_path and os.path.exists(new_path):
            print(f"\nProcessing new inference data from: {new_path}")
            df_new_raw = load_data(new_path)
            # IMPORTANT: Never call functions that drop rows (like drop_duplicate_rows) on the new dataset
            df_new_clean = clean_dataset(df_new_raw, config["diagnostics"])

            id_col = config["diagnostics"].get("id_column", "id")
            ids = df_new_clean[id_col] if id_col in df_new_clean.columns else pd.Series(range(len(df_new_clean)))

            # Extract features for inference (always target-agnostic)
            X_new, _, _ = split_features_target(df_new_clean, config["data"], mnar_sources)

            # Generate probabilities and binary predictions (threshold = 0.5)
            probabilities = pipeline.predict_proba(X_new)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)

            output_df = pd.DataFrame({
                id_col: ids,
                "probability": probabilities,
                "prediction": predictions,
            })

            os.makedirs(output_dir, exist_ok=True)
            pred_output_path = os.path.join(output_dir, "predictions_new.csv")
            output_df.to_csv(pred_output_path, index=False)
            print(f"Saved {len(output_df)} predictions to {pred_output_path}")

    finally:
        # Ensure temporary cache directory cleanup, even if an error occurs
        shutil.rmtree(cache_dir, ignore_errors=True)

    model_path = config.get("output", {}).get("model_path", "models/model.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)  # the cache folder was deleted; the saved model doesn't need it
    joblib.dump(pipeline, model_path)


if __name__ == "__main__":
    main()