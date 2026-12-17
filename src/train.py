"""
Training Pipeline for Space Weather Flare Forecasting Models.

Supports both:
  1. Chronological multi-partition protocol (Train: P1-P3, Val: P4, Test: P5)
     with zero temporal or imputation leakage.
  2. Single-file baseline training (--data <csv_path>).

Handles severe class imbalance via positive class weighting (scale_pos_weight /
class_weight='balanced'), optional probability calibration, and operational
decision threshold tuning maximizing True Skill Statistic (TSS) or HSS.
"""

import os
import sys
import json
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.metrics import evaluate_forecast, find_optimal_threshold

SUPPORTED_MODELS = ("logreg", "rf", "lightgbm", "xgboost")


def _load_raw_partition(data_path):
    """Loads a single processed CSV, replacing +/-inf with NaN without imputing."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Feature table not found at: {data_path}")

    df = pd.read_csv(data_path)
    if df.empty or "label" not in df.columns:
        raise ValueError(f"Invalid or empty feature table at: {data_path}")

    exclude_cols = {"file_id", "label"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).copy()
    y = df["label"].astype(int).values
    return X, y, feature_cols


def _compute_train_medians(X_train):
    """Computes column medians on training data, falling back to 0.0 for all-NaN columns."""
    medians = X_train.median()
    return medians.fillna(0.0)


def _print_split_summary(name, y):
    """Prints sample count and positive flare prevalence for a dataset split."""
    pos_count = int(np.sum(y == 1))
    neg_count = int(np.sum(y == 0))
    pos_rate = (pos_count / len(y)) * 100 if len(y) > 0 else 0.0
    print(f"  {name}: {len(y):,} samples | Positive (>= M-class): {pos_count:,} ({pos_rate:.2f}%) | Negative: {neg_count:,}")


def load_dataset(data_path, impute_medians=None):
    """
    Loads tabular feature dataset and extracts features X and binary labels y.

    Args:
        data_path: Path to processed CSV file.
        impute_medians: None to impute with column medians of this file, False to
            skip imputation, or a Series/dict of precomputed medians.
    """
    X, y, feature_cols = _load_raw_partition(data_path)
    print(f"Loaded dataset: {data_path} with shape ({len(X)}, {len(feature_cols) + 2})")

    if impute_medians is None:
        X = X.fillna(_compute_train_medians(X))
    elif impute_medians is not False:
        X = X.fillna(impute_medians)

    _print_split_summary("Total", y)
    return X, y, feature_cols


def load_multi_partition_splits(
    data_dir="data/processed",
    train_partitions=(1, 2, 3),
    val_partitions=(4,),
    test_partitions=(5,)
):
    """
    Loads chronological SWAN-SF partition tables with train-only median imputation.

    Returns:
        tuple: (X_train, y_train, X_val, y_val, X_test, y_test, feature_cols, train_medians)
    """
    def _concat_partitions(partitions):
        X_parts, y_parts = [], []
        expected_cols = None
        for p in partitions:
            path = os.path.join(data_dir, f"partition{p}_tabular.csv")
            X_p, y_p, cols = _load_raw_partition(path)
            if expected_cols is None:
                expected_cols = cols
            elif cols != expected_cols:
                raise ValueError(f"Feature schema mismatch in {path}")
            X_parts.append(X_p)
            y_parts.append(y_p)
        return pd.concat(X_parts, ignore_index=True), np.concatenate(y_parts), expected_cols

    X_train, y_train, train_cols = _concat_partitions(train_partitions)
    X_val, y_val, val_cols = _concat_partitions(val_partitions)
    X_test, y_test, test_cols = _concat_partitions(test_partitions)

    if not (train_cols == val_cols == test_cols):
        raise ValueError("Feature columns differ across train, validation, and test partitions.")

    # Fit imputation medians strictly on training partitions to avoid data leakage.
    train_medians = _compute_train_medians(X_train)
    X_train = X_train.fillna(train_medians)
    X_val = X_val.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    print("Loaded chronological SWAN-SF splits (train-only imputation):")
    _print_split_summary(f"Train (P{list(train_partitions)})", y_train)
    _print_split_summary(f"Val   (P{list(val_partitions)})", y_val)
    _print_split_summary(f"Test  (P{list(test_partitions)})", y_test)

    return X_train, y_train, X_val, y_val, X_test, y_test, train_cols, train_medians


def build_model(model_type, scale_pos_weight, random_state=42):
    """Instantiates an imbalanced classification baseline by name."""
    key = model_type.lower()
    if key == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1
        )
    if key == "xgboost":
        return xgb.XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=-1,
            eval_metric="logloss"
        )
    if key == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state
            )
        )
    if key == "rf":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1
        )
    raise ValueError(f"Unsupported model type: {model_type}. Choose from {SUPPORTED_MODELS}.")


def _evaluate_and_log(y_true, probs, threshold, label):
    """Evaluates predicted probabilities at a threshold and prints paired metrics + contingency."""
    metrics = evaluate_forecast(y_true, probs, threshold=threshold)
    print(f"  [{label} | tau = {threshold:.3f}]")
    print(f"    Metrics     -> TSS={metrics['tss']:.4f} | HSS={metrics['hss']:.4f} | "
          f"PR-AUC={metrics['pr_auc']:.4f} | Brier={metrics['brier_score']:.4f} | "
          f"Recall(TPR)={metrics['recall']:.4f} | FPR={metrics['fpr']:.4f}")
    print(f"    Contingency -> TP={metrics['tp']:,} | FP={metrics['fp']:,} | "
          f"FN={metrics['fn']:,} | TN={metrics['tn']:,}")
    return metrics


def _log_split_evaluation(split_title, y_true, probs, best_tau, optimize_threshold, threshold_metric, tau_note):
    """Logs metrics and contingency table(s) under a clear dataset split header."""
    print(f"\n  --- {split_title} ({len(y_true):,} samples) ---")
    default_metrics = _evaluate_and_log(y_true, probs, threshold=0.5, label="Default Threshold")
    if optimize_threshold:
        opt_label = f"Operational Threshold ({tau_note}, max {threshold_metric.upper()})"
        return _evaluate_and_log(y_true, probs, threshold=best_tau, label=opt_label)
    return default_metrics


def _print_benchmark_summary(results, train_label, val_label, test_label):
    """Prints a side-by-side summary table of all evaluated models at their operational thresholds."""
    print("\n" + "=" * 92)
    print("FINAL BENCHMARK SUMMARY (At Operational Threshold tau*)")
    print(f"Splits -> Train: {train_label} | Val: {val_label} | Test: {test_label}")
    print("=" * 92)
    header = f"{'Model':<10} {'tau*':>6} {'Train TSS':>10} {'Val TSS':>9} {'Test TSS':>9} {'Test HSS':>9} {'Test PR-AUC':>12} {'Test Brier':>11}"
    print(header)
    print("-" * 92)
    for row in results:
        tr = row.get("train_metrics") or {}
        va = row.get("val_metrics") or {}
        te = row.get("test_metrics") or {}
        print(
            f"{row['model_type'].upper():<10} "
            f"{row['threshold']:>6.3f} "
            f"{tr.get('tss', float('nan')):>10.4f} "
            f"{va.get('tss', float('nan')):>9.4f} "
            f"{te.get('tss', float('nan')):>9.4f} "
            f"{te.get('hss', float('nan')):>9.4f} "
            f"{te.get('pr_auc', float('nan')):>12.4f} "
            f"{te.get('brier_score', float('nan')):>11.4f}"
        )
    print("=" * 92)


def fit_and_evaluate_model(
    model_type,
    X_train,
    y_train,
    X_val,
    y_val,
    feature_names,
    train_medians,
    X_test=None,
    y_test=None,
    train_split_name="Training Set",
    val_split_name="Validation Set",
    test_split_name="Test Set",
    optimize_threshold=True,
    threshold_metric="tss",
    calibrate=None,
    random_state=42,
    output_model_dir="models"
):
    """Fits a model, optionally calibrates and tunes tau on val, evaluates on train/val/test, and saves."""
    os.makedirs(output_model_dir, exist_ok=True)
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    scale_pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0

    print("\n" + "=" * 76)
    print(f"MODEL: {model_type.upper()}  (scale_pos_weight={scale_pos_weight:.2f})")
    print("=" * 76)

    model = build_model(model_type, scale_pos_weight=scale_pos_weight, random_state=random_state)
    model.fit(X_train, y_train)

    if calibrate in ("sigmoid", "isotonic"):
        print(f"  Applying {calibrate} probability calibration on {val_split_name}...")
        calibrator = CalibratedClassifierCV(FrozenEstimator(model), method=calibrate)
        calibrator.fit(X_val, y_val)
        fitted_model = calibrator
    else:
        fitted_model = model

    train_probs = fitted_model.predict_proba(X_train)[:, 1]
    val_probs = fitted_model.predict_proba(X_val)[:, 1]

    if optimize_threshold:
        best_tau, _, _ = find_optimal_threshold(y_val, val_probs, metric=threshold_metric)
    else:
        best_tau = 0.5

    train_metrics = _log_split_evaluation(
        train_split_name,
        y_train,
        train_probs,
        best_tau,
        optimize_threshold,
        threshold_metric,
        tau_note=f"tuned on {val_split_name}",
    )
    val_metrics = _log_split_evaluation(
        val_split_name,
        y_val,
        val_probs,
        best_tau,
        optimize_threshold,
        threshold_metric,
        tau_note=f"tuned on {val_split_name}",
    )

    test_metrics = None
    if X_test is not None and y_test is not None:
        test_probs = fitted_model.predict_proba(X_test)[:, 1]
        test_metrics = _log_split_evaluation(
            test_split_name,
            y_test,
            test_probs,
            best_tau,
            optimize_threshold,
            threshold_metric,
            tau_note=f"applied from {val_split_name}",
        )

    save_path = os.path.join(output_model_dir, f"{model_type.lower()}_baseline.joblib")
    bundle = {
        "model": fitted_model,
        "model_type": model_type.lower(),
        "threshold": float(best_tau),
        "threshold_metric": threshold_metric,
        "calibrated": calibrate,
        "features": list(feature_names),
        "train_medians": train_medians.to_dict(),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    joblib.dump(bundle, save_path)
    print(f"\n  Saved model bundle to: {save_path}")

    return fitted_model, {
        "model_type": model_type.lower(),
        "threshold": float(best_tau),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "model_path": save_path,
    }


def train_chronological(
    data_dir="data/processed",
    model_type="lightgbm",
    train_partitions=(1, 2, 3),
    val_partitions=(4,),
    test_partitions=(5,),
    optimize_threshold=True,
    threshold_metric="tss",
    calibrate=None,
    random_state=42,
    output_model_dir="models"
):
    """
    Runs the full leakage-free chronological SWAN-SF training & benchmarking pipeline.
    Supports a single model name or 'all' to benchmark all supported baselines.
    """
    X_train, y_train, X_val, y_val, X_test, y_test, feature_names, train_medians = (
        load_multi_partition_splits(
            data_dir=data_dir,
            train_partitions=train_partitions,
            val_partitions=val_partitions,
            test_partitions=test_partitions,
        )
    )

    train_label = f"Partitions {list(train_partitions)}"
    val_label = f"Partition {list(val_partitions)}"
    test_label = f"Partition {list(test_partitions)}"

    models_to_run = list(SUPPORTED_MODELS) if model_type.lower() == "all" else [model_type.lower()]
    results = []
    last_model = None

    for name in models_to_run:
        last_model, summary = fit_and_evaluate_model(
            model_type=name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            feature_names=feature_names,
            train_medians=train_medians,
            X_test=X_test,
            y_test=y_test,
            train_split_name=f"1. Training Set ({train_label})",
            val_split_name=f"2. Validation Set ({val_label})",
            test_split_name=f"3. Unseen Test Set ({test_label})",
            optimize_threshold=optimize_threshold,
            threshold_metric=threshold_metric,
            calibrate=calibrate,
            random_state=random_state,
            output_model_dir=output_model_dir,
        )
        results.append(summary)

    _print_benchmark_summary(results, train_label=train_label, val_label=val_label, test_label=test_label)

    report_path = os.path.join(output_model_dir, "benchmark_results.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved benchmark summary to: {report_path}")

    return (last_model, results[0]["test_metrics"]) if len(results) == 1 else (results, report_path)


def train_baseline(
    data_path="data/processed/partition1_tabular.csv",
    model_type="lightgbm",
    val_size=0.2,
    random_state=42,
    optimize_threshold=True,
    threshold_metric="tss",
    calibrate=None,
    output_model_dir="models"
):
    """
    Trains a single-file tabular baseline with stratified split and train-only imputation.
    """
    X_raw, y, feature_names = load_dataset(data_path, impute_medians=False)

    X_train, X_val, y_train, y_val = train_test_split(
        X_raw, y, test_size=val_size, random_state=random_state, stratify=y
    )

    train_medians = _compute_train_medians(X_train)
    X_train = X_train.fillna(train_medians)
    X_val = X_val.fillna(train_medians)

    model, summary = fit_and_evaluate_model(
        model_type=model_type,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        feature_names=feature_names,
        train_medians=train_medians,
        optimize_threshold=optimize_threshold,
        threshold_metric=threshold_metric,
        calibrate=calibrate,
        random_state=random_state,
        output_model_dir=output_model_dir,
    )
    return model, summary["val_metrics"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train space weather flare forecasting models")
    parser.add_argument("--data", type=str, default=None, help="Optional single CSV path (overrides multi-partition mode)")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Directory containing partition*_tabular.csv")
    parser.add_argument(
        "--model",
        type=str,
        default="lightgbm",
        choices=[*SUPPORTED_MODELS, "all"],
        help="Model type or 'all' to benchmark every baseline (multi-partition mode)",
    )
    parser.add_argument("--metric", type=str, default="tss", choices=["tss", "hss"], help="Threshold optimization metric")
    parser.add_argument("--calibrate", type=str, default=None, choices=["sigmoid", "isotonic"], help="Optional probability calibration")
    parser.add_argument("--optimize-threshold", action="store_true", help="Enable validation threshold optimization (enabled by default)")
    parser.add_argument("--no-optimize", action="store_true", help="Disable threshold optimization")
    parser.add_argument("--output-dir", type=str, default="models", help="Directory for saved models and benchmark JSON")
    args = parser.parse_args()

    optimize = not args.no_optimize

    if args.data:
        if args.model == "all":
            raise ValueError("--model all is only supported in multi-partition mode (without --data).")
        train_baseline(
            data_path=args.data,
            model_type=args.model,
            optimize_threshold=optimize,
            threshold_metric=args.metric,
            calibrate=args.calibrate,
            output_model_dir=args.output_dir,
        )
    else:
        train_chronological(
            data_dir=args.data_dir,
            model_type=args.model,
            optimize_threshold=optimize,
            threshold_metric=args.metric,
            calibrate=args.calibrate,
            output_model_dir=args.output_dir,
        )
