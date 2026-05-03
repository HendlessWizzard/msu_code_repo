#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Theory-aligned morphology experiments.

This script is intentionally separate from the extended experiment wrapper.
It uses the restored base implementation in ``morph_timeseries_base.py``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

import morph_timeseries_base as base


Array = np.ndarray
ModelName = Literal["LR", "1NN"]
FeatureMode = Literal["raw", "waveform", "residual", "wave_res", "selective"]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def remap_labels(y: Array) -> Array:
    unique = sorted(np.unique(y).tolist())
    mapping = {old: new for new, old in enumerate(unique)}
    return np.asarray([mapping[int(v)] for v in y], dtype=int)


def filter_classes(X: Array, X_clean: Array, y: Array, classes: Sequence[int]) -> Tuple[Array, Array, Array]:
    mask = np.isin(y, np.asarray(classes))
    return X[mask], X_clean[mask], remap_labels(y[mask])


def stratified_train_val_test_split(
    X: Array,
    X_clean: Array,
    y: Array,
    seed: int,
    test_size: float = 0.25,
    val_size_from_trainval: float = 0.25,
) -> Dict[str, Tuple[Array, Array, Array]]:
    idx = np.arange(len(y))
    idx_trainval, idx_test = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=val_size_from_trainval,
        stratify=y[idx_trainval],
        random_state=seed + 1,
    )
    return {
        "train": (X[idx_train], X_clean[idx_train], y[idx_train]),
        "val": (X[idx_val], X_clean[idx_val], y[idx_val]),
        "test": (X[idx_test], X_clean[idx_test], y[idx_test]),
    }


def classifier(model: ModelName):
    if model == "LR":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, C=1.0, solver="lbfgs", random_state=0),
        )
    if model == "1NN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1, metric="euclidean"))
    raise ValueError(model)


def evaluate_classifier(X_train: Array, y_train: Array, X_test: Array, y_test: Array, model: ModelName) -> Dict[str, float]:
    clf = classifier(model)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    return {
        "acc": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
    }


def constraint_matrix_for_p0(T: int, P0: int) -> Array:
    tau = base.tau_from_p0(T, P0)
    eps = base.sign_pattern_for_tau(tau)
    return base.build_constraint_matrix(T, tau, eps)


def min_constraint_value(w: Array, P0: int) -> float:
    A = constraint_matrix_for_p0(len(w), P0)
    return float(np.min(A @ w))


def constraint_violation(w: Array, P0: int) -> float:
    return float(max(0.0, -min_constraint_value(w, P0)))


def morph_index(x: Array, w: Array) -> float:
    return float(np.linalg.norm(x - w) / (np.linalg.norm(x) + 1e-12))


def project_dataset(X: Array, P0: int, proj_cfg: base.ProjectionConfig, desc: str) -> Tuple[Array, Array, pd.DataFrame]:
    W = np.zeros_like(X)
    R = np.zeros_like(X)
    rows: List[dict] = []
    for i in tqdm(range(X.shape[0]), desc=desc, leave=False):
        w, r, info = base.morph_project(X[i], P0=P0, proj_cfg=proj_cfg)
        W[i] = w
        R[i] = r
        row = dict(info)
        row["sample_id"] = i
        row["P0"] = P0
        rows.append(row)
    return W, R, pd.DataFrame(rows)


def lr_features_from_signal(X: Array) -> Array:
    return base.statistical_fft_features(X)


def feature_map(
    X: Array,
    mode: FeatureMode,
    model: ModelName,
    W: Optional[Array] = None,
    R: Optional[Array] = None,
    M: Optional[Array] = None,
    theta: Optional[float] = None,
) -> Array:
    if mode == "raw":
        return lr_features_from_signal(X) if model == "LR" else X
    if W is None or R is None:
        raise ValueError("W and R are required for morphological feature modes")
    if M is None:
        M = np.linalg.norm(R, axis=1) / (np.linalg.norm(X, axis=1) + 1e-12)
    if mode == "waveform":
        return lr_features_from_signal(W) if model == "LR" else W
    if mode == "residual":
        if model == "LR":
            return np.hstack([lr_features_from_signal(R), np.linalg.norm(R, axis=1, keepdims=True), M.reshape(-1, 1)])
        return R
    if mode == "wave_res":
        if model == "LR":
            return np.hstack([
                lr_features_from_signal(W),
                lr_features_from_signal(R),
                np.linalg.norm(R, axis=1, keepdims=True),
                M.reshape(-1, 1),
            ])
        return np.hstack([W, R])
    if mode == "selective":
        if theta is None:
            raise ValueError("theta is required for selective mode")
        gate = (M <= theta).astype(float).reshape(-1, 1)
        if model == "LR":
            return np.hstack([
                lr_features_from_signal(X) * (1.0 - gate),
                lr_features_from_signal(W) * gate,
                lr_features_from_signal(R) * gate,
                M.reshape(-1, 1),
                gate,
            ])
        return np.hstack([X * (1.0 - gate), W * gate, R * gate, M.reshape(-1, 1), gate])
    raise ValueError(mode)


def select_p0_by_validation(
    X_train: Array,
    y_train: Array,
    X_val: Array,
    y_val: Array,
    p0_grid: Sequence[int],
    proj_cfg: base.ProjectionConfig,
    mode: FeatureMode,
    model: ModelName,
    out_dir: Path,
    tag: str,
) -> Tuple[int, pd.DataFrame]:
    rows: List[dict] = []
    for P0 in p0_grid:
        W_train, R_train, info_train = project_dataset(X_train, P0, proj_cfg, f"{tag}: P0={P0}, train")
        W_val, R_val, info_val = project_dataset(X_val, P0, proj_cfg, f"{tag}: P0={P0}, val")
        M_train = info_train["morph_index"].to_numpy()
        M_val = info_val["morph_index"].to_numpy()
        F_train = feature_map(X_train, mode, model, W=W_train, R=R_train, M=M_train)
        F_val = feature_map(X_val, mode, model, W=W_val, R=R_val, M=M_val)
        metrics = evaluate_classifier(F_train, y_train, F_val, y_val, model)
        rows.append({
            "P0": P0,
            "mode": mode,
            "model": model,
            **metrics,
            "mean_M_val": float(np.mean(M_val)),
            "median_M_val": float(np.median(M_val)),
            "mean_projection_time_val": float(info_val["time_sec"].mean()),
            "n_inflections": float(info_val["n_inflections"].mean()),
        })
    df = pd.DataFrame(rows).sort_values(["macro_f1", "acc"], ascending=False)
    df.to_csv(out_dir / f"validation_P0_{tag}_{model}_{mode}.csv", index=False)
    return int(df.iloc[0]["P0"]), df


def select_p0_theta_by_validation(
    X_train: Array,
    y_train: Array,
    X_val: Array,
    y_val: Array,
    p0_grid: Sequence[int],
    theta_grid: Sequence[float],
    proj_cfg: base.ProjectionConfig,
    model: ModelName,
    out_dir: Path,
    tag: str,
) -> Tuple[int, float, pd.DataFrame]:
    rows: List[dict] = []
    for P0 in p0_grid:
        W_train, R_train, info_train = project_dataset(X_train, P0, proj_cfg, f"{tag}: selective P0={P0}, train")
        W_val, R_val, info_val = project_dataset(X_val, P0, proj_cfg, f"{tag}: selective P0={P0}, val")
        M_train = info_train["morph_index"].to_numpy()
        M_val = info_val["morph_index"].to_numpy()
        for theta in theta_grid:
            F_train = feature_map(X_train, "selective", model, W=W_train, R=R_train, M=M_train, theta=theta)
            F_val = feature_map(X_val, "selective", model, W=W_val, R=R_val, M=M_val, theta=theta)
            metrics = evaluate_classifier(F_train, y_train, F_val, y_val, model)
            rows.append({
                "P0": P0,
                "theta": float(theta),
                "model": model,
                **metrics,
                "selected_fraction_train": float(np.mean(M_train <= theta)),
                "selected_fraction_val": float(np.mean(M_val <= theta)),
                "mean_M_val": float(np.mean(M_val)),
                "median_M_val": float(np.median(M_val)),
            })
    df = pd.DataFrame(rows).sort_values(["macro_f1", "acc"], ascending=False)
    df.to_csv(out_dir / f"validation_selective_{tag}_{model}.csv", index=False)
    best = df.iloc[0]
    return int(best["P0"]), float(best["theta"]), df


def plot_hist(values: Array, path: Path, xlabel: str, title: str, vline: Optional[float] = None) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=30)
    if vline is not None:
        plt.axvline(vline, linestyle="--")
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def experiment_projection_axioms(
    data_cfg: base.DatasetConfig,
    noise_cfg: base.NoiseConfig,
    proj_cfg: base.ProjectionConfig,
    out_dir: Path,
    P0: int = 40,
    n_samples: int = 80,
    n_pairs: int = 200,
) -> None:
    out_dir = ensure_dir(out_dir / "projection_axioms")
    X, _, y = base.make_dataset(data_cfg, noise_cfg)
    rng = np.random.default_rng(data_cfg.random_state + 100)
    ids = rng.choice(np.arange(len(y)), size=min(n_samples, len(y)), replace=False)
    rows: List[dict] = []
    projections: Dict[int, Array] = {}
    for idx in tqdm(ids, desc="T1-T2 projection axioms"):
        x = X[idx]
        w, _, info = base.morph_project(x, P0=P0, proj_cfg=proj_cfg)
        ww, _, _ = base.morph_project(w, P0=P0, proj_cfg=proj_cfg)
        projections[int(idx)] = w
        rows.append({
            "sample_id": int(idx),
            "class": int(y[idx]),
            "P0": P0,
            "method": proj_cfg.method,
            "min_Aw": min_constraint_value(w, P0),
            "constraint_violation": constraint_violation(w, P0),
            "idempotence_error": float(np.linalg.norm(ww - w) / (np.linalg.norm(w) + 1e-12)),
            "morph_index": morph_index(x, w),
            "projection_time_sec": float(info["time_sec"]),
        })
    pair_rows: List[dict] = []
    ids_list = list(map(int, ids))
    for k in tqdm(range(n_pairs), desc="T3 non-expansiveness"):
        i, j = rng.choice(ids_list, size=2, replace=False)
        ratio = np.linalg.norm(projections[i] - projections[j]) / (np.linalg.norm(X[i] - X[j]) + 1e-12)
        pair_rows.append({"pair_id": k, "i": i, "j": j, "nonexpansive_ratio": float(ratio), "excess_over_one": float(max(0.0, ratio - 1.0))})
    df = pd.DataFrame(rows)
    pair_df = pd.DataFrame(pair_rows)
    df.to_csv(out_dir / "projection_axioms_samples.csv", index=False)
    pair_df.to_csv(out_dir / "projection_axioms_pairs.csv", index=False)
    save_json(out_dir / "projection_axioms_summary.json", {
        "P0": P0,
        "method": proj_cfg.method,
        "max_constraint_violation": float(df["constraint_violation"].max()),
        "mean_constraint_violation": float(df["constraint_violation"].mean()),
        "max_idempotence_error": float(df["idempotence_error"].max()),
        "mean_idempotence_error": float(df["idempotence_error"].mean()),
        "max_nonexpansive_ratio": float(pair_df["nonexpansive_ratio"].max()),
        "mean_nonexpansive_ratio": float(pair_df["nonexpansive_ratio"].mean()),
        "max_excess_over_one": float(pair_df["excess_over_one"].max()),
    })
    plot_hist(df["constraint_violation"].to_numpy(), out_dir / "constraint_violation_hist.png", "violation", "Constraint violation")
    plot_hist(df["idempotence_error"].to_numpy(), out_dir / "idempotence_error_hist.png", "relative error", "Idempotence error")
    plot_hist(pair_df["nonexpansive_ratio"].to_numpy(), out_dir / "nonexpansiveness_ratio_hist.png", "ratio", "Non-expansiveness ratio", vline=1.0)


def random_signal_in_shape(T: int, P0: int, rng: np.random.Generator, proj_cfg: base.ProjectionConfig) -> Array:
    z = rng.normal(0.0, 1.0, size=T)
    z += 0.4 * np.sin(2 * np.pi * np.arange(T) / max(P0, 2))
    s, _, _ = base.morph_project(z, P0=P0, proj_cfg=proj_cfg)
    return s


def experiment_error_bounds(
    data_cfg: base.DatasetConfig,
    proj_cfg: base.ProjectionConfig,
    out_dir: Path,
    P0: int = 40,
    n_samples: int = 100,
    sigma_grid: Sequence[float] = (0.05, 0.10, 0.20, 0.35, 0.50, 0.70),
) -> None:
    out_dir = ensure_dir(out_dir / "error_bounds_correct_shape")
    rng = np.random.default_rng(data_cfg.random_state + 200)
    rows: List[dict] = []
    for sigma in sigma_grid:
        for i in tqdm(range(n_samples), desc=f"T4 error bound sigma={sigma}"):
            s = random_signal_in_shape(data_cfg.T, P0, rng, proj_cfg)
            eta = rng.normal(0.0, sigma, size=data_cfg.T)
            x = s + eta
            w, _, info = base.morph_project(x, P0=P0, proj_cfg=proj_cfg)
            lhs = np.linalg.norm(w - s)
            rhs = np.linalg.norm(eta)
            rows.append({
                "sample_id": i,
                "sigma": sigma,
                "P0": P0,
                "lhs_projection_error": float(lhs),
                "rhs_noise_norm": float(rhs),
                "ratio_lhs_rhs": float(lhs / (rhs + 1e-12)),
                "bound_violation": float(max(0.0, lhs - rhs)),
                "morph_index": morph_index(x, w),
                "projection_time_sec": float(info["time_sec"]),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "error_bound_correct_shape.csv", index=False)
    summary = df.groupby("sigma").agg(
        mean_ratio=("ratio_lhs_rhs", "mean"),
        max_ratio=("ratio_lhs_rhs", "max"),
        mean_violation=("bound_violation", "mean"),
        max_violation=("bound_violation", "max"),
        mean_projection_error=("lhs_projection_error", "mean"),
        mean_noise_norm=("rhs_noise_norm", "mean"),
    ).reset_index()
    summary.to_csv(out_dir / "error_bound_correct_shape_summary.csv", index=False)
    plt.figure(figsize=(8, 5))
    for sigma, sub in df.groupby("sigma"):
        plt.scatter(sub["rhs_noise_norm"], sub["lhs_projection_error"], s=12, alpha=0.5, label=f"sigma={sigma}")
    maxv = max(df["rhs_noise_norm"].max(), df["lhs_projection_error"].max())
    plt.plot([0, maxv], [0, maxv], linestyle="--", label="theory bound")
    plt.xlabel("noise norm")
    plt.ylabel("projection error")
    plt.title("Error bound for correct shape: s in V")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "error_bound_correct_shape_scatter.png", dpi=200)
    plt.close()


def experiment_model_mismatch_bounds(
    data_cfg: base.DatasetConfig,
    noise_cfg: base.NoiseConfig,
    proj_cfg: base.ProjectionConfig,
    out_dir: Path,
    P0: int = 40,
    n_samples_per_class: int = 30,
) -> None:
    out_dir = ensure_dir(out_dir / "error_bounds_model_mismatch")
    X, X_clean, y = base.make_dataset(data_cfg, noise_cfg)
    rng = np.random.default_rng(data_cfg.random_state + 201)
    rows: List[dict] = []
    for c in sorted(np.unique(y)):
        ids_c = np.where(y == c)[0]
        ids_c = rng.choice(ids_c, size=min(n_samples_per_class, len(ids_c)), replace=False)
        for idx in tqdm(ids_c, desc=f"T5 mismatch class={c}"):
            x = X[idx]
            s = X_clean[idx]
            w_x, _, _ = base.morph_project(x, P0=P0, proj_cfg=proj_cfg)
            w_s, _, _ = base.morph_project(s, P0=P0, proj_cfg=proj_cfg)
            projection_error = np.linalg.norm(w_x - s)
            noise_norm = np.linalg.norm(x - s)
            model_error = np.linalg.norm(w_s - s)
            rhs = noise_norm + model_error
            rows.append({
                "sample_id": int(idx),
                "class": int(c),
                "P0": P0,
                "projection_error": float(projection_error),
                "noise_norm": float(noise_norm),
                "model_error_dist_s_V": float(model_error),
                "rhs_noise_plus_model": float(rhs),
                "ratio_projection_to_bound": float(projection_error / (rhs + 1e-12)),
                "bound_violation": float(max(0.0, projection_error - rhs)),
                "M_noisy": morph_index(x, w_x),
                "M_clean": morph_index(s, w_s),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "model_mismatch_bound_samples.csv", index=False)
    summary = df.groupby("class").agg(
        mean_projection_error=("projection_error", "mean"),
        mean_noise_norm=("noise_norm", "mean"),
        mean_model_error=("model_error_dist_s_V", "mean"),
        mean_ratio=("ratio_projection_to_bound", "mean"),
        max_ratio=("ratio_projection_to_bound", "max"),
        max_bound_violation=("bound_violation", "max"),
        mean_M_clean=("M_clean", "mean"),
        mean_M_noisy=("M_noisy", "mean"),
    ).reset_index()
    summary.to_csv(out_dir / "model_mismatch_bound_summary_by_class.csv", index=False)


def experiment_adequacy(
    data_cfg: base.DatasetConfig,
    noise_cfg: base.NoiseConfig,
    proj_cfg: base.ProjectionConfig,
    out_dir: Path,
    p0_grid: Sequence[int],
) -> None:
    out_dir = ensure_dir(out_dir / "adequacy_index")
    X, _, y = base.make_dataset(data_cfg, noise_cfg)
    is_qp = np.isin(y, [0, 1, 2]).astype(int)
    all_rows: List[pd.DataFrame] = []
    for P0 in p0_grid:
        _, _, info = project_dataset(X, P0, proj_cfg, f"T7 adequacy P0={P0}")
        df = info.copy()
        df["class"] = y
        df["is_quasi_periodic"] = is_qp
        df["P0"] = P0
        all_rows.append(df)
    result = pd.concat(all_rows, ignore_index=True)
    result.to_csv(out_dir / "adequacy_index_samples.csv", index=False)
    summary = result.groupby(["P0", "class"]).agg(
        mean_M=("morph_index", "mean"),
        median_M=("morph_index", "median"),
        std_M=("morph_index", "std"),
        mean_projection_time=("time_sec", "mean"),
        n_inflections=("n_inflections", "mean"),
    ).reset_index()
    summary.to_csv(out_dir / "adequacy_index_summary_by_class.csv", index=False)
    auc_rows: List[dict] = []
    for P0, sub in result.groupby("P0"):
        score = -sub["morph_index"].to_numpy()
        auc_val = roc_auc_score(sub["is_quasi_periodic"].to_numpy(), score)
        auc_rows.append({
            "P0": P0,
            "auc_qp_detection_by_minus_M": float(auc_val),
            "mean_M_qp": float(sub.loc[sub["is_quasi_periodic"] == 1, "morph_index"].mean()),
            "mean_M_non_qp": float(sub.loc[sub["is_quasi_periodic"] == 0, "morph_index"].mean()),
            "gap_non_qp_minus_qp": float(sub.loc[sub["is_quasi_periodic"] == 0, "morph_index"].mean() - sub.loc[sub["is_quasi_periodic"] == 1, "morph_index"].mean()),
        })
    auc_df = pd.DataFrame(auc_rows).sort_values("auc_qp_detection_by_minus_M", ascending=False)
    auc_df.to_csv(out_dir / "adequacy_auc_by_p0.csv", index=False)
    plt.figure(figsize=(8, 5))
    d = auc_df.sort_values("P0")
    plt.plot(d["P0"], d["auc_qp_detection_by_minus_M"], marker="o")
    plt.xlabel("P0")
    plt.ylabel("AUC for QP detection by -M")
    plt.title("Adequacy index AUC")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "adequacy_auc_by_p0.png", dpi=200)
    plt.close()


def plot_classification_bar(df: pd.DataFrame, path: Path, title: str) -> None:
    d = df.copy()
    d["label"] = d["method"].astype(str) + " | " + d["model"].astype(str) + " | " + d["features"].astype(str)
    d = d.sort_values("macro_f1", ascending=True)
    plt.figure(figsize=(10, max(4, 0.45 * len(d))))
    plt.barh(d["label"], d["macro_f1"])
    plt.xlabel("test macro-F1")
    plt.title(title)
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def run_classification_suite(
    X: Array,
    X_clean: Array,
    y: Array,
    proj_cfg: base.ProjectionConfig,
    p0_grid: Sequence[int],
    out_dir: Path,
    tag: str,
    seed: int,
    modes: Sequence[FeatureMode] = ("raw", "waveform", "residual", "wave_res", "selective"),
    models: Sequence[ModelName] = ("LR", "1NN"),
) -> pd.DataFrame:
    out_dir = ensure_dir(out_dir / tag)
    split = stratified_train_val_test_split(X, X_clean, y, seed=seed)
    X_train, _, y_train = split["train"]
    X_val, _, y_val = split["val"]
    X_test, _, y_test = split["test"]
    results: List[dict] = []
    for model in models:
        if "raw" in modes:
            metrics = evaluate_classifier(feature_map(X_train, "raw", model), y_train, feature_map(X_test, "raw", model), y_test, model)
            results.append({"tag": tag, "method": "baseline", "model": model, "features": "raw", "P0": np.nan, "theta": np.nan, **metrics})
        for mode in modes:
            if mode == "raw":
                continue
            if mode == "selective":
                best_p0, best_theta, _ = select_p0_theta_by_validation(
                    X_train, y_train, X_val, y_val, p0_grid, np.linspace(0.20, 0.95, 16), proj_cfg, model, out_dir, tag
                )
                X_trainval = np.vstack([X_train, X_val])
                y_trainval = np.concatenate([y_train, y_val])
                W_trainval, R_trainval, info_trainval = project_dataset(X_trainval, best_p0, proj_cfg, f"{tag}: selective trainval {model}")
                W_test, R_test, info_test = project_dataset(X_test, best_p0, proj_cfg, f"{tag}: selective test {model}")
                M_trainval = info_trainval["morph_index"].to_numpy()
                M_test = info_test["morph_index"].to_numpy()
                F_trainval = feature_map(X_trainval, "selective", model, W=W_trainval, R=R_trainval, M=M_trainval, theta=best_theta)
                F_test = feature_map(X_test, "selective", model, W=W_test, R=R_test, M=M_test, theta=best_theta)
                metrics = evaluate_classifier(F_trainval, y_trainval, F_test, y_test, model)
                results.append({"tag": tag, "method": "morph", "model": model, "features": "selective", "P0": best_p0, "theta": best_theta, **metrics, "selected_fraction_test": float(np.mean(M_test <= best_theta)), "mean_M_test": float(np.mean(M_test))})
                continue
            best_p0, _ = select_p0_by_validation(X_train, y_train, X_val, y_val, p0_grid, proj_cfg, mode, model, out_dir, tag)
            X_trainval = np.vstack([X_train, X_val])
            y_trainval = np.concatenate([y_train, y_val])
            W_trainval, R_trainval, info_trainval = project_dataset(X_trainval, best_p0, proj_cfg, f"{tag}: trainval {model} {mode}")
            W_test, R_test, info_test = project_dataset(X_test, best_p0, proj_cfg, f"{tag}: test {model} {mode}")
            M_trainval = info_trainval["morph_index"].to_numpy()
            M_test = info_test["morph_index"].to_numpy()
            F_trainval = feature_map(X_trainval, mode, model, W=W_trainval, R=R_trainval, M=M_trainval)
            F_test = feature_map(X_test, mode, model, W=W_test, R=R_test, M=M_test)
            metrics = evaluate_classifier(F_trainval, y_trainval, F_test, y_test, model)
            results.append({"tag": tag, "method": "morph", "model": model, "features": mode, "P0": best_p0, "theta": np.nan, **metrics, "mean_M_test": float(np.mean(M_test)), "median_M_test": float(np.median(M_test)), "mean_projection_time_test": float(info_test["time_sec"].mean())})
    df = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    df.to_csv(out_dir / f"classification_{tag}.csv", index=False)
    plot_classification_bar(df, out_dir / f"classification_{tag}_macro_f1.png", f"Classification: {tag}")
    return df


def experiment_classification(data_cfg: base.DatasetConfig, noise_cfg: base.NoiseConfig, proj_cfg: base.ProjectionConfig, out_dir: Path, p0_grid: Sequence[int]) -> None:
    out_dir = ensure_dir(out_dir / "classification")
    X, X_clean, y = base.make_dataset(data_cfg, noise_cfg)
    all_df = run_classification_suite(X, X_clean, y, proj_cfg, p0_grid, out_dir, "all_classes", data_cfg.random_state)
    X_qp, Xc_qp, y_qp = filter_classes(X, X_clean, y, [0, 1, 2])
    qp_df = run_classification_suite(X_qp, Xc_qp, y_qp, proj_cfg, p0_grid, out_dir, "quasi_periodic_classes_0_1_2", data_cfg.random_state)
    X_non, Xc_non, y_non = filter_classes(X, X_clean, y, [3, 4, 5])
    non_df = run_classification_suite(X_non, Xc_non, y_non, proj_cfg, p0_grid, out_dir, "non_quasi_periodic_classes_3_4_5", data_cfg.random_state)
    combined = pd.concat([all_df, qp_df, non_df], ignore_index=True)
    combined.to_csv(out_dir / "classification_combined.csv", index=False)
    combined.pivot_table(index=["tag", "model"], columns="features", values="macro_f1", aggfunc="max").reset_index().to_csv(out_dir / "classification_summary_pivot.csv", index=False)


def make_controlled_shape_informative_dataset(T: int, n_per_class: int, random_state: int, noise_sigma: float = 0.80) -> Tuple[Array, Array, Array]:
    rng = np.random.default_rng(random_state)
    X_clean: List[Array] = []
    X_noisy: List[Array] = []
    y: List[int] = []
    t = np.arange(T, dtype=float)
    for c in range(3):
        for _ in range(n_per_class):
            period = [32, 42, 54][c] + rng.normal(0.0, 1.0)
            phase = rng.uniform(0, 2 * np.pi)
            amp = 1.0 + 0.1 * rng.normal()
            s = amp * np.sin(2 * np.pi * t / period + phase)
            s += 0.2 * np.sin(4 * np.pi * t / period + 0.5 * phase)
            drift = 0.35 * np.sin(2 * np.pi * t / (1.5 * T) + rng.uniform(0, 2 * np.pi))
            X_clean.append(s)
            X_noisy.append(s + rng.normal(0.0, noise_sigma, size=T) + drift)
            y.append(c)
    return np.vstack(X_noisy), np.vstack(X_clean), np.asarray(y)


def make_controlled_residual_informative_dataset(T: int, n_per_class: int, random_state: int, noise_sigma: float = 0.25) -> Tuple[Array, Array, Array]:
    rng = np.random.default_rng(random_state)
    X_clean: List[Array] = []
    X_noisy: List[Array] = []
    y: List[int] = []
    t = np.arange(T, dtype=float)
    centers = [55, 100, 145]
    for c in range(3):
        for _ in range(n_per_class):
            phase = rng.uniform(-0.15, 0.15)
            s = np.sin(2 * np.pi * t / 42.0 + phase)
            mu = centers[c] + rng.normal(0.0, 2.5)
            bump = 0.9 * np.exp(-0.5 * ((t - mu) / 5.0) ** 2)
            clean = s + bump
            X_clean.append(clean)
            X_noisy.append(clean + rng.normal(0.0, noise_sigma, size=T))
            y.append(c)
    return np.vstack(X_noisy), np.vstack(X_clean), np.asarray(y)


def experiment_controlled(data_cfg: base.DatasetConfig, proj_cfg: base.ProjectionConfig, out_dir: Path, p0_grid: Sequence[int]) -> None:
    out_dir = ensure_dir(out_dir / "controlled")
    X_a, Xc_a, y_a = make_controlled_shape_informative_dataset(data_cfg.T, data_cfg.n_per_class, data_cfg.random_state + 300)
    df_a = run_classification_suite(X_a, Xc_a, y_a, proj_cfg, p0_grid, out_dir, "controlled_shape_informative", data_cfg.random_state)
    X_b, Xc_b, y_b = make_controlled_residual_informative_dataset(data_cfg.T, data_cfg.n_per_class, data_cfg.random_state + 301)
    df_b = run_classification_suite(X_b, Xc_b, y_b, proj_cfg, p0_grid, out_dir, "controlled_residual_informative", data_cfg.random_state)
    pd.concat([df_a, df_b], ignore_index=True).to_csv(out_dir / "controlled_combined.csv", index=False)


def experiment_p0_tradeoff(data_cfg: base.DatasetConfig, noise_cfg: base.NoiseConfig, proj_cfg: base.ProjectionConfig, out_dir: Path, p0_grid: Sequence[int]) -> None:
    out_dir = ensure_dir(out_dir / "p0_tradeoff")
    X, X_clean, y = base.make_dataset(data_cfg, noise_cfg)
    split = stratified_train_val_test_split(X, X_clean, y, seed=data_cfg.random_state)
    X_train, _, y_train = split["train"]
    X_val, _, y_val = split["val"]
    X_test, _, y_test = split["test"]
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])
    rows: List[dict] = []
    for P0 in p0_grid:
        W_trainval, R_trainval, info_trainval = project_dataset(X_trainval, P0, proj_cfg, f"P0 tradeoff trainval P0={P0}")
        W_test, R_test, info_test = project_dataset(X_test, P0, proj_cfg, f"P0 tradeoff test P0={P0}")
        M_trainval = info_trainval["morph_index"].to_numpy()
        M_test = info_test["morph_index"].to_numpy()
        F_trainval = feature_map(X_trainval, "wave_res", "LR", W=W_trainval, R=R_trainval, M=M_trainval)
        F_test = feature_map(X_test, "wave_res", "LR", W=W_test, R=R_test, M=M_test)
        metrics = evaluate_classifier(F_trainval, y_trainval, F_test, y_test, "LR")
        rows.append({"P0": P0, **metrics, "mean_M_test": float(np.mean(M_test)), "median_M_test": float(np.median(M_test)), "mean_n_inflections": float(info_test["n_inflections"].mean()), "mean_projection_time_sec": float(info_test["time_sec"].mean())})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "p0_tradeoff.csv", index=False)
    d = df.sort_values("P0")
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(d["P0"], d["macro_f1"], marker="o", label="macro-F1")
    ax1.set_xlabel("P0")
    ax1.set_ylabel("macro-F1")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(d["P0"], d["mean_M_test"], marker="s", linestyle="--", label="mean M")
    ax2.set_ylabel("mean M")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    plt.title("P0 tradeoff")
    plt.tight_layout()
    plt.savefig(out_dir / "p0_tradeoff_f1_vs_M.png", dpi=200)
    plt.close()


def write_theory_report(out_dir: Path) -> None:
    text = """# Theory-aligned morphology experiments

Generated blocks:

- projection_axioms/
- error_bounds_correct_shape/
- error_bounds_model_mismatch/
- adequacy_index/
- classification/
- controlled/
- p0_tradeoff/
"""
    (out_dir / "README_THEORY_EXPERIMENTS.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Theory-aligned experiments for Pyt'ev--Chulichkov morphology.")
    parser.add_argument("--experiment", type=str, default="all", choices=["all", "projection_axioms", "error_bounds", "adequacy", "classification", "controlled", "p0_tradeoff"])
    parser.add_argument("--out", type=str, default="results_theory")
    parser.add_argument("--method", type=str, choices=["qp", "admm"], default="qp")
    parser.add_argument("--T", type=int, default=200)
    parser.add_argument("--n-per-class", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument("--p-imp", type=float, default=0.02)
    parser.add_argument("--A-imp", type=float, default=3.5)
    parser.add_argument("--A-drift", type=float, default=0.5)
    parser.add_argument("--p0-grid", type=str, default="28,32,36,40,44,48,52,56,64")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-7)
    parser.add_argument("--admm-rho", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(Path(args.out))
    p0_grid = tuple(int(x.strip()) for x in args.p0_grid.split(",") if x.strip())
    data_cfg = base.DatasetConfig(T=args.T, n_per_class=args.n_per_class, random_state=args.seed)
    noise_cfg = base.NoiseConfig(sigma=args.sigma, p_imp=args.p_imp, A_imp=args.A_imp, A_drift=args.A_drift)
    proj_cfg = base.ProjectionConfig(method=args.method, max_iter=args.max_iter, tol=args.tol, admm_rho=args.admm_rho)
    save_json(out_dir / "theory_experiments_config.json", {
        "experiment": args.experiment,
        "dataset": asdict(data_cfg),
        "noise": asdict(noise_cfg),
        "projection": asdict(proj_cfg),
        "p0_grid": p0_grid,
    })
    print(f"Output directory: {out_dir.resolve()}")
    print(f"Projection method: {proj_cfg.method}")
    if args.experiment in ("all", "projection_axioms"):
        print("\n>>> T1-T3: projection axioms")
        experiment_projection_axioms(data_cfg, noise_cfg, proj_cfg, out_dir, P0=40)
    if args.experiment in ("all", "error_bounds"):
        print("\n>>> T4: correct-shape error bound")
        experiment_error_bounds(data_cfg, proj_cfg, out_dir, P0=40)
        print("\n>>> T5: model-mismatch error bound")
        experiment_model_mismatch_bounds(data_cfg, noise_cfg, proj_cfg, out_dir, P0=40)
    if args.experiment in ("all", "adequacy"):
        print("\n>>> T7: adequacy index")
        experiment_adequacy(data_cfg, noise_cfg, proj_cfg, out_dir, p0_grid)
    if args.experiment in ("all", "classification"):
        print("\n>>> T6-T7: classification")
        experiment_classification(data_cfg, noise_cfg, proj_cfg, out_dir, p0_grid)
    if args.experiment in ("all", "controlled"):
        print("\n>>> Controlled theoretical classification experiments")
        experiment_controlled(data_cfg, proj_cfg, out_dir, p0_grid)
    if args.experiment in ("all", "p0_tradeoff"):
        print("\n>>> P0 tradeoff")
        experiment_p0_tradeoff(data_cfg, noise_cfg, proj_cfg, out_dir, p0_grid)
    write_theory_report(out_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
