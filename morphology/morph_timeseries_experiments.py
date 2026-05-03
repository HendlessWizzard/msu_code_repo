#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Расширенные эксперименты для курсовой по морфологической фильтрации
временных рядов в смысле Пытьева--Чуличкова.

Файл должен лежать рядом с:
    morph_timeseries_experiments.py

Добавляет эксперименты:
1. projection_tests    — проверка A_tau w >= 0, P(Px)=Px, нерасширяемости.
2. residual_only       — raw / waveform / residual / waveform+residual.
3. qp_only             — только квазипериодические классы 0,1,2.
4. selective           — selective morphology через M_V(x).
5. compare_qp_admm     — сравнение QP и ADMM.
6. noise_grid_extended — расширенная сетка шумов.

Примеры запуска:

    python morph_experiments_extended.py --experiment projection_tests --out results_extended --method qp

    python morph_experiments_extended.py --experiment residual_only --out results_extended --method qp

    python morph_experiments_extended.py --experiment qp_only --out results_extended --method qp

    python morph_experiments_extended.py --experiment selective --out results_extended --method qp

    python morph_experiments_extended.py --experiment compare_qp_admm --out results_extended

    python morph_experiments_extended.py --experiment noise_grid_extended --out results_extended --method admm

    python morph_experiments_extended.py --experiment all --out results_extended --method qp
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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import morph_timeseries_base as base


Array = np.ndarray
FeatureMode = Literal["raw", "waveform", "residual", "wave_res", "selective"]


# =============================================================================
# Utility
# =============================================================================

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def remap_labels(y: Array) -> Array:
    unique = sorted(np.unique(y).tolist())
    mapping = {old: new for new, old in enumerate(unique)}
    return np.asarray([mapping[int(v)] for v in y], dtype=int)


def filter_classes(
    X: Array,
    X_clean: Array,
    y: Array,
    classes: Sequence[int],
) -> Tuple[Array, Array, Array]:
    mask = np.isin(y, np.asarray(classes))
    return X[mask], X_clean[mask], remap_labels(y[mask])


def split_arrays(
    X: Array,
    X_clean: Array,
    y: Array,
    test_size: float,
    val_size_from_trainval: float,
    seed: int,
):
    idx = np.arange(len(y))

    idx_trainval, idx_test = train_test_split(
        idx,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )

    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=val_size_from_trainval,
        stratify=y[idx_trainval],
        random_state=seed + 1,
    )

    return {
        "train": (X[idx_train], X_clean[idx_train], y[idx_train], idx_train),
        "val": (X[idx_val], X_clean[idx_val], y[idx_val], idx_val),
        "test": (X[idx_test], X_clean[idx_test], y[idx_test], idx_test),
    }


# =============================================================================
# Feature maps
# =============================================================================

def extended_feature_map(
    X: Array,
    mode: FeatureMode,
    model: Literal["LR", "1NN"],
    W: Optional[Array] = None,
    R: Optional[Array] = None,
    morph_index: Optional[Array] = None,
    theta: Optional[float] = None,
) -> Array:
    """
    Расширенные признаковые отображения.

    raw:
        x

    waveform:
        P_V x

    residual:
        x - P_V x

    wave_res:
        (P_V x, x - P_V x)

    selective:
        если M_V(x) <= theta, используем morphology-блок,
        иначе raw-блок.

    Для LR используются статистико-FFT признаки из базового файла.
    Для 1NN используются сами векторы.
    """
    if mode == "raw":
        return base.feature_map(X, "raw", model=model)

    if W is None or R is None:
        raise ValueError(f"W and R are required for mode={mode}")

    if morph_index is None:
        morph_index = np.linalg.norm(R, axis=1) / (np.linalg.norm(X, axis=1) + 1e-12)

    if mode == "waveform":
        return base.feature_map(X, "waveform", W=W, R=R, model=model)

    if mode == "wave_res":
        return base.feature_map(X, "wave_res", W=W, R=R, model=model)

    if mode == "residual":
        if model == "LR":
            return np.hstack(
                [
                    base.statistical_fft_features(R),
                    np.linalg.norm(R, axis=1, keepdims=True),
                    morph_index.reshape(-1, 1),
                ]
            )

        return R

    if mode == "selective":
        if theta is None:
            raise ValueError("theta is required for selective mode")

        gate = (morph_index <= theta).astype(float).reshape(-1, 1)

        if model == "LR":
            raw_feat = base.statistical_fft_features(X)
            wave_feat = base.statistical_fft_features(W)
            res_feat = base.statistical_fft_features(R)

            raw_block = raw_feat * (1.0 - gate)
            wave_block = wave_feat * gate
            res_block = res_feat * gate

            return np.hstack(
                [
                    raw_block,
                    wave_block,
                    res_block,
                    morph_index.reshape(-1, 1),
                    gate,
                ]
            )

        raw_block = X * (1.0 - gate)
        wave_block = W * gate
        res_block = R * gate

        return np.hstack(
            [
                raw_block,
                wave_block,
                res_block,
                morph_index.reshape(-1, 1),
                gate,
            ]
        )

    raise ValueError(f"Unknown feature mode: {mode}")


def evaluate_classifier(
    X_train_feat: Array,
    y_train: Array,
    X_test_feat: Array,
    y_test: Array,
    model: Literal["LR", "1NN"],
) -> Dict[str, float]:
    clf = base.make_classifier(model)
    clf.fit(X_train_feat, y_train)
    pred = clf.predict(X_test_feat)

    return {
        "acc": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
    }


# =============================================================================
# P0 selection
# =============================================================================

def select_p0_extended(
    X_train: Array,
    y_train: Array,
    X_val: Array,
    y_val: Array,
    p0_grid: Sequence[int],
    proj_cfg: base.ProjectionConfig,
    mode: FeatureMode,
    model: Literal["LR", "1NN"],
    out_dir: Path,
    label: str,
) -> Tuple[int, pd.DataFrame]:
    """
    Подбор P0 по validation macro-F1.
    """
    rows: List[dict] = []

    for P0 in p0_grid:
        W_train, R_train, info_train = base.morph_transform_dataset(
            X_train,
            P0,
            proj_cfg,
            desc=f"{label}: P0={P0}, train",
        )

        W_val, R_val, info_val = base.morph_transform_dataset(
            X_val,
            P0,
            proj_cfg,
            desc=f"{label}: P0={P0}, val",
        )

        mi_train = info_train["morph_index"].to_numpy()
        mi_val = info_val["morph_index"].to_numpy()

        F_train = extended_feature_map(
            X_train,
            mode,
            model,
            W_train,
            R_train,
            mi_train,
        )

        F_val = extended_feature_map(
            X_val,
            mode,
            model,
            W_val,
            R_val,
            mi_val,
        )

        metrics = evaluate_classifier(F_train, y_train, F_val, y_val, model)

        rows.append(
            {
                "P0": P0,
                "mode": mode,
                "model": model,
                **metrics,
                "mean_morph_index_val": float(np.mean(mi_val)),
                "mean_projection_time_val": float(info_val["time_sec"].mean()),
            }
        )

    df = pd.DataFrame(rows).sort_values(["macro_f1", "acc"], ascending=False)
    df.to_csv(out_dir / f"validation_{label}_{model}_{mode}.csv", index=False)

    best_p0 = int(df.iloc[0]["P0"])
    return best_p0, df


# =============================================================================
# Experiment 1: raw / waveform / residual / waveform+residual
# =============================================================================

def run_residual_only_experiment(
    data_cfg: base.DatasetConfig,
    noise_cfg: base.NoiseConfig,
    proj_cfg: base.ProjectionConfig,
    exp_cfg: base.ExperimentConfig,
    out_dir: Path,
    classes: Optional[Sequence[int]] = None,
    name: str = "residual_only",
) -> pd.DataFrame:
    """
    Сравнивает:
        raw,
        waveform,
        residual,
        waveform+residual.

    Если classes=(0,1,2), получается эксперимент только на квазипериодических классах.
    """
    out_dir = ensure_dir(out_dir / name)

    X, X_clean, y = base.make_dataset(data_cfg, noise_cfg)

    if classes is not None:
        X, X_clean, y = filter_classes(X, X_clean, y, classes)

    split = split_arrays(
        X,
        X_clean,
        y,
        test_size=exp_cfg.test_size,
        val_size_from_trainval=exp_cfg.val_size_from_trainval,
        seed=exp_cfg.random_state,
    )

    X_train, _, y_train, _ = split["train"]
    X_val, _, y_val, _ = split["val"]
    X_test, _, y_test, _ = split["test"]

    results: List[dict] = []

    # Baselines
    for model in ["LR", "1NN"]:
        F_train = extended_feature_map(X_train, "raw", model)
        F_test = extended_feature_map(X_test, "raw", model)

        metrics = evaluate_classifier(F_train, y_train, F_test, y_test, model)

        results.append(
            {
                "experiment": name,
                "classes": "all" if classes is None else ",".join(map(str, classes)),
                "method": "baseline",
                "model": model,
                "features": "raw",
                "P0": np.nan,
                **metrics,
            }
        )

    # Morphological modes
    for model in ["LR", "1NN"]:
        for mode in ["waveform", "residual", "wave_res"]:
            best_p0, _ = select_p0_extended(
                X_train,
                y_train,
                X_val,
                y_val,
                exp_cfg.p0_grid,
                proj_cfg,
                mode,
                model,
                out_dir,
                label=name,
            )

            X_trainval = np.vstack([X_train, X_val])
            y_trainval = np.concatenate([y_train, y_val])

            W_trainval, R_trainval, info_trainval = base.morph_transform_dataset(
                X_trainval,
                best_p0,
                proj_cfg,
                desc=f"{name}: trainval, {mode}",
            )

            W_test, R_test, info_test = base.morph_transform_dataset(
                X_test,
                best_p0,
                proj_cfg,
                desc=f"{name}: test, {mode}",
            )

            mi_trainval = info_trainval["morph_index"].to_numpy()
            mi_test = info_test["morph_index"].to_numpy()

            F_trainval = extended_feature_map(
                X_trainval,
                mode,
                model,
                W_trainval,
                R_trainval,
                mi_trainval,
            )

            F_test = extended_feature_map(
                X_test,
                mode,
                model,
                W_test,
                R_test,
                mi_test,
            )

            metrics = evaluate_classifier(F_trainval, y_trainval, F_test, y_test, model)

            results.append(
                {
                    "experiment": name,
                    "classes": "all" if classes is None else ",".join(map(str, classes)),
                    "method": "morph",
                    "model": model,
                    "features": mode,
                    "P0": best_p0,
                    **metrics,
                    "mean_morph_index_test": float(np.mean(mi_test)),
                    "mean_projection_time_test": float(info_test["time_sec"].mean()),
                }
            )

    df = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    df.to_csv(out_dir / f"{name}_results.csv", index=False)

    plot_bar_results(
        df,
        out_dir / f"{name}_macro_f1.png",
        title=name,
    )

    return df


# =============================================================================
# Experiment 2: quasi-periodic classes only
# =============================================================================

def run_qp_only_experiment(
    data_cfg: base.DatasetConfig,
    noise_cfg: base.NoiseConfig,
    proj_cfg: base.ProjectionConfig,
    exp_cfg: base.ExperimentConfig,
    out_dir: Path,
) -> pd.DataFrame:
    """
    Эксперимент только на классах 0,1,2.
    """
    return run_residual_only_experiment(
        data_cfg=data_cfg,
        noise_cfg=noise_cfg,
        proj_cfg=proj_cfg,
        exp_cfg=exp_cfg,
        out_dir=out_dir,
        classes=(0, 1, 2),
        name="qp_only",
    )


# =============================================================================
# Experiment 3: selective morphology
# =============================================================================

def select_p0_theta_selective(
    X_train: Array,
    y_train: Array,
    X_val: Array,
    y_val: Array,
    p0_grid: Sequence[int],
    theta_grid: Sequence[float],
    proj_cfg: base.ProjectionConfig,
    model: Literal["LR", "1NN"],
    out_dir: Path,
) -> Tuple[int, float, pd.DataFrame]:
    """
    Подбор P0 и theta для selective morphology.

    Phi_theta(x):
        if M_V(x) <= theta:
            use morphology blocks
        else:
            use raw block
    """
    rows: List[dict] = []

    for P0 in p0_grid:
        W_train, R_train, info_train = base.morph_transform_dataset(
            X_train,
            P0,
            proj_cfg,
            desc=f"selective: P0={P0}, train",
        )

        W_val, R_val, info_val = base.morph_transform_dataset(
            X_val,
            P0,
            proj_cfg,
            desc=f"selective: P0={P0}, val",
        )

        mi_train = info_train["morph_index"].to_numpy()
        mi_val = info_val["morph_index"].to_numpy()

        for theta in theta_grid:
            F_train = extended_feature_map(
                X_train,
                "selective",
                model,
                W_train,
                R_train,
                mi_train,
                theta=theta,
            )

            F_val = extended_feature_map(
                X_val,
                "selective",
                model,
                W_val,
                R_val,
                mi_val,
                theta=theta,
            )

            metrics = evaluate_classifier(F_train, y_train, F_val, y_val, model)

            rows.append(
                {
                    "P0": P0,
                    "theta": float(theta),
                    "model": model,
                    **metrics,
                    "selected_fraction_train": float(np.mean(mi_train <= theta)),
                    "selected_fraction_val": float(np.mean(mi_val <= theta)),
                    "mean_morph_index_val": float(np.mean(mi_val)),
                }
            )

    df = pd.DataFrame(rows).sort_values(["macro_f1", "acc"], ascending=False)
    df.to_csv(out_dir / f"validation_selective_{model}.csv", index=False)

    best = df.iloc[0]
    return int(best["P0"]), float(best["theta"]), df


def run_selective_experiment(
    data_cfg: base.DatasetConfig,
    noise_cfg: base.NoiseConfig,
    proj_cfg: base.ProjectionConfig,
    exp_cfg: base.ExperimentConfig,
    out_dir: Path,
) -> pd.DataFrame:
    out_dir = ensure_dir(out_dir / "selective")

    X, X_clean, y = base.make_dataset(data_cfg, noise_cfg)

    split = split_arrays(
        X,
        X_clean,
        y,
        test_size=exp_cfg.test_size,
        val_size_from_trainval=exp_cfg.val_size_from_trainval,
        seed=exp_cfg.random_state,
    )

    X_train, _, y_train, _ = split["train"]
    X_val, _, y_val, _ = split["val"]
    X_test, _, y_test, _ = split["test"]

    results: List[dict] = []

    # Baselines
    for model in ["LR", "1NN"]:
        F_train = extended_feature_map(X_train, "raw", model)
        F_test = extended_feature_map(X_test, "raw", model)

        metrics = evaluate_classifier(F_train, y_train, F_test, y_test, model)

        results.append(
            {
                "method": "baseline",
                "model": model,
                "features": "raw",
                "P0": np.nan,
                "theta": np.nan,
                **metrics,
            }
        )

    theta_grid = np.linspace(0.25, 0.95, 15)

    for model in ["LR", "1NN"]:
        best_p0, best_theta, _ = select_p0_theta_selective(
            X_train,
            y_train,
            X_val,
            y_val,
            exp_cfg.p0_grid,
            theta_grid,
            proj_cfg,
            model,
            out_dir,
        )

        X_trainval = np.vstack([X_train, X_val])
        y_trainval = np.concatenate([y_train, y_val])

        W_trainval, R_trainval, info_trainval = base.morph_transform_dataset(
            X_trainval,
            best_p0,
            proj_cfg,
            desc=f"selective: trainval, {model}",
        )

        W_test, R_test, info_test = base.morph_transform_dataset(
            X_test,
            best_p0,
            proj_cfg,
            desc=f"selective: test, {model}",
        )

        mi_trainval = info_trainval["morph_index"].to_numpy()
        mi_test = info_test["morph_index"].to_numpy()

        F_trainval = extended_feature_map(
            X_trainval,
            "selective",
            model,
            W_trainval,
            R_trainval,
            mi_trainval,
            theta=best_theta,
        )

        F_test = extended_feature_map(
            X_test,
            "selective",
            model,
            W_test,
            R_test,
            mi_test,
            theta=best_theta,
        )

        metrics = evaluate_classifier(F_trainval, y_trainval, F_test, y_test, model)

        results.append(
            {
                "method": "morph",
                "model": model,
                "features": "selective",
                "P0": best_p0,
                "theta": best_theta,
                **metrics,
                "selected_fraction_test": float(np.mean(mi_test <= best_theta)),
                "mean_morph_index_test": float(np.mean(mi_test)),
            }
        )

    df = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    df.to_csv(out_dir / "selective_results.csv", index=False)

    plot_bar_results(
        df,
        out_dir / "selective_macro_f1.png",
        title="Selective morphology",
    )

    plot_selective_validation_heatmaps(out_dir)

    return df


# =============================================================================
# Experiment 4: projection correctness tests
# =============================================================================

def min_constraint_value(w: Array, P0: int) -> float:
    """
    Возвращает min_j (A_tau w)_j.
    Для корректной проекции должно быть >= 0 с точностью численного метода.
    """
    T = w.size
    tau = base.tau_from_p0(T, P0)
    eps = base.sign_pattern_for_tau(tau)
    A = base.build_constraint_matrix(T, tau, eps)
    Aw = A @ w
    return float(np.min(Aw))


def run_projection_tests(
    data_cfg: base.DatasetConfig,
    noise_cfg: base.NoiseConfig,
    proj_cfg: base.ProjectionConfig,
    out_dir: Path,
    P0: int = 40,
    n_samples: int = 40,
    n_pairs: int = 100,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Проверяет три свойства:

    1. Выполнение ограничений:
        A_tau w >= 0

    2. Идемпотентность:
        P(Px) = Px

    3. Нерасширяемость:
        ||Px - Py|| <= ||x - y||
    """
    out_dir = ensure_dir(out_dir / "projection_tests")

    X, _, y = base.make_dataset(data_cfg, noise_cfg)

    rng = np.random.default_rng(data_cfg.random_state + 999)
    ids = rng.choice(np.arange(len(y)), size=min(n_samples, len(y)), replace=False)

    rows: List[dict] = []
    projections: Dict[int, Array] = {}

    for idx in tqdm(ids, desc="projection tests"):
        x = X[idx]

        w, _, info = base.morph_project(x, P0=P0, proj_cfg=proj_cfg)
        ww, _, _ = base.morph_project(w, P0=P0, proj_cfg=proj_cfg)

        projections[int(idx)] = w

        idemp_error = np.linalg.norm(ww - w) / (np.linalg.norm(w) + 1e-12)
        min_aw = min_constraint_value(w, P0)

        rows.append(
            {
                "sample_id": int(idx),
                "class": int(y[idx]),
                "P0": P0,
                "method": proj_cfg.method,
                "min_Aw": min_aw,
                "constraint_violation": float(max(0.0, -min_aw)),
                "idempotence_error": float(idemp_error),
                "morph_index": float(info["morph_index"]),
                "projection_time_sec": float(info["time_sec"]),
            }
        )

    # Non-expansiveness
    pair_rows: List[dict] = []
    ids_list = list(map(int, ids))

    for k in range(n_pairs):
        i, j = rng.choice(ids_list, size=2, replace=False)

        xi = X[i]
        xj = X[j]

        wi = projections[i]
        wj = projections[j]

        ratio = np.linalg.norm(wi - wj) / (np.linalg.norm(xi - xj) + 1e-12)

        pair_rows.append(
            {
                "pair": k,
                "sample_i": i,
                "sample_j": j,
                "nonexpansive_ratio": float(ratio),
                "excess_over_1": float(max(0.0, ratio - 1.0)),
            }
        )

    df = pd.DataFrame(rows)
    pair_df = pd.DataFrame(pair_rows)

    df.to_csv(out_dir / "projection_correctness.csv", index=False)
    pair_df.to_csv(out_dir / "nonexpansiveness_pairs.csv", index=False)

    summary = {
        "method": proj_cfg.method,
        "P0": P0,
        "n_samples": int(len(df)),
        "max_constraint_violation": float(df["constraint_violation"].max()),
        "mean_constraint_violation": float(df["constraint_violation"].mean()),
        "max_idempotence_error": float(df["idempotence_error"].max()),
        "mean_idempotence_error": float(df["idempotence_error"].mean()),
        "max_nonexpansive_ratio": float(pair_df["nonexpansive_ratio"].max()),
        "mean_nonexpansive_ratio": float(pair_df["nonexpansive_ratio"].mean()),
        "max_excess_over_1": float(pair_df["excess_over_1"].max()),
    }

    save_json(out_dir / "projection_tests_summary.json", summary)

    plot_projection_tests(df, pair_df, out_dir)

    return df, pair_df


# =============================================================================
# Experiment 5: QP vs ADMM
# =============================================================================

def run_compare_qp_admm(
    data_cfg: base.DatasetConfig,
    noise_cfg: base.NoiseConfig,
    out_dir: Path,
    P0: int = 40,
    n_samples: int = 60,
) -> pd.DataFrame:
    """
    Сравнивает QP и ADMM:
    - относительное отличие waveform;
    - время работы;
    - нарушение ограничений;
    - morph index.
    """
    out_dir = ensure_dir(out_dir / "compare_qp_admm")

    X, _, y = base.make_dataset(data_cfg, noise_cfg)

    rng = np.random.default_rng(data_cfg.random_state + 1234)
    ids = rng.choice(np.arange(len(y)), size=min(n_samples, len(y)), replace=False)

    qp_cfg = base.ProjectionConfig(method="qp", max_iter=1000, tol=1e-8)
    admm_cfg = base.ProjectionConfig(method="admm", max_iter=2000, admm_rho=10.0)

    rows: List[dict] = []

    for idx in tqdm(ids, desc="QP vs ADMM"):
        x = X[idx]

        w_qp, _, info_qp = base.morph_project(x, P0=P0, proj_cfg=qp_cfg)
        w_admm, _, info_admm = base.morph_project(x, P0=P0, proj_cfg=admm_cfg)

        rel_diff = np.linalg.norm(w_qp - w_admm) / (np.linalg.norm(w_qp) + 1e-12)

        violation_qp = max(0.0, -min_constraint_value(w_qp, P0))
        violation_admm = max(0.0, -min_constraint_value(w_admm, P0))

        rows.append(
            {
                "sample_id": int(idx),
                "class": int(y[idx]),
                "P0": P0,
                "relative_waveform_difference": float(rel_diff),
                "time_qp_sec": float(info_qp["time_sec"]),
                "time_admm_sec": float(info_admm["time_sec"]),
                "speedup_qp_over_admm": float(info_qp["time_sec"] / (info_admm["time_sec"] + 1e-12)),
                "constraint_violation_qp": float(violation_qp),
                "constraint_violation_admm": float(violation_admm),
                "morph_index_qp": float(info_qp["morph_index"]),
                "morph_index_admm": float(info_admm["morph_index"]),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "qp_vs_admm_projection.csv", index=False)

    summary = df.mean(numeric_only=True).to_frame("mean")
    summary["max"] = df.max(numeric_only=True)
    summary.to_csv(out_dir / "qp_vs_admm_summary.csv")

    plot_qp_admm(df, out_dir)

    return df


# =============================================================================
# Experiment 6: extended noise grid
# =============================================================================

def run_noise_grid_extended(
    data_cfg: base.DatasetConfig,
    proj_cfg: base.ProjectionConfig,
    exp_cfg: base.ExperimentConfig,
    out_dir: Path,
    sigma_grid: Sequence[float] = (0.15, 0.25, 0.35, 0.50, 0.70, 1.00),
    p_imp_grid: Sequence[float] = (0.00, 0.01, 0.03, 0.05, 0.10),
    A_drift_grid: Sequence[float] = (0.5,),
) -> pd.DataFrame:
    """
    Расширенная сетка шумов.

    Для скорости сравниваются только LR:
        raw,
        waveform,
        residual,
        waveform+residual.
    """
    out_dir = ensure_dir(out_dir / "noise_grid_extended")

    all_rows: List[pd.DataFrame] = []

    for A_drift in A_drift_grid:
        for sigma in sigma_grid:
            for p_imp in p_imp_grid:
                print(f"\n=== sigma={sigma}, p_imp={p_imp}, A_drift={A_drift} ===")

                noise_cfg = base.NoiseConfig(
                    sigma=float(sigma),
                    p_imp=float(p_imp),
                    A_imp=3.5,
                    A_drift=float(A_drift),
                )

                df = run_residual_only_lr_fast(
                    data_cfg=data_cfg,
                    noise_cfg=noise_cfg,
                    proj_cfg=proj_cfg,
                    exp_cfg=exp_cfg,
                    out_dir=out_dir,
                    tag=f"sigma_{sigma:.2f}_pimp_{p_imp:.2f}_drift_{A_drift:.2f}",
                )

                df["sigma"] = sigma
                df["p_imp"] = p_imp
                df["A_drift"] = A_drift

                all_rows.append(df)

    result = pd.concat(all_rows, ignore_index=True)
    result.to_csv(out_dir / "noise_grid_extended_results.csv", index=False)

    result_delta = add_delta_to_noise_grid(result)
    result_delta.to_csv(out_dir / "noise_grid_extended_with_delta.csv", index=False)

    plot_noise_heatmaps(result_delta, out_dir)

    return result


def run_residual_only_lr_fast(
    data_cfg: base.DatasetConfig,
    noise_cfg: base.NoiseConfig,
    proj_cfg: base.ProjectionConfig,
    exp_cfg: base.ExperimentConfig,
    out_dir: Path,
    tag: str,
) -> pd.DataFrame:
    X, X_clean, y = base.make_dataset(data_cfg, noise_cfg)

    split = split_arrays(
        X,
        X_clean,
        y,
        test_size=exp_cfg.test_size,
        val_size_from_trainval=exp_cfg.val_size_from_trainval,
        seed=exp_cfg.random_state,
    )

    X_train, _, y_train, _ = split["train"]
    X_val, _, y_val, _ = split["val"]
    X_test, _, y_test, _ = split["test"]

    results: List[dict] = []

    F_train = extended_feature_map(X_train, "raw", "LR")
    F_test = extended_feature_map(X_test, "raw", "LR")

    metrics = evaluate_classifier(F_train, y_train, F_test, y_test, "LR")

    results.append(
        {
            "method": "baseline",
            "model": "LR",
            "features": "raw",
            "P0": np.nan,
            **metrics,
        }
    )

    for mode in ["waveform", "residual", "wave_res"]:
        best_p0, _ = select_p0_extended(
            X_train,
            y_train,
            X_val,
            y_val,
            exp_cfg.p0_grid,
            proj_cfg,
            mode,
            "LR",
            out_dir,
            label=f"grid_{tag}",
        )

        X_trainval = np.vstack([X_train, X_val])
        y_trainval = np.concatenate([y_train, y_val])

        W_trainval, R_trainval, info_trainval = base.morph_transform_dataset(
            X_trainval,
            best_p0,
            proj_cfg,
            desc=f"grid {tag}: trainval {mode}",
        )

        W_test, R_test, info_test = base.morph_transform_dataset(
            X_test,
            best_p0,
            proj_cfg,
            desc=f"grid {tag}: test {mode}",
        )

        mi_trainval = info_trainval["morph_index"].to_numpy()
        mi_test = info_test["morph_index"].to_numpy()

        F_trainval = extended_feature_map(
            X_trainval,
            mode,
            "LR",
            W_trainval,
            R_trainval,
            mi_trainval,
        )

        F_test = extended_feature_map(
            X_test,
            mode,
            "LR",
            W_test,
            R_test,
            mi_test,
        )

        metrics = evaluate_classifier(F_trainval, y_trainval, F_test, y_test, "LR")

        results.append(
            {
                "method": "morph",
                "model": "LR",
                "features": mode,
                "P0": best_p0,
                **metrics,
                "mean_morph_index_test": float(np.mean(mi_test)),
            }
        )

    return pd.DataFrame(results)


def add_delta_to_noise_grid(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []

    for key, sub in df.groupby(["sigma", "p_imp", "A_drift"]):
        baseline = sub[(sub["method"] == "baseline") & (sub["features"] == "raw")]

        if baseline.empty:
            continue

        raw_f1 = float(baseline.iloc[0]["macro_f1"])

        for _, row in sub.iterrows():
            d = row.to_dict()
            d["delta_macro_f1_vs_raw"] = float(row["macro_f1"] - raw_f1)
            rows.append(d)

    return pd.DataFrame(rows)


# =============================================================================
# Plots
# =============================================================================

def plot_bar_results(df: pd.DataFrame, path: Path, title: str) -> None:
    dfp = df.copy()
    dfp["label"] = (
        dfp["method"].astype(str)
        + " | "
        + dfp["model"].astype(str)
        + " | "
        + dfp["features"].astype(str)
    )

    dfp = dfp.sort_values("macro_f1", ascending=True)

    plt.figure(figsize=(10, max(4, 0.45 * len(dfp))))
    plt.barh(dfp["label"], dfp["macro_f1"])
    plt.xlabel("Test macro-F1")
    plt.title(title)
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_selective_validation_heatmaps(out_dir: Path) -> None:
    for csv in out_dir.glob("validation_selective_*.csv"):
        df = pd.read_csv(csv)

        if df.empty:
            continue

        pivot = df.pivot_table(
            index="theta",
            columns="P0",
            values="macro_f1",
            aggfunc="mean",
        )

        plt.figure(figsize=(9, 5))
        plt.imshow(pivot.values, aspect="auto", origin="lower")
        plt.colorbar(label="Validation macro-F1")
        plt.xticks(np.arange(len(pivot.columns)), pivot.columns)
        plt.yticks(np.arange(len(pivot.index)), [f"{v:.2f}" for v in pivot.index])
        plt.xlabel(r"$P_0$")
        plt.ylabel(r"$\theta$")
        plt.title(csv.stem)
        plt.tight_layout()
        plt.savefig(out_dir / f"{csv.stem}_heatmap.png", dpi=200)
        plt.close()


def plot_projection_tests(df: pd.DataFrame, pair_df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(df["idempotence_error"], bins=25)
    plt.xlabel(r"$\|P(Px)-Px\|/\|Px\|$")
    plt.ylabel("count")
    plt.title("Idempotence error")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "idempotence_error_hist.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(pair_df["nonexpansive_ratio"], bins=25)
    plt.axvline(1.0, linestyle="--")
    plt.xlabel(r"$\|Px-Py\|/\|x-y\|$")
    plt.ylabel("count")
    plt.title("Non-expansiveness check")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "nonexpansiveness_ratio_hist.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(df["constraint_violation"], bins=25)
    plt.xlabel(r"$\max(0,-\min_j(Aw)_j)$")
    plt.ylabel("count")
    plt.title("Constraint violation")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "constraint_violation_hist.png", dpi=200)
    plt.close()


def plot_qp_admm(df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(df["relative_waveform_difference"], bins=25)
    plt.xlabel(r"$\|w_{QP}-w_{ADMM}\|/\|w_{QP}\|$")
    plt.ylabel("count")
    plt.title("QP vs ADMM waveform difference")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "qp_vs_admm_difference_hist.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.boxplot([df["time_qp_sec"], df["time_admm_sec"]], labels=["QP", "ADMM"])
    plt.ylabel("projection time, sec")
    plt.title("Projection time: QP vs ADMM")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "qp_vs_admm_time_boxplot.png", dpi=200)
    plt.close()


def plot_noise_heatmaps(df_delta: pd.DataFrame, out_dir: Path) -> None:
    for A_drift, sub0 in df_delta.groupby("A_drift"):
        for feature, sub in sub0.groupby("features"):
            if feature == "raw":
                continue

            pivot = sub.pivot_table(
                index="p_imp",
                columns="sigma",
                values="delta_macro_f1_vs_raw",
                aggfunc="mean",
            )

            plt.figure(figsize=(8, 5))
            plt.imshow(pivot.values, aspect="auto", origin="lower")
            plt.colorbar(label=r"$\Delta$ macro-F1 vs LR(raw)")
            plt.xticks(np.arange(len(pivot.columns)), pivot.columns)
            plt.yticks(np.arange(len(pivot.index)), pivot.index)
            plt.xlabel(r"$\sigma$")
            plt.ylabel(r"$p_{imp}$")
            plt.title(f"{feature}, A_drift={A_drift}")
            plt.tight_layout()
            plt.savefig(out_dir / f"heatmap_delta_{feature}_drift_{A_drift:.2f}.png", dpi=200)
            plt.close()


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extended morphology experiments.")

    parser.add_argument(
        "--experiment",
        type=str,
        default="all",
        choices=[
            "all",
            "qp_only",
            "residual_only",
            "selective",
            "projection_tests",
            "compare_qp_admm",
            "noise_grid_extended",
        ],
    )

    parser.add_argument("--out", type=str, default="results_extended")
    parser.add_argument("--method", type=str, choices=["qp", "admm"], default="qp")

    parser.add_argument("--T", type=int, default=200)
    parser.add_argument("--n-per-class", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument("--p-imp", type=float, default=0.02)
    parser.add_argument("--A-imp", type=float, default=3.5)
    parser.add_argument("--A-drift", type=float, default=0.5)

    parser.add_argument(
        "--p0-grid",
        type=str,
        default="28,32,36,40,44,48,52,56,64",
    )

    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-7)
    parser.add_argument("--admm-rho", type=float, default=10.0)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_dir = ensure_dir(Path(args.out))

    p0_grid = tuple(int(x.strip()) for x in args.p0_grid.split(",") if x.strip())

    data_cfg = base.DatasetConfig(
        T=args.T,
        n_per_class=args.n_per_class,
        random_state=args.seed,
    )

    noise_cfg = base.NoiseConfig(
        sigma=args.sigma,
        p_imp=args.p_imp,
        A_imp=args.A_imp,
        A_drift=args.A_drift,
    )

    proj_cfg = base.ProjectionConfig(
        method=args.method,
        max_iter=args.max_iter,
        tol=args.tol,
        admm_rho=args.admm_rho,
    )

    exp_cfg = base.ExperimentConfig(
        p0_grid=p0_grid,
        random_state=args.seed,
    )

    save_json(
        out_dir / "extended_config.json",
        {
            "dataset": asdict(data_cfg),
            "noise": asdict(noise_cfg),
            "projection": asdict(proj_cfg),
            "experiment": asdict(exp_cfg),
            "selected_experiment": args.experiment,
        },
    )

    print(f"Output directory: {out_dir.resolve()}")

    if args.experiment in ("all", "projection_tests"):
        print("\n>>> projection_tests")
        df, pair_df = run_projection_tests(
            data_cfg=data_cfg,
            noise_cfg=noise_cfg,
            proj_cfg=proj_cfg,
            out_dir=out_dir,
        )
        print(df.describe(include="all").to_string())
        print(pair_df.describe(include="all").to_string())

    if args.experiment in ("all", "residual_only"):
        print("\n>>> residual_only")
        df = run_residual_only_experiment(
            data_cfg=data_cfg,
            noise_cfg=noise_cfg,
            proj_cfg=proj_cfg,
            exp_cfg=exp_cfg,
            out_dir=out_dir,
        )
        print(df.to_string(index=False))

    if args.experiment in ("all", "qp_only"):
        print("\n>>> qp_only")
        df = run_qp_only_experiment(
            data_cfg=data_cfg,
            noise_cfg=noise_cfg,
            proj_cfg=proj_cfg,
            exp_cfg=exp_cfg,
            out_dir=out_dir,
        )
        print(df.to_string(index=False))

    if args.experiment in ("all", "selective"):
        print("\n>>> selective")
        df = run_selective_experiment(
            data_cfg=data_cfg,
            noise_cfg=noise_cfg,
            proj_cfg=proj_cfg,
            exp_cfg=exp_cfg,
            out_dir=out_dir,
        )
        print(df.to_string(index=False))

    if args.experiment in ("all", "compare_qp_admm"):
        print("\n>>> compare_qp_admm")
        df = run_compare_qp_admm(
            data_cfg=data_cfg,
            noise_cfg=noise_cfg,
            out_dir=out_dir,
        )
        print(df.describe(include="all").to_string())

    if args.experiment == "noise_grid_extended":
        print("\n>>> noise_grid_extended")
        df = run_noise_grid_extended(
            data_cfg=data_cfg,
            proj_cfg=proj_cfg,
            exp_cfg=exp_cfg,
            out_dir=out_dir,
        )
        print(
            df.groupby(["method", "model", "features"])[["acc", "macro_f1"]]
            .mean()
            .to_string()
        )

    readme = """# Extended morphology experiments

Generated folders:

- projection_tests/
- residual_only/
- qp_only/
- selective/
- compare_qp_admm/
- noise_grid_extended/

Most important CSV files:

- projection_tests/projection_tests_summary.json
- residual_only/residual_only_results.csv
- qp_only/qp_only_results.csv
- selective/selective_results.csv
- compare_qp_admm/qp_vs_admm_summary.csv
- noise_grid_extended/noise_grid_extended_with_delta.csv
"""

    (out_dir / "README_EXTENDED_RESULTS.md").write_text(readme, encoding="utf-8")

    print("\nDone.")


if __name__ == "__main__":
    main()
