#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Morphological filtering of time series in the sense of Pyt'ev--Chulichkov
and classification experiments.

The code implements:
1. Synthetic dataset with quasi-periodic and non-quasi-periodic classes.
2. Mixed noise model: Gaussian noise + impulse outliers + slow drift.
3. Morphological projection onto a convex set defined by alternating signs
   of discrete second differences.
4. QP implementation via scipy.optimize.minimize (SLSQP/trust-constr fallback).
5. ADMM implementation for an economical approximate projection.
6. Waveform / residual feature construction.
7. Baseline, waveform-only and waveform+residual classification experiments.
8. Validation selection of P0.
9. Noise-grid stability experiments.
10. Morphological applicability index M_V(x).
11. Additional plots and CSV reports.

Recommended run:
    python morph_timeseries_experiments.py --out results --method qp

For faster approximate runs:
    python morph_timeseries_experiments.py --out results_admm --method admm

Dependencies:
    numpy scipy scikit-learn pandas matplotlib tqdm

Author: generated for the course work
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize
from scipy.sparse import diags, eye
from scipy.sparse.linalg import factorized
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


Array = np.ndarray
ProjectionMethod = Literal["qp", "admm"]


# =============================================================================
# Configuration
# =============================================================================

@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for synthetic time-series generation."""
    T: int = 200
    n_per_class: int = 80
    n_classes: int = 6
    random_state: int = 42


@dataclass(frozen=True)
class NoiseConfig:
    """Mixed noise model:
        x_t = s_t + eta_t + zeta_t + d_t

    eta_t ~ N(0, sigma^2)
    zeta_t = b_t * a_t, b_t ~ Bernoulli(p_imp), a_t ~ Uniform([-A_imp, A_imp])
    d_t = A_drift * sin(2*pi*t/T_drift + phi)
    """
    sigma: float = 0.35
    p_imp: float = 0.02
    A_imp: float = 3.5
    A_drift: float = 0.5
    T_drift_multiplier: float = 1.5


@dataclass(frozen=True)
class ProjectionConfig:
    """Morphological projection configuration."""
    method: ProjectionMethod = "qp"
    max_iter: int = 1000
    tol: float = 1e-7
    admm_rho: float = 10.0
    admm_abs_tol: float = 1e-4
    admm_rel_tol: float = 1e-4


@dataclass(frozen=True)
class ExperimentConfig:
    """Main experiment configuration."""
    p0_grid: Tuple[int, ...] = (28, 32, 36, 40, 44, 48, 52, 56, 64)
    test_size: float = 0.25
    val_size_from_trainval: float = 0.25
    random_state: int = 42


# =============================================================================
# Synthetic signals
# =============================================================================

def _smooth_random_walk(
    rng: np.random.Generator,
    T: int,
    scale: float,
    kernel_size: int = 21,
) -> Array:
    """Smooth random perturbation used for amplitude and phase deformation."""
    raw = rng.normal(0.0, scale, size=T)
    kernel_x = np.linspace(-3.0, 3.0, kernel_size)
    kernel = np.exp(-0.5 * kernel_x**2)
    kernel /= kernel.sum()
    return np.convolve(raw, kernel, mode="same")


def generate_clean_signal(
    class_id: int,
    T: int,
    rng: np.random.Generator,
) -> Array:
    """Generate one clean time series.

    Classes 0-2 are quasi-periodic in morphology.
    Classes 3-5 are non-quasi-periodic controls:
      3: step signal,
      4: sum of Gaussian peaks,
      5: damped sinusoid.
    """
    t = np.arange(T, dtype=float)
    u = t / max(T - 1, 1)

    if class_id == 0:
        # Quasi-periodic sinusoid with slow amplitude and phase deformation.
        period = rng.uniform(34, 44)
        amp = rng.uniform(0.9, 1.3)
        phase = rng.uniform(0, 2 * np.pi)
        amp_mod = 1.0 + 0.18 * np.sin(2 * np.pi * u * rng.uniform(0.6, 1.2) + rng.uniform(0, 2*np.pi))
        phase_warp = 0.35 * np.sin(2 * np.pi * u * rng.uniform(0.5, 1.0) + rng.uniform(0, 2*np.pi))
        y = amp * amp_mod * np.sin(2 * np.pi * t / period + phase + phase_warp)
        y += 0.15 * np.sin(4 * np.pi * t / period + 0.3 * phase)
        return y

    if class_id == 1:
        # Quasi-periodic cap/cup-like asymmetric wave.
        period = rng.uniform(38, 52)
        phase = rng.uniform(0, 2 * np.pi)
        theta = 2 * np.pi * t / period + phase
        y = 0.95 * np.sin(theta) + 0.33 * np.sin(2 * theta + 0.7)
        y += 0.15 * np.cos(3 * theta)
        y *= 1.0 + 0.12 * np.sin(2 * np.pi * u + rng.uniform(0, 2*np.pi))
        return y

    if class_id == 2:
        # Quasi-periodic chirp-like signal with local period variation.
        period0 = rng.uniform(32, 45)
        chirp = rng.uniform(-0.8, 0.8)
        theta = 2 * np.pi * (t / period0 + chirp * (u - 0.5) ** 2)
        phase = rng.uniform(0, 2 * np.pi)
        y = np.sin(theta + phase)
        y += 0.25 * np.sin(2.2 * theta + 0.5)
        y += 0.10 * _smooth_random_walk(rng, T, scale=0.2)
        return y

    if class_id == 3:
        # Step-like signal.
        t0 = int(rng.integers(T // 4, 3 * T // 4))
        low = rng.uniform(-0.8, -0.2)
        high = rng.uniform(0.5, 1.2)
        slope = rng.uniform(-0.3, 0.3)
        y = np.where(t >= t0, high, low)
        y += slope * (u - 0.5)
        return y

    if class_id == 4:
        # Sum of random Gaussian peaks.
        y = np.zeros(T)
        n_peaks = int(rng.integers(2, 5))
        for _ in range(n_peaks):
            mu = rng.uniform(0.15 * T, 0.85 * T)
            width = rng.uniform(4, 14)
            amp = rng.uniform(0.7, 1.6) * rng.choice([-1, 1], p=[0.25, 0.75])
            y += amp * np.exp(-0.5 * ((t - mu) / width) ** 2)
        y += rng.uniform(-0.2, 0.2)
        return y

    if class_id == 5:
        # Damped sinusoid.
        period = rng.uniform(24, 40)
        gamma = rng.uniform(1.2, 3.5)
        phase = rng.uniform(0, 2 * np.pi)
        y = np.exp(-gamma * u) * np.sin(2 * np.pi * t / period + phase)
        y += 0.15 * np.exp(-0.5 * gamma * u) * np.sin(4 * np.pi * t / period + phase)
        return y

    raise ValueError(f"Unknown class_id={class_id}")


def add_noise(clean: Array, cfg: NoiseConfig, rng: np.random.Generator) -> Tuple[Array, Dict[str, Array]]:
    """Add Gaussian noise, impulse outliers and slow drift."""
    T = clean.size
    t = np.arange(T, dtype=float)

    gaussian = rng.normal(0.0, cfg.sigma, size=T)

    mask = rng.random(T) < cfg.p_imp
    impulse_amp = rng.uniform(-cfg.A_imp, cfg.A_imp, size=T)
    impulse = mask.astype(float) * impulse_amp

    T_drift = cfg.T_drift_multiplier * T
    phase = rng.uniform(0, 2 * np.pi)
    drift = cfg.A_drift * np.sin(2 * np.pi * t / T_drift + phase)

    noisy = clean + gaussian + impulse + drift
    components = {
        "gaussian": gaussian,
        "impulse": impulse,
        "drift": drift,
    }
    return noisy, components


def make_dataset(
    data_cfg: DatasetConfig,
    noise_cfg: NoiseConfig,
) -> Tuple[Array, Array, Array]:
    """Create clean and noisy datasets.

    Returns:
        X_noisy: shape (n_samples, T)
        X_clean: shape (n_samples, T)
        y: shape (n_samples,)
    """
    rng = np.random.default_rng(data_cfg.random_state)
    X_clean: List[Array] = []
    X_noisy: List[Array] = []
    y: List[int] = []

    for c in range(data_cfg.n_classes):
        for _ in range(data_cfg.n_per_class):
            clean = generate_clean_signal(c, data_cfg.T, rng)
            noisy, _ = add_noise(clean, noise_cfg, rng)
            X_clean.append(clean)
            X_noisy.append(noisy)
            y.append(c)

    return np.vstack(X_noisy), np.vstack(X_clean), np.asarray(y, dtype=int)


# =============================================================================
# Morphological projection
# =============================================================================

def second_difference_matrix(T: int) -> Array:
    """Dense second-difference matrix D2 of shape (T-2, T)."""
    D = np.zeros((T - 2, T), dtype=float)
    for j in range(T - 2):
        D[j, j] = 1.0
        D[j, j + 1] = -2.0
        D[j, j + 2] = 1.0
    return D


def sparse_second_difference_matrix(T: int):
    """Sparse second-difference matrix D2 of shape (T-2, T)."""
    return diags(
        diagonals=[np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)],
        offsets=[0, 1, 2],
        shape=(T - 2, T),
        format="csc",
    )


def tau_from_p0(T: int, P0: int) -> Array:
    """Construct inflection grid from the characteristic period P0.

    Inflection points are spaced approximately by P0/2.
    """
    half = max(2, int(round(P0 / 2)))
    points = list(range(0, T, half))
    if points[-1] != T - 1:
        points.append(T - 1)
    points = sorted(set(min(max(p, 0), T - 1) for p in points))
    if points[0] != 0:
        points.insert(0, 0)
    return np.asarray(points, dtype=int)


def sign_pattern_for_tau(tau: Array, start_sign: int = 1) -> Array:
    """Alternating sign pattern for intervals."""
    return np.asarray([start_sign * ((-1) ** k) for k in range(len(tau) - 1)], dtype=float)


def constraint_signs_by_index(T: int, tau: Array, eps: Array) -> Array:
    """Build epsilon_j for each second-difference index j=1,...,T-2.

    The returned array has length T-2 and corresponds to D row index j-1.
    If a second difference index is exactly on an inflection boundary, the
    nearest interval convention is used; this is harmless for experiments.
    """
    signs = np.ones(T - 2, dtype=float)
    for k in range(len(tau) - 1):
        left, right = tau[k], tau[k + 1]
        # second-difference mathematical index j is in (left, right)
        for j in range(max(1, left + 1), min(T - 1, right)):
            signs[j - 1] = eps[k]
    return signs


def build_constraint_matrix(T: int, tau: Array, eps: Array) -> Array:
    """Build dense A such that A f >= 0."""
    D = second_difference_matrix(T)
    signs = constraint_signs_by_index(T, tau, eps)
    return signs[:, None] * D


def project_qp(
    x: Array,
    tau: Array,
    eps: Array,
    cfg: ProjectionConfig,
) -> Array:
    """Exact morphological projection via convex quadratic programming."""
    T = x.size
    A = build_constraint_matrix(T, tau, eps)

    def fun(f: Array) -> float:
        d = f - x
        return 0.5 * float(np.dot(d, d))

    def jac(f: Array) -> Array:
        return f - x

    constraint = LinearConstraint(A, lb=np.zeros(A.shape[0]), ub=np.full(A.shape[0], np.inf))

    # x itself is a good warm start; if infeasible, SLSQP still handles it.
    res = minimize(
        fun,
        x0=x.copy(),
        jac=jac,
        constraints=[constraint],
        method="SLSQP",
        options={
            "ftol": cfg.tol,
            "maxiter": cfg.max_iter,
            "disp": False,
        },
    )

    if not res.success:
        # Fallback to trust-constr.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res2 = minimize(
                fun,
                x0=res.x if np.all(np.isfinite(res.x)) else x.copy(),
                jac=jac,
                hess=lambda _: np.eye(T),
                constraints=[constraint],
                method="trust-constr",
                options={
                    "gtol": cfg.tol,
                    "xtol": cfg.tol,
                    "maxiter": cfg.max_iter,
                    "verbose": 0,
                },
            )
        if res2.success:
            return np.asarray(res2.x, dtype=float)

        warnings.warn(f"QP solver failed: {res.message}; fallback failed: {res2.message}")
        return np.asarray(res.x, dtype=float)

    return np.asarray(res.x, dtype=float)


def project_admm(
    x: Array,
    tau: Array,
    eps: Array,
    cfg: ProjectionConfig,
) -> Array:
    """Approximate projection using ADMM.

    Solves:
        min_f 0.5||x-f||^2 + I_K(z), z = S D2 f,
    where K = nonnegative orthant and S applies morphology signs.

    This is efficient because the f-step uses a banded sparse system:
        (I + rho B^T B) f = x + rho B^T (z-u).
    """
    T = x.size
    D = sparse_second_difference_matrix(T)
    signs = constraint_signs_by_index(T, tau, eps)
    # B = S D
    B = diags(signs, 0, shape=(T - 2, T - 2), format="csc") @ D

    rho = cfg.admm_rho
    lhs = eye(T, format="csc") + rho * (B.T @ B)
    solve = factorized(lhs)

    z = np.maximum(B @ x, 0.0)
    u = np.zeros_like(z)
    f = x.copy()

    sqrt_m = math.sqrt(z.size)

    for _ in range(cfg.max_iter):
        z_old = z.copy()

        rhs = x + rho * (B.T @ (z - u))
        f = solve(rhs)

        Bf = B @ f
        z = np.maximum(Bf + u, 0.0)
        u = u + Bf - z

        primal = np.linalg.norm(Bf - z)
        dual = rho * np.linalg.norm(B.T @ (z - z_old))

        eps_pri = sqrt_m * cfg.admm_abs_tol + cfg.admm_rel_tol * max(np.linalg.norm(Bf), np.linalg.norm(z))
        eps_dual = math.sqrt(T) * cfg.admm_abs_tol + cfg.admm_rel_tol * np.linalg.norm(rho * (B.T @ u))

        if primal <= eps_pri and dual <= eps_dual:
            break

    return np.asarray(f, dtype=float)


def morph_project(
    x: Array,
    P0: int,
    proj_cfg: ProjectionConfig,
    start_sign: int = 1,
) -> Tuple[Array, Array, Dict[str, float]]:
    """Compute waveform and residual for one signal."""
    T = x.size
    tau = tau_from_p0(T, P0)
    eps = sign_pattern_for_tau(tau, start_sign=start_sign)

    t0 = time.perf_counter()
    if proj_cfg.method == "qp":
        w = project_qp(x, tau, eps, proj_cfg)
    elif proj_cfg.method == "admm":
        w = project_admm(x, tau, eps, proj_cfg)
    else:
        raise ValueError(f"Unknown projection method: {proj_cfg.method}")

    elapsed = time.perf_counter() - t0
    r = x - w
    info = {
        "time_sec": elapsed,
        "residual_norm": float(np.linalg.norm(r)),
        "morph_index": float(np.linalg.norm(r) / (np.linalg.norm(x) + 1e-12)),
        "n_inflections": int(len(tau)),
    }
    return w, r, info


def morph_transform_dataset(
    X: Array,
    P0: int,
    proj_cfg: ProjectionConfig,
    desc: str = "morph",
) -> Tuple[Array, Array, pd.DataFrame]:
    """Project all rows in X."""
    W = np.zeros_like(X, dtype=float)
    R = np.zeros_like(X, dtype=float)
    rows: List[Dict[str, float]] = []

    for i in tqdm(range(X.shape[0]), desc=desc, leave=False):
        w, r, info = morph_project(X[i], P0=P0, proj_cfg=proj_cfg)
        W[i] = w
        R[i] = r
        info["sample_id"] = i
        rows.append(info)

    return W, R, pd.DataFrame(rows)


# =============================================================================
# Features and classifiers
# =============================================================================

def statistical_fft_features(X: Array, n_fft: int = 16) -> Array:
    """Feature extractor for logistic regression.

    Uses simple time-domain statistics and low-frequency FFT magnitudes.
    """
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    minv = X.min(axis=1)
    maxv = X.max(axis=1)
    q10 = np.quantile(X, 0.10, axis=1)
    q25 = np.quantile(X, 0.25, axis=1)
    q50 = np.quantile(X, 0.50, axis=1)
    q75 = np.quantile(X, 0.75, axis=1)
    q90 = np.quantile(X, 0.90, axis=1)
    energy = np.mean(X**2, axis=1)
    rough = np.mean(np.diff(X, axis=1) ** 2, axis=1)
    curvature = np.mean(np.diff(X, n=2, axis=1) ** 2, axis=1)

    fft_mag = np.abs(np.fft.rfft(X, axis=1))[:, 1:n_fft + 1]
    fft_mag = fft_mag / (np.linalg.norm(fft_mag, axis=1, keepdims=True) + 1e-12)

    feats = np.column_stack([
        mean, std, minv, maxv, q10, q25, q50, q75, q90, energy, rough, curvature, fft_mag
    ])
    return feats


def feature_map(
    X: Array,
    mode: Literal["raw", "waveform", "wave_res"],
    W: Optional[Array] = None,
    R: Optional[Array] = None,
    model: Literal["LR", "1NN"] = "LR",
) -> Array:
    """Build features for a selected classifier.

    For LR, use statistical + FFT features.
    For 1NN, use raw vector-like representation.
    """
    if mode == "raw":
        Z = X
    elif mode == "waveform":
        if W is None:
            raise ValueError("W is required for waveform mode")
        Z = W
    elif mode == "wave_res":
        if W is None or R is None:
            raise ValueError("W and R are required for wave_res mode")
        Z = np.hstack([W, R])
    else:
        raise ValueError(f"Unknown feature mode: {mode}")

    if model == "LR":
        if mode == "wave_res":
            # Extract features separately from waveform and residual.
            assert W is not None and R is not None
            return np.hstack([
                statistical_fft_features(W),
                statistical_fft_features(R),
                # A few morphology-specific scalars.
                np.linalg.norm(R, axis=1, keepdims=True),
                (np.linalg.norm(R, axis=1) / (np.linalg.norm(W + R, axis=1) + 1e-12)).reshape(-1, 1),
            ])
        return statistical_fft_features(Z)

    if model == "1NN":
        return Z

    raise ValueError(f"Unknown classifier model: {model}")


def make_classifier(model: Literal["LR", "1NN"]):
    if model == "LR":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=5000,
                C=1.0,
                solver="lbfgs",
                multi_class="auto",
                random_state=0,
            ),
        )
    if model == "1NN":
        return make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=1, metric="euclidean"),
        )
    raise ValueError(model)


def evaluate_classifier(
    X_train_feat: Array,
    y_train: Array,
    X_test_feat: Array,
    y_test: Array,
    model: Literal["LR", "1NN"],
) -> Dict[str, float]:
    clf = make_classifier(model)
    clf.fit(X_train_feat, y_train)
    pred = clf.predict(X_test_feat)
    return {
        "acc": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
    }


# =============================================================================
# Experiments
# =============================================================================

def split_dataset(
    X: Array,
    X_clean: Array,
    y: Array,
    exp_cfg: ExperimentConfig,
):
    """Stratified train/val/test split."""
    idx = np.arange(len(y))
    idx_trainval, idx_test = train_test_split(
        idx,
        test_size=exp_cfg.test_size,
        stratify=y,
        random_state=exp_cfg.random_state,
    )
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=exp_cfg.val_size_from_trainval,
        stratify=y[idx_trainval],
        random_state=exp_cfg.random_state + 1,
    )

    def take(arr, ids):
        return arr[ids]

    return {
        "train": (take(X, idx_train), take(X_clean, idx_train), y[idx_train], idx_train),
        "val": (take(X, idx_val), take(X_clean, idx_val), y[idx_val], idx_val),
        "test": (take(X, idx_test), take(X_clean, idx_test), y[idx_test], idx_test),
    }


def select_p0_by_validation(
    X_train: Array,
    y_train: Array,
    X_val: Array,
    y_val: Array,
    p0_grid: Sequence[int],
    proj_cfg: ProjectionConfig,
    mode: Literal["waveform", "wave_res"],
    model: Literal["LR", "1NN"],
    cache_dir: Optional[Path] = None,
) -> Tuple[int, pd.DataFrame, Dict[int, Tuple[Array, Array, Array, Array]]]:
    """Select P0 by validation macro-F1.

    Returns selected P0, validation table and projection cache:
        p0 -> (W_train, R_train, W_val, R_val)
    """
    rows: List[Dict[str, float]] = []
    projection_cache: Dict[int, Tuple[Array, Array, Array, Array]] = {}

    for P0 in p0_grid:
        W_train, R_train, info_train = morph_transform_dataset(X_train, P0, proj_cfg, desc=f"P0={P0} train")
        W_val, R_val, info_val = morph_transform_dataset(X_val, P0, proj_cfg, desc=f"P0={P0} val")
        projection_cache[P0] = (W_train, R_train, W_val, R_val)

        F_train = feature_map(X_train, mode, W_train, R_train, model=model)
        F_val = feature_map(X_val, mode, W_val, R_val, model=model)
        metrics = evaluate_classifier(F_train, y_train, F_val, y_val, model=model)

        row = {
            "P0": P0,
            "mode": mode,
            "model": model,
            **metrics,
            "mean_morph_index_train": float(info_train["morph_index"].mean()),
            "mean_time_train": float(info_train["time_sec"].mean()),
        }
        rows.append(row)

    table = pd.DataFrame(rows).sort_values(["macro_f1", "acc"], ascending=False)
    best_p0 = int(table.iloc[0]["P0"])

    if cache_dir is not None:
        table.to_csv(cache_dir / f"validation_{model}_{mode}.csv", index=False)

    return best_p0, table, projection_cache


def run_main_experiment(
    data_cfg: DatasetConfig,
    noise_cfg: NoiseConfig,
    proj_cfg: ProjectionConfig,
    exp_cfg: ExperimentConfig,
    out_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Run main fixed-noise experiment."""
    out_dir.mkdir(parents=True, exist_ok=True)

    X, X_clean, y = make_dataset(data_cfg, noise_cfg)
    split = split_dataset(X, X_clean, y, exp_cfg)

    X_train, _, y_train, _ = split["train"]
    X_val, _, y_val, _ = split["val"]
    X_test, X_clean_test, y_test, idx_test = split["test"]

    results: List[Dict[str, object]] = []
    aux: Dict[str, object] = {"split": split}

    # Baselines
    for model in ["1NN", "LR"]:
        F_train = feature_map(X_train, "raw", model=model)
        F_test = feature_map(X_test, "raw", model=model)
        metrics = evaluate_classifier(F_train, y_train, F_test, y_test, model=model)
        results.append({
            "regime": "main",
            "method": "baseline",
            "model": model,
            "features": "raw",
            "P0": None,
            **metrics,
        })

    # Morph modes: select P0 separately by validation.
    for model, mode in [("1NN", "waveform"), ("LR", "waveform"), ("LR", "wave_res")]:
        best_p0, val_table, cache = select_p0_by_validation(
            X_train, y_train, X_val, y_val,
            p0_grid=exp_cfg.p0_grid,
            proj_cfg=proj_cfg,
            mode=mode,
            model=model,
            cache_dir=out_dir,
        )

        # Re-project train+val as a larger training set using selected P0.
        X_trainval = np.vstack([X_train, X_val])
        y_trainval = np.concatenate([y_train, y_val])

        W_trainval, R_trainval, info_trainval = morph_transform_dataset(
            X_trainval, best_p0, proj_cfg, desc=f"best P0={best_p0} trainval"
        )
        W_test, R_test, info_test = morph_transform_dataset(
            X_test, best_p0, proj_cfg, desc=f"best P0={best_p0} test"
        )

        F_trainval = feature_map(X_trainval, mode, W_trainval, R_trainval, model=model)
        F_test = feature_map(X_test, mode, W_test, R_test, model=model)
        metrics = evaluate_classifier(F_trainval, y_trainval, F_test, y_test, model=model)

        results.append({
            "regime": "main",
            "method": "morph",
            "model": model,
            "features": mode,
            "P0": best_p0,
            **metrics,
            "mean_morph_index_test": float(info_test["morph_index"].mean()),
            "mean_projection_time_sec": float(info_test["time_sec"].mean()),
        })

        # Save per-sample morphology diagnostics for the most important mode.
        info_test = info_test.copy()
        info_test["y"] = y_test
        info_test["idx"] = idx_test
        info_test["features"] = mode
        info_test["model"] = model
        info_test["P0"] = best_p0
        info_test.to_csv(out_dir / f"morph_diagnostics_test_{model}_{mode}.csv", index=False)

        aux[f"val_{model}_{mode}"] = val_table
        aux[f"test_projection_{model}_{mode}"] = (W_test, R_test, info_test)

    result_df = pd.DataFrame(results)
    result_df.to_csv(out_dir / "main_results.csv", index=False)

    return result_df, aux


def run_noise_grid_experiment(
    data_cfg: DatasetConfig,
    proj_cfg: ProjectionConfig,
    exp_cfg: ExperimentConfig,
    out_dir: Path,
    sigma_grid: Sequence[float] = (0.15, 0.25, 0.35, 0.50),
    p_imp_grid: Sequence[float] = (0.0, 0.01, 0.03),
    fixed_A_imp: float = 3.5,
    fixed_A_drift: float = 0.5,
) -> pd.DataFrame:
    """Run experiments over a noise parameter grid."""
    rows: List[Dict[str, object]] = []

    for sigma in sigma_grid:
        for p_imp in p_imp_grid:
            print(f"\n=== Noise grid: sigma={sigma}, p_imp={p_imp} ===")
            noise_cfg = NoiseConfig(
                sigma=sigma,
                p_imp=p_imp,
                A_imp=fixed_A_imp,
                A_drift=fixed_A_drift,
            )
            subdir = out_dir / f"sigma_{sigma:.2f}_pimp_{p_imp:.2f}"
            subdir.mkdir(parents=True, exist_ok=True)

            result_df, _ = run_main_experiment(
                data_cfg=data_cfg,
                noise_cfg=noise_cfg,
                proj_cfg=proj_cfg,
                exp_cfg=exp_cfg,
                out_dir=subdir,
            )
            for _, row in result_df.iterrows():
                d = row.to_dict()
                d["sigma"] = sigma
                d["p_imp"] = p_imp
                rows.append(d)

    grid_df = pd.DataFrame(rows)
    grid_df.to_csv(out_dir / "noise_grid_results.csv", index=False)

    summary = (
        grid_df
        .groupby(["method", "model", "features"], dropna=False)[["acc", "macro_f1"]]
        .mean()
        .reset_index()
        .sort_values("macro_f1", ascending=False)
    )
    summary.to_csv(out_dir / "noise_grid_summary.csv", index=False)

    return grid_df


# =============================================================================
# Plots
# =============================================================================

def plot_validation_curves(out_dir: Path) -> None:
    """Plot validation macro-F1 as a function of P0 for all saved validation CSVs."""
    csvs = sorted(out_dir.glob("validation_*.csv"))
    if not csvs:
        return

    plt.figure(figsize=(9, 5))
    for csv in csvs:
        df = pd.read_csv(csv).sort_values("P0")
        label = csv.stem.replace("validation_", "")
        plt.plot(df["P0"], df["macro_f1"], marker="o", label=label)

    plt.xlabel(r"$P_0$")
    plt.ylabel("Validation macro-F1")
    plt.title(r"Selection of morphology parameter $P_0$")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "validation_curves_P0.png", dpi=200)
    plt.close()


def plot_morph_index_by_class(out_dir: Path) -> None:
    """Plot M_V(x) distribution by class from diagnostics CSV files."""
    csvs = sorted(out_dir.glob("morph_diagnostics_test_*.csv"))
    for csv in csvs:
        df = pd.read_csv(csv)
        if "morph_index" not in df.columns:
            continue

        plt.figure(figsize=(8, 5))
        labels = sorted(df["y"].unique())
        data = [df.loc[df["y"] == c, "morph_index"].values for c in labels]
        plt.boxplot(data, labels=[str(c) for c in labels])
        plt.xlabel("Class")
        plt.ylabel(r"$M_V(x)=||x-P_Vx||/||x||$")
        plt.title(f"Morphological applicability index: {csv.stem}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / f"{csv.stem}_morph_index_by_class.png", dpi=200)
        plt.close()


def plot_noise_grid(out_dir: Path) -> None:
    """Plot macro-F1 versus sigma for each p_imp and method."""
    csv = out_dir / "noise_grid_results.csv"
    if not csv.exists():
        return

    df = pd.read_csv(csv)
    df["label"] = df["method"].astype(str) + " | " + df["model"].astype(str) + " | " + df["features"].astype(str)

    for p_imp, sub in df.groupby("p_imp"):
        plt.figure(figsize=(10, 6))
        for label, d in sub.groupby("label"):
            d = d.sort_values("sigma")
            plt.plot(d["sigma"], d["macro_f1"], marker="o", label=label)

        plt.xlabel(r"$\sigma$")
        plt.ylabel("Test macro-F1")
        plt.title(rf"Noise stability, $p_{{imp}}={p_imp}$")
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / f"noise_grid_pimp_{p_imp:.2f}.png", dpi=200)
        plt.close()


def plot_example_projection(
    out_dir: Path,
    data_cfg: DatasetConfig,
    noise_cfg: NoiseConfig,
    proj_cfg: ProjectionConfig,
    P0: int = 40,
    class_id: int = 0,
) -> None:
    """Plot clean/noisy/waveform/residual example."""
    rng = np.random.default_rng(data_cfg.random_state + 123)
    clean = generate_clean_signal(class_id, data_cfg.T, rng)
    noisy, _ = add_noise(clean, noise_cfg, rng)
    w, r, info = morph_project(noisy, P0=P0, proj_cfg=proj_cfg)

    t = np.arange(data_cfg.T)
    plt.figure(figsize=(11, 5))
    plt.plot(t, clean, label="clean")
    plt.plot(t, noisy, label="noisy", alpha=0.65)
    plt.plot(t, w, label="waveform")
    plt.xlabel("t")
    plt.ylabel("signal")
    plt.title(f"Morphological projection example, class={class_id}, P0={P0}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "example_clean_noisy_waveform.png", dpi=200)
    plt.close()

    plt.figure(figsize=(11, 4))
    plt.plot(t, r, label="residual")
    plt.xlabel("t")
    plt.ylabel("residual")
    plt.title(rf"Residual, $M_V(x)={info['morph_index']:.3f}$")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "example_residual.png", dpi=200)
    plt.close()


def plot_runtime_scaling(
    out_dir: Path,
    proj_cfg: ProjectionConfig,
    P0: int = 40,
    T_grid: Sequence[int] = (50, 100, 150, 200, 300, 400),
    repeats: int = 3,
) -> pd.DataFrame:
    """Estimate runtime scaling of one projection."""
    rng = np.random.default_rng(123)
    rows = []
    for T in T_grid:
        for rep in range(repeats):
            clean = generate_clean_signal(0, T, rng)
            noisy, _ = add_noise(clean, NoiseConfig(), rng)
            _, _, info = morph_project(noisy, P0=min(P0, max(8, T // 2)), proj_cfg=proj_cfg)
            rows.append({"T": T, "repeat": rep, "time_sec": info["time_sec"]})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "runtime_scaling.csv", index=False)

    summary = df.groupby("T")["time_sec"].agg(["mean", "std"]).reset_index()
    plt.figure(figsize=(8, 5))
    plt.errorbar(summary["T"], summary["mean"], yerr=summary["std"], marker="o", capsize=4)
    plt.xlabel("T")
    plt.ylabel("Projection time, sec")
    plt.title(f"Runtime scaling: method={proj_cfg.method}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "runtime_scaling.png", dpi=200)
    plt.close()

    return df


# =============================================================================
# Report
# =============================================================================

def save_config(
    out_dir: Path,
    data_cfg: DatasetConfig,
    noise_cfg: NoiseConfig,
    proj_cfg: ProjectionConfig,
    exp_cfg: ExperimentConfig,
) -> None:
    cfg = {
        "dataset": asdict(data_cfg),
        "noise": asdict(noise_cfg),
        "projection": asdict(proj_cfg),
        "experiment": asdict(exp_cfg),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def write_markdown_report(out_dir: Path) -> None:
    """Create a compact Markdown report linking generated tables and plots."""
    lines = [
        "# Morphological time-series experiments",
        "",
        "## Main tables",
        "",
        "- `main_results.csv`: fixed-noise main experiment.",
        "- `noise_grid_results.csv`: full noise-grid results, if grid was enabled.",
        "- `noise_grid_summary.csv`: averaged metrics over the noise grid, if grid was enabled.",
        "",
        "## Important plots",
        "",
        "- `validation_curves_P0.png`: validation macro-F1 versus morphology parameter P0.",
        "- `example_clean_noisy_waveform.png`: example of clean/noisy/waveform.",
        "- `example_residual.png`: residual and morphological index.",
        "- `*_morph_index_by_class.png`: applicability index by class.",
        "- `noise_grid_pimp_*.png`: noise stability curves.",
        "- `runtime_scaling.png`: projection runtime scaling.",
        "",
        "## Mathematical interpretation",
        "",
        "The projection P_V is non-expansive, so it does not amplify L2 perturbations.",
        "Waveform-only may lose class-discriminative information because x -> P_V x is not injective.",
        "Waveform+residual preserves the original signal because x = P_V x + (x - P_V x).",
    ]
    (out_dir / "README_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Morphological filtering and classification experiments.")
    parser.add_argument("--out", type=str, default="results", help="Output directory.")
    parser.add_argument("--method", type=str, choices=["qp", "admm"], default="qp", help="Projection method.")
    parser.add_argument("--T", type=int, default=200, help="Time-series length.")
    parser.add_argument("--n-per-class", type=int, default=80, help="Samples per class.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")

    parser.add_argument("--sigma", type=float, default=0.35, help="Gaussian noise level.")
    parser.add_argument("--p-imp", type=float, default=0.02, help="Impulse probability.")
    parser.add_argument("--A-imp", type=float, default=3.5, help="Impulse amplitude.")
    parser.add_argument("--A-drift", type=float, default=0.5, help="Drift amplitude.")

    parser.add_argument("--p0-grid", type=str, default="28,32,36,40,44,48,52,56,64", help="Comma-separated P0 grid.")

    parser.add_argument("--max-iter", type=int, default=1000, help="Max iterations for projection solver.")
    parser.add_argument("--tol", type=float, default=1e-7, help="QP tolerance.")
    parser.add_argument("--admm-rho", type=float, default=10.0, help="ADMM rho parameter.")

    parser.add_argument("--run-grid", action="store_true", help="Run noise-grid experiment.")
    parser.add_argument("--runtime", action="store_true", help="Run runtime scaling experiment.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    p0_grid = tuple(int(x.strip()) for x in args.p0_grid.split(",") if x.strip())

    data_cfg = DatasetConfig(
        T=args.T,
        n_per_class=args.n_per_class,
        random_state=args.seed,
    )
    noise_cfg = NoiseConfig(
        sigma=args.sigma,
        p_imp=args.p_imp,
        A_imp=args.A_imp,
        A_drift=args.A_drift,
    )
    proj_cfg = ProjectionConfig(
        method=args.method,
        max_iter=args.max_iter,
        tol=args.tol,
        admm_rho=args.admm_rho,
    )
    exp_cfg = ExperimentConfig(
        p0_grid=p0_grid,
        random_state=args.seed,
    )

    save_config(out_dir, data_cfg, noise_cfg, proj_cfg, exp_cfg)

    print("Running main experiment...")
    main_results, _ = run_main_experiment(data_cfg, noise_cfg, proj_cfg, exp_cfg, out_dir)
    print("\nMain results:")
    print(main_results.to_string(index=False))

    print("\nCreating plots...")
    plot_validation_curves(out_dir)
    plot_morph_index_by_class(out_dir)
    plot_example_projection(out_dir, data_cfg, noise_cfg, proj_cfg, P0=40, class_id=0)

    if args.run_grid:
        print("\nRunning noise-grid experiment...")
        grid_df = run_noise_grid_experiment(data_cfg, proj_cfg, exp_cfg, out_dir)
        print("\nNoise-grid summary:")
        summary = (
            grid_df
            .groupby(["method", "model", "features"], dropna=False)[["acc", "macro_f1"]]
            .mean()
            .reset_index()
            .sort_values("macro_f1", ascending=False)
        )
        print(summary.to_string(index=False))
        plot_noise_grid(out_dir)

    if args.runtime:
        print("\nRunning runtime scaling experiment...")
        plot_runtime_scaling(out_dir, proj_cfg)

    write_markdown_report(out_dir)
    print(f"\nDone. Results saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
