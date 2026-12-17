"""Reproduce the adaptive morphology experiments with NumPy, SciPy and Matplotlib."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter
import tracemalloc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import detrend

from adaptive_projection import CurvatureProjector, shape_statistic


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def draw_clean(projector, nominal, shift, rng):
    offsets = (rng.choice([-shift, shift], len(nominal)) if shift else np.zeros(len(nominal), dtype=int))
    knots = tuple(np.array(nominal) + offsets)
    t = np.arange(projector.length)
    phase = np.interp(t, [0, *knots, t[-1]], [-np.pi / 2, 0, np.pi, 2*np.pi, 3*np.pi])
    initial = -np.sin(phase)
    fit = projector.project(initial, knots).fit
    sign = projector.signs(knots)
    curvature = sign * np.maximum(sign * (projector.diff @ fit), 0.003)
    clean = projector.integrate(curvature)
    return clean / clean.std(), knots


def synthetic(out, rng, trials):
    projector = CurvatureProjector(48)
    nominal = (10, 23, 36)
    shifts = (0, 1, 2)
    noises = (0.03, 0.15, 0.45, 0.8)
    rows, stability, diagnostics = [], [], []
    example = None
    for shift in shifts:
        for sigma in noises:
            for trial in range(trials):
                clean, knots = draw_clean(projector, nominal, shift, rng)
                x = clean + rng.normal(0, sigma, clean.size)
                search = projector.search(x, nominal, 2)
                for method, grid, fit in [
                    ("fixed", nominal, projector.project(x, nominal).fit),
                    ("adaptive", search.knots, search.projection.fit),
                    ("oracle", knots, projector.project(x, knots).fit),
                ]:
                    rows.append(dict(shift=shift, sigma=sigma, trial=trial,
                                     method=method, rmse=rmse(clean, fit),
                                     knot_mae=float(np.mean(np.abs(np.array(knots)-grid))),
                                     exact_knots=int(tuple(grid) == knots)))
                direction = rng.normal(size=x.size)
                direction /= np.linalg.norm(direction)
                for regime, epsilon in [
                    ("below_bound", max(0., search.gap_lower) / 4),
                    ("noise_scale", sigma),
                ]:
                    if epsilon == 0:
                        continue
                    perturbed = projector.search(x + epsilon * direction, nominal, 2)
                    stability.append(dict(shift=shift, sigma=sigma, trial=trial, regime=regime,
                                          gap_lower=search.gap_lower, epsilon=epsilon,
                                          certified=int(2*epsilon < search.gap_lower),
                                          same_knots=int(search.knots == perturbed.knots)))
                if shift == 2 and sigma == 0.15 and trial == 0:
                    example = (clean, x, search.projection.fit, knots, search.knots)
    for trial in range(trials * 4):
        clean, _ = draw_clean(projector, nominal, 2, rng)
        noise = rng.normal(0, 0.15, clean.size)
        t = np.arange(clean.size)
        for group, x in [
            ("matched", clean + noise),
            ("mismatched", np.sin(2*np.pi*t/7) + noise),
            ("near_constant_noise", 10 + 1e-4*noise),
            ("constant", np.full(clean.size, 10.)),
        ]:
            fit = projector.search(x, nominal, 2).projection.fit
            diagnostics.append(dict(group=group, trial=trial, statistic=shape_statistic(x, fit),
                                    projected_rms=rmse(fit, x.mean())))
    save_rows(out / "synthetic.csv", rows)
    save_rows(out / "stability.csv", stability)
    save_rows(out / "shape_statistic.csv", diagnostics)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    selection = {(shift, sigma, method): [r for r in rows if
                 (r["shift"], r["sigma"], r["method"]) == (shift, sigma, method)]
                 for shift in shifts for sigma in noises for method in ("fixed", "adaptive", "oracle")}
    for ax, metric in zip(axes[:2], ("rmse", "knot_mae")):
        matrix = np.array([[np.mean([r[metric] for r in selection[shift, sigma, "fixed"]]) -
                            np.mean([r[metric] for r in selection[shift, sigma, "adaptive"]])
                            for sigma in noises] for shift in shifts])
        scale = np.max(np.abs(matrix)) or 1
        im = ax.imshow(matrix, cmap="RdBu", vmin=-scale, vmax=scale, aspect="auto")
        ax.set(xticks=range(len(noises)), xticklabels=noises, yticks=range(len(shifts)),
               yticklabels=shifts, xlabel="Noise sigma", ylabel="Knot displacement",
               title="Fixed − adaptive " + metric)
        fig.colorbar(im, ax=ax)
    for method in ("fixed", "adaptive", "oracle"):
        axes[2].plot(noises, [np.mean([r["rmse"] for r in selection[2, sigma, method]])
                              for sigma in noises], "o-", label=method)
    axes[2].set(xlabel="Noise sigma", ylabel="RMSE", title="Displacement of 2 samples")
    axes[2].legend()
    fig.savefig(out / "synthetic.png", dpi=170)
    plt.close(fig)

    clean, x, fit, knots, picked = example
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for values, label in [(x, "observed"), (clean, "clean"), (fit, "adaptive")]:
        ax.plot(values, label=label)
    for grid, color, label in [(knots, "k", "true knots"), (picked, "tab:red", "estimated knots")]:
        for index, knot in enumerate(grid):
            ax.axvline(knot, color=color, linestyle="--", alpha=0.5,
                       label=label if index == 0 else None)
    ax.legend(ncol=3)
    fig.savefig(out / "example.png", dpi=170)
    plt.close(fig)


def benchmark(out, rng):
    rows = []
    tol = 1e-5
    for length in (32, 64, 96, 128):
        projector = CurvatureProjector(length)
        nominal = tuple(length * j // 4 for j in (1, 2, 3))
        clean, _ = draw_clean(projector, nominal, 1, rng)
        x = clean + rng.normal(0, 0.2, length)
        for radius in (0, 1, 2):
            reference = projector.search(x, nominal, radius).projection.distance
            for method, reuse in [("qp", False), ("admm", False), ("admm", True)]:
                elapsed = []
                for _ in range(2):
                    start = perf_counter()
                    result = projector.search(x, nominal, radius, method=method, tol=tol, reuse=reuse)
                    elapsed.append(perf_counter() - start)
                # Record traced Python/NumPy allocations separately from wall time.
                tracemalloc.start()
                measured = CurvatureProjector(length).search(
                    x, nominal, radius, method=method, tol=tol, reuse=reuse)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                p = measured.projection
                rows.append(dict(length=length, radius=radius, candidates=result.candidates,
                                 method=method, warm_start=int(reuse), seconds=median(elapsed),
                                 traced_peak_bytes=peak, violation=p.violation,
                                 distance_error=abs(p.distance-reference),
                                 distance_bound_width=max(0., p.upper-p.lower),
                                 shared_feasibility_tol=tol,
                                 within_shared_tol=int(p.violation <= tol and abs(p.distance-reference) <= tol)))
    save_rows(out / "benchmark.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for method, warm in [("qp", 0), ("admm", 0), ("admm", 1)]:
        data = [r for r in rows if (r["radius"], r["method"], r["warm_start"]) == (2, method, warm)]
        label = "QP" if method == "qp" else ("ADMM warm" if warm else "ADMM cold")
        for ax, metric in zip(axes, ("seconds", "traced_peak_bytes")):
            ax.loglog([r["length"] for r in data], [r[metric] for r in data], "o-", label=label)
    axes[0].set(xlabel="Series length", ylabel="Search time, s")
    axes[1].set(xlabel="Series length", ylabel="Peak traced allocations, bytes")
    axes[0].legend()
    fig.savefig(out / "benchmark.png", dpi=170)
    plt.close(fig)


def lag_correlation(values, lag):
    return float(np.corrcoef(values[:-lag], values[lag:])[0, 1])


def co2(out, data_path):
    data = np.genfromtxt(data_path, delimiter=",", names=True)
    time = data["year"].astype(int)*12 + data["month"].astype(int) - 1
    rows, fits = [], []
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), layout="constrained")
    for year, ax in zip((2015, 2017, 2019), axes):
        keep = (time >= year*12+2) & (time < year*12+26)
        y = data["average_ppm"][keep]
        if len(y) != 24 or not np.all(np.diff(time[keep]) == 1) or np.any(data["stdev"][keep] < 0):
            raise ValueError(f"{year} window has missing or interpolated readings.")
        x = detrend(y)
        trend = y-x
        projector = CurvatureProjector(len(x))
        nominal = (5, 11, 17)
        ax.plot(x, "o-", color="0.55", label="Detrended observations")
        for method, knots, p in [
            ("fixed", nominal, projector.project(x, nominal, -1)),
            ("adaptive", (result := projector.search(x, nominal, 1, -1)).knots, result.projection),
        ]:
            r = x-p.fit
            rows.append(dict(start_year=year, method=method, knots_month_index=" ".join(map(str, knots)),
                             half_cycle_months=" ".join(map(str, np.diff(knots))),
                             full_cycle_months=knots[-1]-knots[0], residual_rms=rmse(x, p.fit),
                             residual_acf_1=lag_correlation(r, 1), residual_acf_12=lag_correlation(r, 12),
                             statistic=shape_statistic(x, p.fit)))
            ax.plot(p.fit, label=method)
            for i, index in enumerate(time[keep]):
                fits.append(dict(year=index//12, month=index%12+1, method=method, observed_ppm=y[i],
                                 trend_ppm=trend[i], seasonal_ppm=p.fit[i], residual_ppm=r[i]))
        for knot in result.knots:
            ax.axvline(knot, color="tab:red", linestyle=":", alpha=0.4)
        ax.set(title=f"Mauna Loa, Mar {year} – Feb {year+2}", ylabel="CO₂, ppm",
               xlabel="Month index from March")
    axes[0].legend(ncol=3)
    fig.savefig(out / "co2.png", dpi=170)
    plt.close(fig)
    save_rows(out / "co2_summary.csv", rows)
    save_rows(out / "co2_decomposition.csv", fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("adaptive_results"))
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("noaa_mlo_monthly_2015_2021.csv"))
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    random_streams = np.random.SeedSequence(args.seed).spawn(2)
    synthetic(args.out, np.random.default_rng(random_streams[0]), args.trials)
    co2(args.out, args.data)
    if not args.skip_benchmark:
        benchmark(args.out, np.random.default_rng(random_streams[1]))


if __name__ == "__main__":
    main()
