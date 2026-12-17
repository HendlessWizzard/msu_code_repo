"""Euclidean projection onto discrete alternating-curvature cones."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from scipy.sparse import diags, eye
from scipy.sparse.linalg import factorized


@dataclass
class Projection:
    fit: np.ndarray
    curvature: np.ndarray
    dual: np.ndarray
    distance: float
    lower: float
    upper: float
    violation: float
    iterations: int


@dataclass
class SearchResult:
    knots: tuple[int, ...]
    projection: Projection
    gap_lower: float
    candidates: int


class CurvatureProjector:
    def __init__(self, length):
        if length < 3:
            raise ValueError("At least three samples are required.")
        self.length = length
        m = length - 2
        self.diff = diags([1., -2., 1.], [0, 1, 2], shape=(m, length), format="csr")
        self.rho = 12.
        self._factor = None
        self._chol = None

    def signs(self, knots, start_sign=1):
        if start_sign not in (-1, 1) or tuple(sorted(set(knots))) != tuple(knots):
            raise ValueError("Expected strictly ordered knots and a start sign of ±1.")
        if any(k < 2 or k > self.length - 2 or int(k) != k for k in knots):
            raise ValueError("A knot must leave curvature samples on both sides.")
        # A knot is the first second-difference center with the new sign.
        groups = np.searchsorted(knots, np.arange(1, self.length - 1), side="right")
        return start_sign * np.where(groups % 2, -1., 1.)

    def integrate(self, curvature):
        """Invert second differences with the affine component set to zero."""
        values = np.r_[0., 0., np.cumsum(np.cumsum(curvature))]
        grid = np.arange(self.length) - (self.length - 1) / 2
        return values - values.mean() - grid * (grid @ values) / (grid @ grid)

    def project(self, x, knots, start_sign=1, method="qp", tol=1e-5, warm=None):
        x = np.asarray(x, dtype=float)
        if x.shape != (self.length,) or not np.isfinite(x).all() or tol <= 0:
            raise ValueError("Expected a finite series of the configured length and positive tolerance.")
        sign = self.signs(knots, start_sign)
        dx = self.diff @ x
        if method == "qp":
            if self._chol is None:
                self._chol = cholesky((self.diff @ self.diff.T).toarray(), lower=True)
            rhs = -solve_triangular(self._chol, dx, lower=True)
            lam, _ = nnls(self._chol.T * sign, rhs)
            fit = x + self.diff.T @ (sign * lam)
            z = self.diff @ fit
            u = -sign * lam / self.rho
            iterations = 1  # one NNLS call
        elif method == "admm":
            if self._factor is None:
                system = eye(self.length, format="csc") + self.rho * (self.diff.T @ self.diff)
                self._factor = factorized(system.tocsc())
            z = self._clip(dx if warm is None else warm.curvature, sign)
            u = np.zeros_like(z) if warm is None else -sign * np.maximum(-sign * warm.dual, 0)
            for iterations in range(1, 20_001):
                fit = self._factor(x + self.rho * self._adjoint(z - u))
                curvature = fit[:-2] - 2*fit[1:-1] + fit[2:]
                z_new = self._clip(curvature + u, sign)
                u += curvature - z_new
                primal = np.max(np.abs(curvature - z_new))
                dual = self.rho * np.max(np.abs(self._adjoint(z_new - z)))
                z = z_new
                if max(primal, dual) <= tol:
                    break
            else:
                raise RuntimeError(f"ADMM failed to converge for knots {knots}.")
            lam = self.rho * np.maximum(-sign * u, 0)
        else:
            raise ValueError(f"Unknown projection method: {method}")

        curvature = self.diff @ fit
        correction = self._clip(curvature, sign) - curvature
        # The repaired vector is feasible in exact arithmetic. The dual
        # iterate gives an independent lower bound on squared distance / 2.
        feasible = fit + self.integrate(correction)
        normal = self.diff.T @ (sign * lam)
        dual_objective = -(sign * lam) @ dx - 0.5 * (normal @ normal)
        return Projection(
            fit, z, u, float(np.linalg.norm(x - fit)),
            float(np.sqrt(max(0., 2 * dual_objective))),
            float(np.linalg.norm(x - feasible)),
            float(np.max(np.abs(correction))), iterations,
        )

    def _adjoint(self, values):
        result = np.zeros(self.length)
        result[:-2] = values
        result[1:-1] -= 2 * values
        result[2:] += values
        return result

    @staticmethod
    def _clip(values, sign):
        return sign * np.maximum(sign * values, 0.)

    def search(self, x, nominal, radius, start_sign=1, method="qp", tol=1e-5, reuse=True):
        self.signs(nominal, start_sign)
        if radius < 0:
            raise ValueError("Search radius must be nonnegative.")
        windows = [range(max(2, k - radius), min(self.length - 2, k + radius) + 1)
                   for k in nominal]
        best = None
        best_key = (float("inf"),)
        competing_lower = float("inf")
        count = 0
        previous = None
        for knots in product(*windows):
            if tuple(sorted(set(knots))) != knots:
                continue
            current = self.project(x, knots, start_sign, method, tol, previous if reuse else None)
            key = (current.distance, sum(abs(k - n) for k, n in zip(knots, nominal)), knots)
            count += 1
            if key < best_key:
                if best is not None:
                    competing_lower = min(competing_lower, best.lower)
                best, best_key = current, key
            else:
                competing_lower = min(competing_lower, current.lower)
            previous = current
        return SearchResult(best_key[2], best, competing_lower - best.upper, count)


def shape_statistic(x, fit, relative_tol=1e-10):
    """Return equation (14) of Demin and Chulichkov, or NaN if undefined."""
    x = np.asarray(x, dtype=float)
    centered = x - x.mean()
    residual = x - fit
    projected = fit - x.mean()
    energy = projected @ projected
    if energy <= relative_tol * (centered @ centered):
        return float("nan")
    return float((residual @ residual) / energy)
