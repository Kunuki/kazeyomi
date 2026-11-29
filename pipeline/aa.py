"""Fast archetypal analysis (Cutler & Breiman) with vectorised projected gradient.

Model: X ≈ A Z with Z = B X, rows of A (n x k) and B (k x n) on the probability simplex. Archetypes Z are convex
combinations of real characters; each character is a convex mixture of archetypes (A). Alternating projected
gradient with per-block Lipschitz step sizes; furthest-sum initialisation (PCHA) for reproducibility.
`transform(Xn)` solves the A-step only, against fixed archetypes, so new characters never change the space.
"""
from __future__ import annotations

import numpy as np


def project_simplex_rows(V: np.ndarray) -> np.ndarray:
    """Euclidean projection of each row of V onto the probability simplex (Duchi et al. 2008), vectorised."""
    n, k = V.shape
    U = -np.sort(-V, axis=1)
    css = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, k + 1)
    cond = U - css / ind > 0
    rho = cond.sum(1)  # number of positive entries (>=1)
    theta = css[np.arange(n), rho - 1] / rho
    return np.maximum(V - theta[:, None], 0.0)


def furthest_sum(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """PCHA furthest-sum initialisation: indices of k mutually distant points."""
    n = X.shape[0]
    sq = (X**2).sum(1)
    idx = [int(rng.integers(n))]
    dist = np.zeros(n)
    for _ in range(k - 1):
        d = np.sqrt(np.maximum(sq + sq[idx[-1]] - 2 * X @ X[idx[-1]], 0))
        dist += d
        dist[idx] = -np.inf
        idx.append(int(np.argmax(dist)))
    return np.array(idx)


def _solve_A(X: np.ndarray, Z: np.ndarray, A0: np.ndarray, iters: int) -> np.ndarray:
    """Minimise ||X - A Z||^2 over row-stochastic A with fixed Z (accelerated projected gradient)."""
    ZZt = Z @ Z.T
    L = np.linalg.eigvalsh(ZZt).max() + 1e-9
    XZt = X @ Z.T
    A = A0.copy()
    Y = A.copy()
    t = 1.0
    for _ in range(iters):
        G = Y @ ZZt - XZt
        A_new = project_simplex_rows(Y - G / L)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        Y = A_new + ((t - 1) / t_new) * (A_new - A)
        A, t = A_new, t_new
    return A


class FastAA:
    def __init__(self, n_archetypes: int, max_iter: int = 200, inner: int = 10, tol: float = 1e-5, random_state: int = 0, n_init: int = 1):
        self.k = n_archetypes
        self.max_iter = max_iter
        self.inner = inner
        self.tol = tol
        self.seed = random_state
        self.n_init = n_init
        self.archetypes_: np.ndarray | None = None
        self.B_: np.ndarray | None = None
        self.alphas_: np.ndarray | None = None
        self.loss_: float = np.inf
        self.history_: list[float] = []

    def _fit_once(self, X: np.ndarray, seed: int):
        n, d = X.shape
        rng = np.random.default_rng(seed)
        k = self.k
        init = furthest_sum(X, k, rng)
        B = np.zeros((k, n))
        B[np.arange(k), init] = 1.0
        Z = B @ X
        A = project_simplex_rows(rng.random((n, k)))
        A = _solve_A(X, Z, A, 30)
        sst = (X**2).sum()
        hist = []
        prev = np.inf
        mu_B = 1.0  # adaptive step for the B-step (PCHA-style: grow on success, shrink on failure)
        for it in range(self.max_iter):
            # A-step
            A = _solve_A(X, Z, A, self.inner)
            # B-step: minimise ||X - A B X||^2 over row-stochastic B, projected gradient with line search
            cur = float(((X - A @ (B @ X)) ** 2).sum())
            for _ in range(self.inner):
                R = A @ (B @ X) - X  # n x d
                G = (A.T @ R) @ X.T  # k x n
                gn = (G**2).sum() + 1e-12
                for _try in range(12):
                    B_new = project_simplex_rows(B - mu_B * G / np.sqrt(gn) * np.sqrt(B.shape[1]) / 100.0)
                    new = float(((X - A @ (B_new @ X)) ** 2).sum())
                    if new < cur:
                        B, cur = B_new, new
                        mu_B *= 1.3
                        break
                    mu_B /= 2
            Z = B @ X
            loss = float(((X - A @ Z) ** 2).sum() / sst)
            hist.append(loss)
            if prev - loss < self.tol * max(prev, 1e-12):
                break
            prev = loss
        return A, B, Z, loss, hist

    def fit(self, X: np.ndarray) -> "FastAA":
        X = np.ascontiguousarray(X, dtype=np.float64)
        best = None
        for i in range(self.n_init):
            A, B, Z, loss, hist = self._fit_once(X, self.seed + i)
            if best is None or loss < best[3]:
                best = (A, B, Z, loss, hist)
        self.alphas_, self.B_, self.archetypes_, self.loss_, self.history_ = best
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).alphas_

    def transform(self, Xn: np.ndarray, iters: int = 200) -> np.ndarray:
        Xn = np.ascontiguousarray(Xn, dtype=np.float64)
        A0 = np.full((Xn.shape[0], self.k), 1.0 / self.k)
        return _solve_A(Xn, self.archetypes_, A0, iters)

    def residual(self, Xn: np.ndarray, A: np.ndarray | None = None) -> np.ndarray:
        """Per-row relative reconstruction error: how far outside the archetype hull a character sits (novelty)."""
        A = self.transform(Xn) if A is None else A
        R = Xn - A @ self.archetypes_
        return np.sqrt((R**2).sum(1) / ((Xn**2).sum(1) + 1e-12))
