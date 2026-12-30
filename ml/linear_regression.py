"""Ordinary least squares with an optional L2 penalty."""
from __future__ import annotations


class LinearRegression:
    """Fit y = intercept + X . coef by solving the normal equations."""

    def __init__(self, fit_intercept: bool = True, l2: float = 0.0):
        self.fit_intercept = fit_intercept
        self.l2 = l2
        self.coef_: list[float] = []
        self.intercept_: float = 0.0

    def fit(self, X, y):
        if len(X) != len(y) or not X:
            raise ValueError("X and y must be non-empty and have the same length")
        design = [[1.0, *row] for row in X] if self.fit_intercept else [list(row) for row in X]
        d = len(design[0])
        a = [[0.0] * d for _ in range(d)]
        b = [0.0] * d
        for row, target in zip(design, y):
            for i in range(d):
                b[i] += row[i] * target
                for j in range(d):
                    a[i][j] += row[i] * row[j]
        for j in range(d):
            if self.l2 and not (self.fit_intercept and j == 0):
                a[j][j] += self.l2
        w = _solve(a, b)
        if self.fit_intercept:
            self.intercept_, self.coef_ = w[0], w[1:]
        else:
            self.intercept_, self.coef_ = 0.0, w
        return self

    def predict(self, X):
        if not self.coef_:
            raise ValueError("Model is not fitted yet")
        return [
            self.intercept_ + sum(w * x for w, x in zip(self.coef_, row))
            for row in X
        ]


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a * x = b with Gaussian elimination and partial pivoting."""
    n = len(b)
    m = [list(row) + [rhs] for row, rhs in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix: add an L2 penalty or more data")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            if factor:
                for c in range(col, n + 1):
                    m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x
