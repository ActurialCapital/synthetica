import numpy as np
import pandas as pd


def _is_positive_definite(symmetric_matrix: np.array) -> bool:
    """Returns true when input is positive-definite, via Cholesky"""
    try:
        _ = np.linalg.cholesky(symmetric_matrix)
        return True

    except np.linalg.LinAlgError:
        return False


def nearest_positive_definite(matrix: np.array) -> np.ndarray:
    """Find the nearest positive-definite matrix to input.

    A Python/Numpy port of John D'Errico's `nearestSPD` MATLAB code [1], 
    which credits [2]:
        * [1] [Matlab](https://www.mathworks.com/matlabcentral/fileexchange/42885-nearestspd)
        * [2] N.J. Higham, "Computing a nearest symmetric positive semidefinite
        matrix" (1988): [Source](https://doi.org/10.1016/0024-3795(88)90223-6)

    Notes
    -----
        Other sources:
        * [Stackoverflow](https://stackoverflow.com/.../python-convert-matrix-to-positive-semi-definite)
        * [Gist](https://gist.github.com/fasiha/fdb5cec2054e6f1c6ae35476045a0bbd)

    Parameters
    ----------
    matrix : np.array
        The input matrix.

    Returns
    -------
    np.ndarray
        The nearest positive-definite matrix.
    """
    # Computes the symmetric component of a covariance matrix.
    # It does this by adding the covariance matrix with its transpose and
    # dividing the result by 2, which produces a new matrix that is symmetric
    # about its main diagonal. This operation ensures that the resulting matrix
    # can be used in further mathematical operations that require a symmetric
    # matrix.
    symmetric_matrix = (matrix + matrix.T) / 2
    # Performs a Singular Value Decomposition (SVD) on a symmetric matrix.
    # Decomposes a matrix into three matrices: left singular vectors, singular
    # values, and right singular vectors.
    # Returns principal components and their corresponding variances
    _, variance, eigenvectors = np.linalg.svd(symmetric_matrix)
    # Computes the covariance matrix of the data in a new coordinate system
    # defined by the eigenvectors of the original covariance matrix
    transformed_matrix = np.dot(
        eigenvectors.T, np.dot(np.diag(variance), eigenvectors))
    # Symmetric matrix that blends the original symmetric matrix of the data
    # with the covariance matrix of the data in the transformed coordinate
    # system
    weighted_matrix = (symmetric_matrix + transformed_matrix) / 2
    weighted_symetric_matrix = (weighted_matrix + weighted_matrix.T) / 2
    if _is_positive_definite(weighted_symetric_matrix):
        return weighted_symetric_matrix
    # The above is different from [1]. It appears that MATLAB's `chol` Cholesky
    # decomposition will accept matrixes with exactly 0-eigenvalue, whereas
    # Numpy's will not. So where [1] uses `eps(mineig)` (where `eps` is Matlab
    # for `np.spacing`), we use the above definition. CAVEAT: our `spacing`
    # will be much larger than [1]'s `eps(min_eigenvalues)`, since
    # `min_eigenvalues` is usually on the order of 1e-16, and `eps(1e-16)` is
    # on the order of 1e-34, whereas `spacing` will, for Gaussian random matrixes
    # of small dimension, be on other order of 1e-16. In practice, both ways
    # converge, as the unit test below suggests.
    spacing = np.spacing(np.linalg.norm(matrix))
    # Process known as "shrinking" a matrix towards the identity matrix to
    # ensure that it is positive definite
    identity_matrix = np.eye(matrix.shape[0])
    k = 1  # shrinkage parameter
    # Loop until the weighted symmetric matrix is positive definite, which is
    # determined by the is_positive_definite() function. This function likely
    # checks that all eigenvalues of the matrix are positive.
    while not _is_positive_definite(weighted_symetric_matrix):
        # Find the minimum eigenvalue of the matrix using linalg.eigvals().
        # The np.real() function is used to discard any imaginary components
        # that may be returned due to numerical errors.
        min_eigenvalues = np.min(
            np.real(np.linalg.eigvals(weighted_symetric_matrix)))
        # Shrink the matrix towards the identity matrix by adding a multiple of
        # the identity matrix to the matrix. The multiple is calculated using a
        # formula involving the minimum eigenvalue, the shrinkage parameter k,
        # and a constant spacing.
        weighted_symetric_matrix += identity_matrix * \
            (- min_eigenvalues * k**2 + spacing)
        k += 1  # Increment the shrinkage parameter k.
    return weighted_symetric_matrix


def cointegrate(legs, halflife, weights=None, level=None, fixed=()):
    """
    Price paths made cointegrated: each spread, a weighted sum of their log
    prices, reverts to its level with a known half-life. The price models'
    `transform(cointegrate=...)` uses it; it works on any price table.

    Spread k is s_k = weights[k] . log P. Each step, the legs close the share
    1 - phi_k of the spread's gap to its level at the step before,
    phi_k = 2^(-1 / halflife_k), so exactly

    s_{k,t} - level_{k,t-1} = phi_k (s_{k,t-1} - level_{k,t-1}) + e_{k,t}

    where e_{k,t} is the spread's own shock in the input. The correction at t
    uses the spreads and the level up to t - 1 only: each leg's return changes
    by a term known one step ahead, so there is no look-ahead, and the legs'
    shocks, and their copula, stay as they were. The legs not in `fixed` share
    each correction in the smallest way that moves only its own spread
    (loadings A = W'(WW')^-1 over the free legs, so W A = I). With the default
    weights (every leg against the first) and one half-life, the legs share
    one trend and every pair of legs reverts with that half-life. When a
    spread's shocks have a mean d per step, it reverts to level + d / (1 - phi)
    instead of level.

    Parameters
    ----------
    legs : pd.DataFrame
        Two or more price paths, one column each.
    halflife : float or np.ndarray
        Each spread's half-life, in steps: one value, one per spread, one per
        row (a break: 20, then np.inf), or one per row and spread. np.inf
        leaves the legs unchanged.
    weights : array-like, optional
        One row per spread, one column per leg: the weights on the log prices
        ([1, -0.7] is a pair with a hedge ratio of 0.7). Default: every leg
        against the first.
    level : float or np.ndarray, optional
        The level each spread reverts to: one value, one per spread, one per
        row (a moving level, such as a random walk), or one per row and
        spread. Default: each spread's value just before its first finite
        half-life.
    fixed : list of int, optional
        Legs that never move, such as a market index or an ETF.

    Returns
    -------
    tuple of pd.DataFrame
        The legs, made cointegrated (the first row unchanged), and the spreads
        behind each row.
    """
    prices = legs.to_numpy(dtype=float)
    if prices.ndim != 2 or prices.shape[1] < 2:
        raise ValueError("cointegrate needs two or more paths.")
    if not (np.isfinite(prices) & (prices > 0)).all():
        raise ValueError("cointegrate needs finite, positive prices: a price of 0 or infinity has no log.")
    logs = np.log(prices)
    n = logs.shape[1]
    # Default: every leg against the first, so the legs share one trend
    w = (
        np.eye(n)[0] - np.eye(n)[1:] if weights is None
        else np.atleast_2d(np.asarray(weights, dtype=float))
    )
    free = np.ones(n, dtype=bool)
    free[list(fixed)] = False
    if w.shape[1] != n or np.linalg.matrix_rank(w[:, free]) < len(w):
        raise ValueError(
            "weights need one column per path, and spreads that are not "
            "combinations of each other, each with a path that is not fixed."
        )

    def per_row(x, name):
        # One value, one per spread, one per row, or one per row and spread
        x = np.asarray(x, dtype=float)
        if x.ndim == 1 and len(x) == len(logs) == len(w) > 1:
            raise ValueError(
                f"{name} is ambiguous with as many rows as spreads: pass shape "
                "(rows, 1) for one value per row, or (1, spreads) for one per spread."
            )
        x = x[:, None] if x.ndim == 1 and len(x) == len(logs) else x
        return np.broadcast_to(x, (len(logs), len(w)))

    h = per_row(halflife, "The half-life")
    if not (h > 0).all():  # NaN fails too
        raise ValueError("cointegrate (the half-life) must be > 0, or np.inf for no pull.")

    # The smallest correction over the free legs that moves only its own
    # spread: loadings a with w @ a = I
    a = np.zeros((n, len(w)))
    a[free] = w[:, free].T @ np.linalg.inv(w[:, free] @ w[:, free].T)
    raw = logs @ w.T  # the spreads before any correction
    if level is None:
        # Each spread's value just before its first pull, so an edge that
        # starts late does not first pull back to where the spread began
        level = raw[np.argmax(np.isfinite(h[1:]), axis=0), np.arange(len(w))]
    level = per_row(level, "level")
    if not np.isfinite(level).all():
        raise ValueError("level must be finite.")
    phi = 2.0 ** (-1.0 / h)  # inf gives 1: no pull
    pulled = np.zeros_like(raw)  # each spread's correction so far
    # ponytail: a Python loop; phi may change per row, so no lfilter
    for t in range(1, len(raw)):
        pulled[t] = pulled[t-1] + (1 - phi[t]) * (raw[t-1] - pulled[t-1] - level[t-1])
    spreads = pd.DataFrame(
        raw - pulled, index=legs.index, columns=[f'spread_{k + 1}' for k in range(len(w))]
    )
    return legs * np.exp(-pulled @ a.T), spreads
