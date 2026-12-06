from abc import ABC, abstractmethod
from typing import Iterable, Optional
from functools import cached_property
import numpy as np
import pandas as pd
from scipy.stats import norm
from datetime import datetime
from . import stats
from .decorators import callback
from .stats import nearest_positive_definite


# One random stream per ingredient (`_rng`), so one seed gives the same ingredient in
# every model: Bates(seed=1) is Heston(seed=1)'s path with Merton(seed=1)'s jumps. OWN
# is a model's own draws, REGIME_SEEDS the seeds of Regimes' models, BAR_JUMPS the bars
# around a session jump. Never renumber: seeds would stop reproducing.
NOISE, OWN, COPULA, CYCLE, JUMPS, BARS, CHAIN, REGIME_SEEDS, BAR_JUMPS = range(9)


class BaseSynthetic(ABC):
    """
    A base class for synthetic data generation methods.

    This mixin class provides methods for synthetic data generation using 
    Cholesky decomposition and other related calculations.

    Attributes
    ----------
    length : int | pd.DatetimeIndex
        The length of the time series or a pandas DatetimeIndex.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    mean : float, optional
        Mean (“centre”) of the distribution. Defaults to 0.
    delta : float, optional
        The time step size (e.g., 1/252 for daily data). Default is 1/252.
    sigma : float, optional
        The volatility of the stochastic processes. Default is 0.125.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.

    """

    def __init__(
        self,
        length: Optional[int | pd.DatetimeIndex] = 252,
        num_paths: Optional[int] = 1,
        mean: Optional[float] = 0,
        delta: Optional[float] = 1/252,
        sigma: Optional[float] = 0.125,
        freq: Optional[str] = 'D',
        seed: Optional[int] = None
    ):
        # Generic
        self._length = length
        self._freq = freq
        self._num_paths = num_paths
        self._seed = seed

        # White noise params
        self._mean = mean
        self._delta = delta
        self._sigma = sigma

    def __repr__(self):
        return f'{self.__class__.__name__}'

    @property
    def freq(self) -> str:
        return self._freq

    @property
    def index(self) -> pd.DatetimeIndex:
        if isinstance(self._length, pd.DatetimeIndex):
            return self._length
        else:
            # `length` dates at `freq`, the last one today (or the last before it)
            return pd.date_range(end=datetime.now().date(), periods=self._length, freq=self.freq)

    @property
    def length(self) -> int:
        return len(self.index)

    @property
    def num_paths(self) -> int:
        return self._num_paths

    @abstractmethod
    def transform(self, *args, **kwargs) -> pd.Series | pd.DataFrame:
        pass

    @cached_property
    def white_noise(self) -> np.ndarray:
        """
        Generate white noise (Wiener process).

        Note
        ----
        White noise has zero mean, constant variance, and is uncorrelated in 
        time. As its name suggests, white noise has a power spectrum which is 
        uniformly spread across all allowable frequencies.

        Returns
        -------
        np.ndarray
            White noise (Wiener process) paths.
        """
        return self._rng(NOISE).normal(
            loc=self.mean,
            scale=np.sqrt(self.delta) * self.sigma,
            size=(self.length, self.num_paths)
        )

    @property
    def seed(self) -> int:
        return self._seed

    @seed.setter
    @callback('white_noise')
    def seed(self, value: int) -> None:
        """Random seed value update"""
        self._seed = value

    def _rng(self, stream: int = 0) -> np.random.Generator:
        """
        Random generator for one stream of draws, built from `seed`.

        The same seed and stream always give the same numbers; different
        streams are independent. Numpy's global generator is never touched.
        """
        return np.random.default_rng(
            np.random.SeedSequence(self._seed, spawn_key=(stream,))
        )

    @property
    def mean(self) -> float:
        """Mean value"""
        return self._mean

    @mean.setter
    @callback('white_noise')
    def mean(self, value: float) -> float:
        """Mean value update"""
        if value != self._mean:
            self._mean = value

    @property
    def delta(self) -> float:
        """Delta value"""
        return self._delta

    @delta.setter
    @callback('white_noise')
    def delta(self, value: float) -> float:
        """Delta value update"""
        if value != self._delta:
            self._delta = value

    @property
    def sigma(self) -> float:
        """Sigma value"""
        return self._sigma

    @sigma.setter
    @callback('white_noise')
    def sigma(self, value: float) -> float:
        """Sigma value update"""
        if value != self._sigma:
            self._sigma = value

    # #### Cholesky #### #

    @staticmethod
    def cholesky_transform(rvs: np.array, matrix: np.array) -> np.ndarray:
        """
        Perform Cholesky transformation on random variables.

        Parameters
        ----------
        rvs : np.array
            Random variables to transform.
        matrix : np.array
            The matrix for Cholesky decomposition.

        Returns
        -------
        np.ndarray
            Transformed random variables.
        """
        try:
            decomposition = np.linalg.cholesky(matrix)

        except np.linalg.LinAlgError:
            updated_matrix = nearest_positive_definite(matrix)
            decomposition = np.linalg.cholesky(updated_matrix)

        # return (decomposition @ rvs.T).T
        return np.matmul(decomposition, rvs.T).T

    def _copula_uniforms(self, copula, n: int, rng: np.random.Generator, matrix=None) -> np.ndarray:
        """
        n draws from `copula`, one column per path, seeded from `rng`.

        Any object works if `copula.sample(n, seeds)` returns an (n, num_paths)
        array strictly inside (0, 1): a pyvinecopulib Bicop or Vinecop as is,
        or a small wrapper around another library or around data.
        """
        if matrix is not None:
            raise ValueError("Pass a matrix or a copula, not both.")
        u = copula.sample(n, seeds=rng.integers(2**31, size=4).tolist())
        if u.shape[1] != self.num_paths:
            raise ValueError(
                f"The copula has {u.shape[1]} dimensions; it needs one per "
                f"path ({self.num_paths})."
            )
        # 0 or 1 would become an infinite shock, and a price of 0 or infinity
        if not ((u > 0) & (u < 1)).all():
            raise ValueError("A copula must return values strictly between 0 and 1.")
        return u

    def _noise(self, matrix: np.ndarray | pd.DataFrame = None, copula=None) -> np.ndarray:
        """
        White noise, dependent across paths through a correlation `matrix` 
        (Cholesky) or a pyvinecopulib `copula`, when given.

        Cholesky mixes the zero-mean part only, so each path keeps `mean`. 
        A copula's draws become normal innovations (inverse normal CDF), so 
        the paths share its dependence, tails included.
        """
        if copula is not None:
            z = norm.ppf(self._copula_uniforms(copula, self.length, self._rng(COPULA), matrix))
            return self.mean + np.sqrt(self.delta) * self.sigma * z
        if matrix is None:
            return self.white_noise
        return self.mean + self.cholesky_transform(self.white_noise - self.mean, matrix)

    def create_corr_returns(self, matrix: np.ndarray | pd.DataFrame) -> pd.Series | pd.DataFrame:
        """
        This method can construct a basket of correlated asset paths using the 
        Cholesky decomposition method.

        Parameters
        ----------
        matrix : pd.DataFrame or np.array
            The matrix applied in Cholesky decomposition.

        Returns
        -------
        pd.Series or pd.DataFrame:
            Data representing correlated log returns.
        """
        # Construct uncorrelated paths to convert into correlated paths
        rvs = self._rng(OWN).normal(
            loc=0,
            scale=np.sqrt(self.delta) * self.sigma,
            size=(self.length, self.num_paths)
        )
        return self.to_pandas(self.cholesky_transform(rvs, matrix))

    # #### Converter #### #

    @staticmethod
    def to_returns(log_returns: Iterable) -> np.ndarray:
        """
        This method exponentiates a sequence of log-returns to returns.

        Parameters
        ----------
        log_returns : Iterable
            An iterable containing log returns.

        Returns
        -------
        np.ndarray
            An array of returns.
        """
        return np.exp(log_returns)

    def to_prices(
        self,
        log_returns: Iterable,
        start_value: Optional[float] = 100.0
    ) -> np.ndarray:
        """
       This method converts a sequence of log returns into normal returns 
       (exponentiation) and then computes a price sequence given a starting 
       price, start_value.

       Parameters
       ----------
       log_returns : Iterable
           An iterable containing log returns.
       start_value : float, optional
           The starting value of the price sequence. Default is 100.0.

       Returns
       -------
       np.ndarray
           An array of price sequences.
       """

        log_returns = np.cumsum(log_returns, axis=0)

        returns = self.to_returns(log_returns)
        # A sequence of prices starting with start_value
        return returns * start_value

    def to_pandas(self, output: np.ndarray) -> pd.Series | pd.DataFrame:
        """
        Convert synthetic output to a pandas DataFrame or Series.

        Parameters
        ----------
        output : np.ndarray
            The synthetic output to convert.

        Returns
        -------
        pd.DataFrame or pd.Series
            A pandas DataFrame or Series containing the converted data.
        """
        return (
            pd.Series(output[:, 0], index=self.index, name='symbol')
            if output.shape[1] == 1
            else pd.DataFrame(output, index=self.index, columns=['path_' + str(i+1) for i in range(self.num_paths)])
            .rename_axis('Date', axis=0)
            .rename_axis('symbol', axis=1)
        )


class PriceModel(BaseSynthetic):
    """
    A model of prices. Subclasses give each step's log return (`_steps`);
    `transform` chains them from `start_value` into prices, and cointegrates
    them or adds OHLC bars when asked. The level models (OU, CIR, AR, NARMA)
    are not price models: their levels can be negative.
    """

    start_value = 100.0

    @abstractmethod
    def _steps(self, matrix, copula) -> np.ndarray:
        """Each step's log return (T x N)."""

    def _intraday(self) -> tuple:
        """
        Each step's diffusion variance, its jumps, their count and one jump's
        variance in log (T x N), after `_steps`: what the OHLC bridge needs so
        that the open does not predict the rest of the step.
        """
        shape = (self.length, self.num_paths)
        return np.full(shape, self.sigma**2 * self.delta), np.zeros(shape), np.zeros(shape, dtype=int), np.zeros(shape)

    def _bar_normals(self, slices, rng, matrix, copula) -> np.ndarray:
        """`slices` normal draws per step and path (T x slices x N), as dependent across paths as the model's shocks."""
        if copula is not None:
            z = norm.ppf(self._copula_uniforms(copula, self.length * slices, rng, matrix))
        else:
            z = rng.standard_normal((self.length * slices, self.num_paths))
            if matrix is not None:
                z = self.cholesky_transform(z, matrix)
        return z.reshape(self.length, slices, self.num_paths)

    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None, *, cointegrate=None, weights=None,
                  level=None, fixed=(), ohlc=None) -> pd.Series | pd.DataFrame:
        """
        Generate prices.

        Parameters
        ----------
        matrix : pd.DataFrame or np.array, optional
            The matrix applied in Cholesky decomposition (optional).
        copula : object, optional
            A copula with one dimension per path: any object whose
            `sample(n, seeds)` returns an (n, num_paths) array strictly inside
            (0, 1), such as a pyvinecopulib Bicop or Vinecop. Its draws drive
            the innovations, so the paths share its dependence, tails included.
            Not with `matrix`.
        cointegrate : float or np.ndarray, optional, keyword only
            Make the paths cointegrated: each spread (`weights`) reverts to
            its `level` with this half-life, in steps: one value, one per
            spread, one per row (a break: 20, then np.inf), or one per row and
            spread. np.inf gives the same paths with no pull, the matched null.
            `spreads` then holds the spreads behind each row (else None).
        weights : array-like, optional, keyword only
            One row per spread, one column per path: the weights on the log
            prices ([1, -0.7] is a pair with a hedge ratio of 0.7). Default:
            every path against the first, so all of them share one trend.
        level : float or np.ndarray, optional, keyword only
            The level each spread reverts to: one value, one per spread, one
            per row (a moving level, such as a random walk), or one per row and
            spread. Default: each spread's value just before its first finite
            half-life.
        fixed : list of int, optional, keyword only
            Paths that never move, such as a market index or an ETF.
        ohlc : float, optional, keyword only
            Return open, high, low and close bars around the closes: the share
            of each step's variance before the open, in [0, 1). A DataFrame
            with columns Open, High, Low and Close, each with one column per
            path (the four alone for one path); the closes are unchanged.

        Returns
        -------
        pd.Series | pd.DataFrame
            Prices, the first one step after `start_value`.
        """
        for name, value in (("cointegrate", cointegrate), ("level", level), ("ohlc", ohlc)):
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} takes a number, not {value!r}.")
        if cointegrate is None and (weights is not None or level is not None or len(fixed)):
            raise TypeError("weights, level and fixed need cointegrate (a half-life).")
        prices = self.to_pandas(self.to_prices(self._steps(matrix, copula), self.start_value))
        self.spreads = None  # no spreads left over from an earlier call
        if cointegrate is not None:
            prices, self.spreads = stats.cointegrate(prices, cointegrate, weights, level, fixed)
        self._prices = prices  # the closes this call's states belong to (for charts with model=)
        return prices if ohlc is None else _bars(self, prices, matrix, copula, ohlc)


def _bars(m, prices, matrix, copula, overnight, slices=8):
    """
    Open, high, low and close bars around a price model's closes (its `ohlc`
    argument). Each step's log move is a Brownian bridge, in the step's own
    variance-time, from the previous close to this one: the open is the bridge
    at the `overnight` share of the step, and the high and low are its exact
    maximum and minimum over the session, drawn on `slices`. The bridge uses
    each model's own variance per step; each jump lands overnight with
    probability `overnight`, and a step's session jumps land together at a
    uniform time of the session, with the high and low taken on each side of
    them. So the open does not predict the rest of the step. Its draws come
    from the model's BARS stream, with the model's `matrix` or `copula`, and
    those around a session jump from BAR_JUMPS. The closes are the model's,
    unchanged.
    """
    if not 0 <= overnight < 1:
        raise ValueError("ohlc (the overnight share) must be in [0, 1).")
    var, jumps, count, jump_var = m._intraday()
    shape = (m.length, m.num_paths)
    rng = m._rng(BARS)
    z = m._bar_normals(slices, rng, matrix, copula)

    # Each of a step's n jumps lands overnight with probability `overnight`, so
    # the overnight and session jumps are independent, as Poisson arrivals are;
    # given the step's total, the k that land overnight sum to a normal with
    # mean total k / n and variance var k (n - k) / n
    k = rng.binomial(count, overnight)
    n = np.maximum(count, 1)
    night = jumps * k / n + np.sqrt(jump_var * k * (count - k) / n) * rng.standard_normal(shape)
    day = jumps - night

    # Walk a Brownian bridge in each step's variance-time, from the previous
    # close to this close less its jumps: the open, then the end of each
    # session slice, keeping only the running high and low
    c1 = np.log(prices.to_numpy(dtype=float)).reshape(shape)
    c0 = np.vstack([np.full((1, m.num_paths), np.log(m.start_value)), c1[:-1]])
    end = c1 - jumps
    after = 1 + rng.integers(0, slices, shape)  # the slice the session's jumps land in
    jumped = day != 0
    if jumped.any():
        # Where in that slice, uniform, so the jumps land at a uniform time of the
        # session; on their own stream, so bars without a session jump keep their draws
        extra = m._rng(BAR_JUMPS)
        when, w, up, down = extra.random(shape), extra.standard_normal(shape), extra.random(shape), extra.random(shape)
    tau = (1 - overnight) / slices * var  # each slice's variance-time
    x, p = c0, 0.0
    for i in range(slices + 1):
        t = overnight + (1 - overnight) * i / slices
        x = end if i == slices else (
            x + (t - p) / (1 - p) * (end - x) + np.sqrt((t - p) * (1 - t) / (1 - p) * var) * z[:, i]
        )
        point = x + night + day * (i >= after)  # the overnight jumps before the open
        if i == 0:
            opened = high = low = point
        else:
            # Exact high and low of a Brownian bridge over the slice, from its ends
            a, b = previous, point
            u, v = rng.random(shape), rng.random(shape)
            top, bottom = _extreme(a, b, tau, u, 1), _extreme(a, b, tau, v, -1)
            here = jumped & (after == i)
            if here.any():
                # The jumps' slice is two bridges with the jumps between them: the
                # path at the jumps' time given the slice's ends, then each side's
                cut = a + when * (b - day - a) + np.sqrt(when * (1 - when) * tau) * w
                top = np.where(here, np.maximum(_extreme(a, cut, when * tau, u, 1),
                                                _extreme(cut + day, b, (1 - when) * tau, up, 1)), top)
                bottom = np.where(here, np.minimum(_extreme(a, cut, when * tau, v, -1),
                                                   _extreme(cut + day, b, (1 - when) * tau, down, -1)), bottom)
            high, low = np.maximum(high, top), np.minimum(low, bottom)
        previous, p = point, t
    o, c = np.exp(opened), prices.to_numpy(dtype=float).reshape(shape)
    # The high and low hold the open and close; this makes it exact after rounding
    bars = dict(
        Open=o,
        High=np.maximum(np.exp(high), np.maximum(o, c)),
        Low=np.minimum(np.exp(low), np.minimum(o, c)),
    )
    return pd.concat({**{f: m.to_pandas(v) for f, v in bars.items()}, 'Close': prices}, axis=1)


def _extreme(a, b, tau, u, sign):
    """The high (sign 1) or low (-1) of a Brownian bridge from a to b over variance-time tau, from a uniform u."""
    return (a + b + sign * np.sqrt((b - a)**2 - 2 * tau * np.log(u))) / 2
