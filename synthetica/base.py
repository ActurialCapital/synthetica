from abc import ABC, abstractmethod
from typing import Iterable, Optional
from functools import cached_property
import numpy as np
import pandas as pd
from scipy.stats import norm
from datetime import datetime, timedelta
import synthetica as sth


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
            # Calculate the nt ago from today
            end_date = datetime.now().date()
            start_date = end_date - timedelta(days=self._length - 1)
            return pd.date_range(start=start_date, end=end_date, freq=self.freq)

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
        return self._rng().normal(
            loc=self.mean,
            scale=np.sqrt(self.delta) * self.sigma,
            size=(self.length, self.num_paths)
        )

    @property
    def seed(self) -> int:
        return self._seed

    @seed.setter
    @sth.callback('white_noise')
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
    @sth.callback('white_noise')
    def mean(self, value: float) -> float:
        """Mean value update"""
        if value != self._mean:
            self._mean = value

    @property
    def delta(self) -> float:
        """Delta value"""
        return self._delta

    @delta.setter
    @sth.callback('white_noise')
    def delta(self, value: float) -> float:
        """Delta value update"""
        if value != self._delta:
            self._delta = value

    @property
    def sigma(self) -> float:
        """Sigma value"""
        return self._sigma

    @sigma.setter
    @sth.callback('white_noise')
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
            updated_matrix = sth.nearest_positive_definite(matrix)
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
            z = norm.ppf(self._copula_uniforms(copula, self.length, self._rng(2), matrix))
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
        rvs = self._rng(1).normal(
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
