import copy
import re
import textwrap

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import levy_stable, norm

from . import stats
from .base import BaseSynthetic


_PRICE_ARGS = """\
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

"""


def _price_transform(transform):
    """
    Give a price model's `transform` the keyword arguments `cointegrate` (with
    `weights`, `level` and `fixed`) and `ohlc`. The level models (OU, CIR, AR,
    NARMA) do not take them: their levels can be negative.
    """
    def wrapper(self, matrix=None, copula=None, *, cointegrate=None, weights=None, level=None, fixed=(),
                ohlc=None):
        for name, value in (("cointegrate", cointegrate), ("level", level), ("ohlc", ohlc)):
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} takes a number, not {value!r}.")
        if cointegrate is None and (weights is not None or level is not None or len(fixed)):
            raise TypeError("weights, level and fixed need cointegrate (a half-life).")
        prices = transform(self, matrix, copula)
        self.spreads = None  # no spreads left over from an earlier call
        if cointegrate is not None:
            prices, self.spreads = stats.cointegrate(prices, cointegrate, weights, level, fixed)
        self._prices = prices  # the closes this call's states belong to (for charts with model=)
        return prices if ohlc is None else _bars(self, prices, matrix, copula, ohlc)

    # Not functools.wraps: its __wrapped__ would show the old signature
    wrapper.__name__, wrapper.__qualname__ = transform.__name__, transform.__qualname__
    # Before Returns, indented like the docstring (Python 3.13+ strips docstrings' indentation)
    doc = transform.__doc__
    returns = re.search(r"^([ \t]*)Returns\n", doc, re.M)
    head, tail = doc[:returns.start()].rstrip(), doc[returns.start():]
    wrapper.__doc__ = head + "\n" + textwrap.indent(_PRICE_ARGS, returns.group(1)) + tail
    return wrapper


class GeometricBrownianMotion(BaseSynthetic):
    """
    A class for generating synthetic data using the Geometric Brownian Motion 
    (GBM) model.

    GBM is commonly used for modeling asset prices and is a fundamental 
    component of the Black-Scholes options pricing formula.

    Attributes
    ----------
    length : int | pd.DatetimeIndex, optional
        The length of the time series or a date index. Default is 252.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    mean : float, optional
        Mean (“centre”) of the distribution. Defaults to 0.
    delta : float, optional
        The time step size (e.g., 1/252 for daily data). Default is 1/252.
    sigma : float, optional
        The volatility of the stochastic process. Default is 0.125.
    mu : float, optional
        The expected return rate (drift) for the GBM. Default is 0.058.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.

    Note
    ----
    This method constructs a sequence of log returns which, when exponentiated, 
    produce a random Geometric Brownian Motion. GBM is the stochastic 
    process underlying the Black Scholes options pricing formula.

    Example
    -------
    >>> gbm_model = GeometricBrownianMotion(
    ...     length=252, 
    ...     num_paths=1, 
    ...     delta=1/252, 
    ...     sigma=0.125, 
    ...     mu=0.058
    ... )
    >>> synthetic_data = gbm_model.transform()
    """

    def __init__(
        self,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        mean: float = 0,
        delta: float = 1/252,
        sigma: float = 0.125,
        mu: float = 0.058,
        freq: str = 'D',
        seed: int = None
    ):
        super().__init__(
            length=length,
            num_paths=num_paths,
            mean=mean,
            delta=delta,
            sigma=sigma,
            freq=freq,
            seed=seed
        )
        self.mu = mu

    @_price_transform
    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate synthetic Geometric Brownian Motion (GBM) data.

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

        Returns
        -------
        pd.Series | pd.DataFrame
            Data containing synthetic GBM data.
        """
        sigma_pow_mu_delta = (
            self.mu - 0.5 * np.power(self.sigma, 2.0)
        ) * self.delta

        noise = self._noise(matrix, copula)

        paths = np.array(noise) + sigma_pow_mu_delta
        prices = self.to_prices(paths)

        return self.to_pandas(prices)


class Heston(BaseSynthetic):
    """
    A class for generating synthetic data using the Heston model.

    This class generates synthetic data based on the Heston model, which is 
    commonly used for modeling stochastic volatility. It combines a stochastic 
    volatility process with geometric Brownian motion.

    Attributes
    ----------
    length : int, optional
        The length of the time series. Default is 252.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    mean : float, optional
        Mean (“centre”) of the distribution. Defaults to 0.
    delta : float, optional
        The time step size (e.g., 1/252 for daily data). Default is 1/252.
    sigma : float, optional
        The volatility of the stochastic processes. Default is 0.125.
    matrix : pd.DataFrame or np.array, optional
        The matrix applied in Cholesky decomposition (optional).
    start_value : float, optional
        The starting value for the process. Default is 100.0.
    rho : float, optional
        The correlation coefficient between two Brownian motions. Default 
        is 0.7.
    vol0 : float, optional
        The initial variance. Default is 0.25^2.
    rf : float, optional
        The risk-free rate. Default is 0.02.
    kappa : float, optional
        The rate of mean reversion for the variance. Default is 3.
    theta : float, optional
        The long-run average variance. Default is 0.20^2.
    nu : float, optional
        The volatility of the variance. Default is 0.6.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.

    Note
    ----
    After `transform`, `variance` holds the variance behind each step's
    return (zero where the variance process hit zero). With a `copula`, the
    copula ties the price shocks across paths; the returns are each path's
    volatility times its shock, so their own dependence is weaker (Kendall's
    tau about 0.08 lower at the defaults).
    (return - (rf - variance / 2) * delta) / sqrt(variance * delta) gives the
    shocks back, which carry the copula exactly; skip the steps where the
    variance is zero, which carry no shock.

    Example
    -------
    >>> heston_model = Heston(
    ...     length=252, 
    ...     num_paths=1,
    ...     delta=1/252,
    ...     sigma=0.125,
    ...     start_value=100.0,
    ...     rho=0.7,
    ...     vol0=0.25**2,
    ...     rf=0.02, kappa=3,
    ...     theta=0.20**2,
    ...     nu=0.6
    ... )
    >>> synthetic_data = heston_model.transform()
    """

    def __init__(
        self,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        mean: float = 0,
        delta: float = 1/252,
        sigma: float = 0.125,
        start_value: float = 100.0,
        rho: float = 0.7,
        vol0: float = 0.25**2,
        rf: float = 0.02,
        kappa: float = 3,
        theta: float = 0.20**2,
        nu: float = 0.6,
        freq: str = 'D',
        seed: int = None
    ):
        super().__init__(
            length=length,
            num_paths=num_paths,
            mean=mean,
            delta=delta,
            sigma=sigma,
            freq=freq,
            seed=seed
        )
        self.start_value = start_value
        self.rho = rho
        self.vol0 = vol0
        self.rf = rf
        self.kappa = kappa
        self.theta = theta
        self.nu = nu

    @_price_transform
    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate synthetic Heston model data.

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

        Returns
        -------
        pd.Series | pd.DataFrame
            Data containing synthetic Heston model data.
        """
        rng = self._rng(1)
        bm_volatility = rng.multivariate_normal(
            mean=np.array([0, 0]),
            cov=np.array([[1, self.rho], [self.rho, 1]]),
            size=(self.length, self.num_paths)
        )

        if matrix is not None:
            bm_volatility = self.cholesky_transform(bm_volatility, matrix)
        if copula is not None:
            # Price shocks from the copula across paths; each variance shock
            # keeps its correlation rho with its own price shock
            z = norm.ppf(self._copula_uniforms(copula, self.length, rng, matrix))
            bm_volatility = np.stack(
                [z, self.rho * z + np.sqrt(1 - self.rho**2) * rng.standard_normal(z.shape)],
                axis=-1
            )

        # arrays for storing prices and variances
        prices = np.full(
            shape=((self.length+1, self.num_paths)),
            fill_value=self.start_value,
            dtype=np.float64
        )
        volatility = np.full(
            shape=((self.length+1, self.num_paths)),
            fill_value=self.vol0,
            dtype=np.float64
        )

        for length in range(1, self.length + 1):
            # Full truncation (Lord et al., 2010): the variance may go below
            # zero; only its positive part enters the drift and diffusion
            variance = np.maximum(volatility[length-1], 0)
            prices[length] = (
                prices[length-1]
                * np.exp(
                    (self.rf - 0.5 * variance)
                    * self.delta
                    + np.sqrt(variance * self.delta)
                    * bm_volatility[length-1, :, 0]
                )
            )
            volatility[length] = (
                volatility[length-1] + self.kappa *
                (self.theta - variance) *
                self.delta + self.nu *
                np.sqrt(variance * self.delta) *
                bm_volatility[length-1, :, 1]
            )

        # The variance behind each step's return, kept to get the shocks back
        self.variance = self.to_pandas(np.maximum(volatility[:-1], 0))

        return self.to_pandas(prices[1:,])


class Merton(BaseSynthetic):
    """
    A class for generating synthetic data using the Merton model.

    This class generates synthetic data based on the Merton model, which is 
    used to model asset prices in the presence of jumps. It combines a jump 
    diffusion process with geometric Brownian motion.

    Attributes
    ----------
    length : int, optional
        The length of the time series. Default is 252.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    mean : float, optional
        Mean (“centre”) of the distribution. Defaults to 0.
    delta : float, optional
        The time step size (e.g., 1/252 for daily data). Default is 1/252.
    sigma : float, optional
        The volatility of the stochastic process. Default is 0.125.
    lmbda : float, optional
        The jump intensity, in jumps per unit of time (per year when delta is
        1/252). Default is 1.0.
    var : float, optional
        The variance of jump sizes, in log. Default is 0.01.
    mu : float, optional
        The expected return rate (drift) for the Merton model:
        E[S_t] = S_0 exp(mu t). Default is 0.058.
    jump_mu : float, optional
        The mean jump size, in log. Default is -0.05.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.

    Note
    ------
    This method produces a sequence of Jump Sizes which represent a jump
    diffusion process. These jumps are combined with a geometric brownian
    motion (log returns) to produce the Merton model. Each step draws a
    Poisson number of jumps, each normal in log, and the drift is compensated
    for the jumps (Glasserman, 2004, section 3.5.1). After `transform`, `jumps`
    holds each step's jumps, in log (0 on most steps).

    Example
    -------
    >>> merton_model = Merton(
    ...     length=252,
    ...     num_paths=1,
    ...     delta=1/252,
    ...     sigma=0.125,
    ...     lmbda=1.0,
    ...     var=0.01,
    ...     mu=0.058,
    ...     jump_mu=-0.05
    ... )
    >>> synthetic_data = merton_model.transform()
    """

    def __init__(
        self,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        mean: float = 0,
        delta: float = 1/252,
        sigma: float = 0.125,
        lmbda: float = 1.0,
        var: float = 0.01,
        mu: float = 0.058,
        jump_mu: float = -0.05,
        freq: str = 'D',
        seed: int = None
    ):
        super().__init__(
            length=length,
            num_paths=num_paths,
            mean=mean,
            delta=delta,
            sigma=sigma,
            freq=freq,
            seed=seed
        )
        self.lmbda = lmbda
        self.var = var
        self.mu = mu
        self.jump_mu = jump_mu

    @_price_transform
    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate synthetic Merton model data.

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

        Returns
        -------
        pd.Series | pd.DataFrame
            Data containing synthetic Merton model data.
        """
        # The jumps are compensated, so that E[S_t] = S_0 exp(mu t)
        drift = (self.mu - 0.5 * self.sigma**2) * self.delta
        prices = self.to_prices(self._noise(matrix, copula) + drift + _jumps(self))

        return self.to_pandas(prices)


class LevyStable(BaseSynthetic):
    """
    A class for generating synthetic data using the Levy Stable Process model.

    This class generates synthetic data using the Levy Stable Process model, 
    which generalizes several distributions including left-skewed Levy, Levy, 
    Cauchy, and Normal distributions.

    Attributes
    ----------
    length : int, optional
        The length of the time series. Default is 252.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    mean : float, optional
        Mean (“centre”) of the distribution. Defaults to 0.
    delta : float, optional
        The time step size (e.g., 1/252 for daily data). Default is 1/252.
    sigma : float, optional
        The scale parameter of the Levy Stable distribution, per unit of time:
        a step of length delta has scale sigma * delta^(1/alpha). With
        alpha = 2, a step is normal with std sigma * sqrt(2 * delta) (scipy's
        parameterization), so sigma is not GBM's volatility. Default is 0.125.
    alpha : float, optional
        The alpha parameter of the Levy Stable distribution. Should be in the 
        range (0, 2].
        Default is 1.68.
    beta : float, optional
        The beta parameter of the Levy Stable distribution. Should be in the 
        range [-1, 1].
        Default is 0.01.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.

    Note
    ----
    This method returns a Levy stable process. levy_stable generalizes 
    several distributions: 0 < alpha <= 2 and -1 <= beta <= 1, such as:

    | Alpha | Beta | Equivalent | Description        |
    |-------|------|------------|--------------------|
    | 0.5   | -1   | levy_l     | Left-skewed Levy   |
    | 0.5   | 1    | levy       | Levy               |
    | 1     | 0    | cauchy     | Cauchy             |
    | 2     | Any  | norm       | Normal             |

    Example
    -------
    >>> levy_stable_model = LevyStable(
    ...     length=252, 
    ...     num_paths=1, 
    ...     delta=1/252, 
    ...     sigma=0.125, 
    ...     alpha=1.68, 
    ...     beta=0.01
    ... )
    >>> synthetic_data = levy_stable_model.transform()
    """

    def __init__(
        self,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        mean: float = 0,
        delta: float = 1/252,
        sigma: float = 0.125,
        alpha: float = 1.68,
        beta: float = 0.01,
        freq: str = 'D',
        seed: int = None
    ):
        super().__init__(
            length=length,
            num_paths=num_paths,
            mean=mean,
            delta=delta,
            sigma=sigma,
            freq=freq,
            seed=seed
        )
        self.alpha = alpha
        self.beta = beta

    @_price_transform
    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate synthetic data using the Levy Stable Process model.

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

        Returns
        -------
        pd.Series | pd.DataFrame
            Data containing synthetic data following the Levy Stable Process model.
        """
        rng = self._rng(1)
        # A stable process scales with time as delta^(1/alpha), not sqrt(delta)
        paths = levy_stable.rvs(
            self.alpha,
            self.beta,
            loc=self.mean,
            scale=self.sigma * self.delta ** (1 / self.alpha),
            size=(self.length, self.num_paths),
            random_state=rng
        )

        if matrix is not None or copula is not None:
            # Dependence by reordering (Iman-Conover): each path keeps its own
            # stable draws, ranked like correlated normals or the copula's
            # draws, so it stays iid stable. ponytail: levy_stable.ppf is exact
            # per row but ~2 ms per value
            z = (
                self._copula_uniforms(copula, self.length, rng, matrix)
                if copula is not None
                else self.cholesky_transform(rng.standard_normal(paths.shape), matrix)
            )
            paths = np.take_along_axis(
                np.sort(paths, axis=0), z.argsort(axis=0).argsort(axis=0), axis=0
            )

        prices = self.to_prices(paths)

        return self.to_pandas(prices)


class CIR(BaseSynthetic):
    """
    A class for generating synthetic data using the Cox-Ingersoll-Ross (CIR) 
    model.

    This class generates synthetic interest rate data based on the 
    Cox-Ingersoll-Ross (CIR) model.

    The CIR model is a mean-reverting model commonly used for modeling interest 
    rates.

    Attributes
    ----------
    length : int, optional
        The length of the time series. Default is 252.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    mean : float, optional
        Must be 0: `mu` sets the level. Defaults to 0.
    delta : float, optional
        The time step size (e.g., 1/252 for daily data). Default is 1/252.
    sigma : float, optional
        The volatility of the stochastic processes. Default is 0.125.
    start_value : float, optional
        The starting value. Default is 0.5.
    kappa : float, optional
        The rate of mean reversion for the CIR model. Default is 6.0.
    mu : float, optional
        The long-run average interest rate for the CIR model. Default is 0.5.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.

    Note
    ----
    This method returns the rate levels of a mean-reverting cox ingersoll 
    ross process. It is used to model interest rates as well as stochastic 
    volatility in the Heston model. Because the returns between the 
    underlying and the stochastic volatility should be correlated we pass a 
    correlated Brownian motion process into the method from which the 
    interest rate levels are constructed. The other correlated process is 
    used in the Heston model.

    Example
    --------
    >>> cir_model = CIR(
    ...     length=252, 
    ...     num_paths=1, 
    ...     delta=1/252, 
    ...     sigma=0.125, 
    ...     start_value=0.5, 
    ...     kappa=3.0, 
    ...     mu=0.5
    ... )
    >>> synthetic_data = cir_model.transform()
    """

    def __init__(
        self,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        mean: float = 0,
        delta: float = 1/252,
        sigma: float = 0.125,
        start_value: float = 0.5,
        kappa: float = 6.0,
        mu: float = 0.5,
        freq: str = 'D',
        seed: int = None
    ):
        super().__init__(
            length=length,
            num_paths=num_paths,
            mean=mean,
            delta=delta,
            sigma=sigma,
            freq=freq,
            seed=seed
        )
        self.start_value = start_value
        self.kappa = kappa
        self.mu = mu

    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate synthetic interest rate data using the Cox-Ingersoll-Ross 
        (CIR) model.

        Note
        ----
        The main difference between this and the Ornstein Uhlenbeck model
        is that we multiply the 'random' component by the square-root of
        the previous level i.e. the process has level dependent interest
        rates.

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

        Returns
        -------
        pd.Series | pd.DataFrame
            Data containing synthetic interest rate data.
        """
        if self.mean != 0:
            # mu is the level; a noise mean would act as a second, hidden drift
            # and move the long-run level away from mu
            raise ValueError(f"{self} sets its level with mu; mean must be 0.")
        paths = np.full(
            (self.length+1, self.num_paths), self.start_value, dtype=np.float64
        )

        noise = self._noise(matrix, copula)

        for length in range(1, self.length + 1):
            # Full truncation (Lord et al., 2010), as in Heston
            rate = np.maximum(paths[length-1], 0)
            drift = (
                self.kappa * (self.mu - rate) * self.delta
            )
            deviation = (
                np.sqrt(rate) * noise[length-1]
            )
            paths[length] = paths[length-1] + drift + deviation

        return self.to_pandas(np.maximum(paths[1:,], 0))


class MeanReverting(BaseSynthetic):
    """
    A class for generating synthetic data using a mean-reverting 
    Ornstein-Uhlenbeck model.

    Note
    ----
    This class generates synthetic data using a mean-reverting
    Ornstein-Uhlenbeck model. The Ornstein-Uhlenbeck model is commonly used for 
    modeling mean-reverting processes.

    Attributes
    ----------
    length : int, optional
        The length of the time series. Default is 252.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    mean : float, optional
        Must be 0: `mu` sets the level. Defaults to 0.
    delta : float, optional
        The time step size (e.g., 1/252 for daily data). Default is 1/252.
    sigma : float, optional
        The volatility of the stochastic processes. Default is 0.125.
    start_value : float, optional
        The starting value. Default is 0.5.
    kappa : float, optional
        The rate of mean reversion for the Ornstein-Uhlenbeck model. Default
        is 6.0.
    mu : float, optional
        The long-run average interest rate for the Ornstein-Uhlenbeck model.
        Default is 0.5.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.

    Example
    -------
    >>> ou_model = MeanReverting(
    ...     length=252, 
    ...     num_paths=1, 
    ...     delta=1/252, 
    ...     sigma=0.125, 
    ...     start_value=0.5, 
    ...     kappa=3.0, 
    ...     mu=0.5
    ... )
    >>> synthetic_data = ou_model.transform()
    """

    def __init__(
        self,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        mean: float = 0,
        delta: float = 1/252,
        sigma: float = 0.125,
        start_value: float = 0.5,
        kappa: float = 6.0,
        mu: float = 0.5,
        freq: str = 'D',
        seed: int = None
    ):
        super().__init__(
            length=length,
            num_paths=num_paths,
            mean=mean,
            delta=delta,
            sigma=sigma,
            freq=freq,
            seed=seed
        )
        self.start_value = start_value
        self.kappa = kappa
        self.mu = mu

    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate synthetic mean-reverting data using the Ornstein-Uhlenbeck
        model.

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

        Returns
        -------
        pd.Series | pd.DataFrame
            Data containing synthetic mean-reverting data.
        """
        if self.mean != 0:
            # mu is the level; a noise mean would act as a second, hidden drift
            # and move the long-run level away from mu
            raise ValueError(f"{self} sets its level with mu; mean must be 0.")
        paths = np.full(
            (self.length+1, self.num_paths), self.start_value, dtype=np.float64
        )

        noise = self._noise(matrix, copula)
        # Exact step: x' = mu + (x - mu) exp(-kappa dt) + shock, the shock's
        # std being sigma sqrt((1 - exp(-2 kappa dt)) / (2 kappa)); expm1 keeps
        # small kappa exact, and kappa = 0 is the random walk's limit
        decay = np.exp(-self.kappa * self.delta)
        x = 2 * self.kappa * self.delta
        scale = np.sqrt(-np.expm1(-x) / x) if x != 0 else 1.0
        shock = self.mean + (noise - self.mean) * scale

        for length in range(1, self.length + 1):
            paths[length] = self.mu + (paths[length-1] - self.mu) * decay + shock[length - 1]

        return self.to_pandas(paths[1:,])


class AutoRegressive(BaseSynthetic):
    """
    A class for generating synthetic autoregressive (AR) model.

    Generates time series with an autogressive lag defined by the number of 
    parameters.

    Parameters:
    ----------
    length : int, optional
        The length of the time series. Default is 252.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    mean : float, optional
        Mean (“centre”) of the distribution. Defaults to 0.
    delta : float, optional
        The time step size (e.g., 1/252 for daily data). Default is 1/252.
    sigma : float, optional
        The volatility of the stochastic processes. Default is 0.125.
    ar : list of float, optional
        Coefficients for the AR model. The number of coefficients defines the 
        order. E.g., [0.8, -0.2] for an AR(2) process. IF None, it defaults to
        [0.8]. Dafaults to None.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.

    """

    def __init__(
        self,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        mean: float = 0,
        delta: float = 1/252,
        sigma: float = 0.125,
        ar=None,
        freq: str = 'D',
        seed: int = None
    ):
        super().__init__(
            length=length,
            num_paths=num_paths,
            mean=mean,
            delta=delta,
            sigma=sigma,
            freq=freq,
            seed=seed
        )
        self.ar = [0.8] if ar is None else list(ar)
        self.order = len(self.ar)

    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate synthetic autoregressive (AR) data.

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

        Returns
        -------
        pd.Series | pd.DataFrame
            Data containing synthetic autoregressive (AR) data.

        """
        paths = np.zeros((self.length+1, self.num_paths), dtype=np.float64)

        noise = self._noise(matrix, copula)

        for length in range(1, self.length + 1):
            deviation = noise[length - 1]
            paths[length] = (
                sum([self.ar[j] * paths[length - j - 1] for j in range(self.order)]) + deviation
            )

        return self.to_pandas(paths[1:,])


class NARMA(BaseSynthetic):
    r"""
    A class for generating synthetic non-linear Autoregressive Moving Average 
    model.

    An n-th order signal generator of the NARMA class, as defined in the 
    Harvard University official documentation[^1]:

    $$ 
    y(k+1) = a_0 y(k) + a_1 y(k) \sum_{i=0}^{n-1} y(k-i) + a_2 u(k-(n-1)) u(k) + a_3
    $$

    where $u$ is generated from $U(0, 0.5)$. A `matrix` makes the inputs $u$
    dependent across paths (Gaussian copula), so each path stays a NARMA path.

    NARMA-10 has an unstable balance point near $y = 1.02$: a run of large
    inputs can push a path over it, to infinity (1-2% of 3,000-step paths,
    about 5% of 10,000-step paths). `stabilize` handles it.

    [^1]: Harvard University [official documentation](http://ieeexplore.ieee.org.ezp-prod1.hul.harvard.edu/stamp/stamp.jsp?arnumber=846741)


    Parameters
    ----------
    length : int, optional
        The length of the time series. Default is 252.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    start_value : float, optional
        The starting value, also used as the n steps of history before the
        first output. Default is 0.5.
    n : int, optional
        The order of the NARMA process. Default is 10.
    a : list, optional
        Coefficients for the NARMA model. When None, we use reference
        coefficients [0.3, 0.05, 1.5, 0.1]. Default is None.
    stabilize : str, optional
        'redraw' keeps the NARMA recursion and redraws the inputs of any path
        that blows up (with a `matrix`, of all paths, as they are tied): the
        output is NARMA given that it stays bounded. 'tanh' squashes every
        step into (-1, 1) (Jaeger, 2003): it never blows up, but it is a
        different system (the typical level is about 14% lower). Default is
        'redraw'.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.
    """

    def __init__(
        self,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        start_value: float = 0.5,
        n: int = 10,
        a: list | None = None,
        stabilize: str = 'redraw',
        freq: str = 'D',
        seed: int = None
    ):
        super().__init__(
            length=length,
            num_paths=num_paths,
            freq=freq,
            seed=seed
        )
        self.n = n
        self.a = [0.3, 0.05, 1.5, 0.1] if a is None else list(a)
        self.start_value = start_value

        if len(self.a) != 4:
            raise ValueError(
                "We need 4 Coefficients for the NARMA model. Number of coeff is "
                f"{len(self.a)}."
            )
        if stabilize not in ('redraw', 'tanh'):
            raise ValueError(
                f"stabilize must be 'redraw' or 'tanh', not {stabilize!r}"
            )
        self.stabilize = stabilize

    def _recursion(self, u: np.ndarray) -> np.ndarray:
        """
        y(k+1) = a0 y(k) + a1 y(k) sum_{i<n} y(k-i) + a2 u(k-n+1) u(k) + a3,
        after n rows of history at start_value; squashed by tanh if asked.
        """
        n = self.n
        paths = np.full(u.shape, self.start_value, dtype=np.float64)
        squash = np.tanh if self.stabilize == 'tanh' else (lambda x: x)
        # Overflow is how a path blows up; 'redraw' finds it afterwards
        with np.errstate(over='ignore', invalid='ignore'):
            for k in range(n - 1, len(u) - 1):
                paths[k + 1] = squash(
                    self.a[0] * paths[k]
                    + self.a[1] * paths[k] * paths[k - n + 1:k + 1].sum(axis=0)
                    + self.a[2] * u[k - n + 1] * u[k]
                    + self.a[3]
                )
        return paths[n:]

    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate synthetic Non-linear Autoregressive Moving Average (NARMA) 
        data.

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

        Returns
        -------
        pd.Series | pd.DataFrame
            Data containing non-linear Autoregressive Moving Average (NARMA) data.
        """
        rng = self._rng(1)

        def inputs(num_paths):
            # u ~ U(0, 0.5), dependent across paths through `copula`, or a
            # Gaussian copula when `matrix` is given
            if copula is not None:
                return 0.5 * self._copula_uniforms(
                    copula, self.length + self.n, rng, matrix
                )
            z = rng.standard_normal((self.length + self.n, num_paths))
            if matrix is not None:
                z = self.cholesky_transform(z, matrix)
            # ndtr is the normal CDF without scipy.stats' overhead
            return 0.5 * ndtr(z)

        paths = self._recursion(inputs(self.num_paths))
        # 'redraw': rerun the paths that blew up with new inputs; with a matrix
        # or a copula the paths are tied, so all of them are redrawn. ponytail: a path that
        # starts running away in its last few steps is still finite and kept
        # (about 1 in 10,000 at the default coefficients)
        for _ in range(100):
            bad = ~np.isfinite(paths).all(axis=0)
            if self.stabilize != 'redraw' or not bad.any():
                return self.to_pandas(paths)
            if matrix is not None or copula is not None:
                bad[:] = True
            paths[:, bad] = self._recursion(inputs(bad.sum()))
        if np.isfinite(paths).all():
            return self.to_pandas(paths)
        raise ValueError(
            "NARMA paths still blow up after 100 redraws: shorten the paths, "
            "use fewer correlated paths, or stabilize='tanh'"
        )


class Seasonal(BaseSynthetic):
    """
    A class for generating prices that follow a geometric Brownian motion
    around a fixed seasonal cycle.

    Note
    ----
    The log price is a GBM plus a cosine wave of fixed period, the same every
    year and on every path (for example, gas prices that peak every winter):

    log S_t = log S_0 + (mu - sigma^2 / 2) t + sigma W_t
              + amplitude (cos(2 pi omega (t - peak)) - cos(2 pi omega peak))

    so E[S_t] = S_0 exp(mu t) times the seasonal factor
    exp(amplitude (cos(2 pi omega (t - peak)) - cos(2 pi omega peak))). The
    step is exact. t is in units of `delta` (years for 1/252) and starts at 0.

    Attributes
    ----------
    length : int | pd.DatetimeIndex, optional
        The length of the time series or a date index. Default is 252.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    mean : float, optional
        Constant added to every log return; keep 0. Defaults to 0.
    delta : float, optional
        The time step size (e.g., 1/252 for daily data). Default is 1/252.
    sigma : float, optional
        The volatility of the log price, per year. Default is 0.125.
    mu : float, optional
        The drift, per year: the trend that the season moves around. 
        Default is 0.058.
    amplitude : float, optional
        The seasonal swing of the log price: 0.1 moves the price about 10%
        above and below its trend. Default is 0.1.
    omega : float, optional
        Seasonal cycles per unit of time (per year when delta is 1/252): 1 is
        annual, 4 quarterly. Default is 1.0.
    peak : float, optional
        When in the cycle the season is highest, in units of time from the
        start (0.25 peaks a quarter of a year in). Default is 0.0.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.

    Example
    -------
    >>> model = Seasonal(length=756, num_paths=100, amplitude=0.15, peak=0.0)
    >>> prices = model.transform()
    """

    def __init__(
        self,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        mean: float = 0,
        delta: float = 1/252,
        sigma: float = 0.125,
        mu: float = 0.058,
        amplitude: float = 0.1,
        omega: float = 1.0,
        peak: float = 0.0,
        freq: str = 'D',
        seed: int = None
    ):
        super().__init__(
            length=length,
            num_paths=num_paths,
            mean=mean,
            delta=delta,
            sigma=sigma,
            freq=freq,
            seed=seed
        )
        self.mu = mu
        self.amplitude = amplitude
        self.omega = omega
        self.peak = peak

    @_price_transform
    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate seasonal GBM prices.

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

        Returns
        -------
        pd.Series | pd.DataFrame
            Prices starting one step after 100.
        """
        drift = (self.mu - 0.5 * self.sigma**2) * self.delta
        log_returns = self._noise(matrix, copula) + drift + _season(self)

        return self.to_pandas(self.to_prices(log_returns))


class Cyclical(BaseSynthetic):
    """
    A class for generating prices that follow a geometric Brownian motion
    around a random cycle of variable length (for example, a business cycle).

    Note
    ----
    The log price is a GBM plus Harvey's (1989) stochastic cycle c_t: each
    step turns the pair (c, c*) by lambda = 2 pi delta / period, shrinks it by
    rho = 2^(-delta / halflife) and adds two independent shocks of standard
    deviation amplitude sqrt(1 - rho^2):

    c_t  = rho (cos(lambda) c_{t-1} + sin(lambda) c*_{t-1}) + shock
    c*_t = rho (-sin(lambda) c_{t-1} + cos(lambda) c*_{t-1}) + shock

    The cycle starts from its stationary law, so each path has its own phase
    and size; it has standard deviation `amplitude` and autocorrelation
    rho^k cos(lambda k), so cycles last about `period` but vary in length and
    size, more so when `halflife` is short. The cycle's lift on the mean,
    E[exp(c_t - c_0)] = exp(amplitude^2 (1 - rho^k cos(lambda k))), is taken
    out, so E[S_t] = S_0 exp(mu t) as in a GBM. After `transform`, `cycle`
    holds c_t behind each row. `matrix` and `copula` tie the GBM shocks across
    paths; the cycles stay independent.

    Attributes
    ----------
    length : int | pd.DatetimeIndex, optional
        The length of the time series or a date index. Default is 252.
    num_paths : int, optional
        The number of paths to generate. Default is 1.
    mean : float, optional
        Constant added to every log return; keep 0. Defaults to 0.
    delta : float, optional
        The time step size (e.g., 1/252 for daily data). Default is 1/252.
    sigma : float, optional
        The volatility of the log price, per year. Default is 0.125.
    mu : float, optional
        The drift, per year: E[S_t] = S_0 exp(mu t). Default is 0.058.
    amplitude : float, optional
        The typical size of the cycle in log price (its standard deviation):
        0.15 moves the price about 15% around its trend. Default is 0.15.
    period : float, optional
        The typical length of one cycle, in units of time (years when delta
        is 1/252). Default is 4.0.
    halflife : float, optional
        How long the cycle keeps its shape, in units of time: long gives
        regular cycles, short irregular ones. Default is 3.0.
    freq : str, optional
        The frequency of the data. Default is 'D'.
    seed : int, optional
        The random seed for reproducibility. Default is None.

    Example
    -------
    >>> model = Cyclical(length=2520, num_paths=5, amplitude=0.15, period=4.0)
    >>> prices = model.transform()
    >>> cycle = model.cycle
    """

    def __init__(
        self,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        mean: float = 0,
        delta: float = 1/252,
        sigma: float = 0.125,
        mu: float = 0.058,
        amplitude: float = 0.15,
        period: float = 4.0,
        halflife: float = 3.0,
        freq: str = 'D',
        seed: int = None
    ):
        super().__init__(
            length=length,
            num_paths=num_paths,
            mean=mean,
            delta=delta,
            sigma=sigma,
            freq=freq,
            seed=seed
        )
        self.mu = mu
        self.amplitude = amplitude
        self.period = period
        self.halflife = halflife

    @_price_transform
    def transform(self, matrix: pd.DataFrame | np.ndarray = None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate cyclical GBM prices.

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

        Returns
        -------
        pd.Series | pd.DataFrame
            Prices starting one step after 100.
        """
        drift = (self.mu - 0.5 * self.sigma**2) * self.delta
        log_returns = self._noise(matrix, copula) + drift + _cycle(self)

        return self.to_pandas(self.to_prices(log_returns))


# ---------------------------------------------------------------------------
# Ingredients and combined models
#
# A seed has one random stream per ingredient (BaseSynthetic._rng): 0 the white
# noise, 1 a model's own draws (Heston's shocks, the stable draws, NARMA's
# inputs), 2 a copula's draws, 3 the cycle, 4 the jumps, 5 the OHLC bars, 6 a
# regime chain, 7 the seeds of Regimes' models. Every model draws an
# ingredient from its own stream, so one seed gives the same ingredient in every
# model, and no ingredient reuses another's numbers: Bates(seed=1) is
# Heston(seed=1)'s path with Merton(seed=1)'s jumps.
# ---------------------------------------------------------------------------


def _jumps(m) -> np.ndarray:
    """
    Merton's jumps as log steps: a Poisson number per step, each normal in log
    (n of them sum to a normal with mean n * jump_mu and variance n * var),
    less the compensator lmbda * (exp(jump_mu + var / 2) - 1) * delta, so that
    E[exp(step)] = 1 and the jumps leave the mean price unchanged. Sets
    `m.jumps`, each step's jumps in log, and their count (for OHLC bars).
    """
    rng = m._rng(4)
    count = rng.poisson(m.lmbda * m.delta, size=(m.length, m.num_paths))
    jump = count * m.jump_mu + np.sqrt(count * m.var) * rng.standard_normal(count.shape)
    m.jumps, m._jump_count = m.to_pandas(jump), count
    return jump - m.lmbda * (np.exp(m.jump_mu + 0.5 * m.var) - 1) * m.delta


def _season(m) -> np.ndarray:
    """The season's log steps, the same on every path (t from 0, in units of delta)."""
    t = m.delta * np.arange(m.length + 1).reshape(-1, 1)
    return np.diff(m.amplitude * np.cos(2 * np.pi * m.omega * (t - m.peak)), axis=0)


def _cycle(m) -> np.ndarray:
    """
    Harvey's (1989) cycle as log steps, its lift on the mean taken out, so
    that E[exp(sum of steps)] = 1. Sets `m.cycle`, the cycle behind each row.
    """
    rng = m._rng(3)
    lam = 2 * np.pi * m.delta / m.period
    rho = 0.5 ** (m.delta / m.halflife)
    shock = m.amplitude * np.sqrt(1 - rho**2)
    cycle = np.empty((m.length + 1, m.num_paths))
    # The stationary law: each path starts with its own phase and size
    cycle[0], other = rng.normal(0, m.amplitude, (2, m.num_paths))
    z = rng.standard_normal((m.length, 2, m.num_paths))
    for k in range(1, m.length + 1):
        cycle[k], other = (
            rho * (np.cos(lam) * cycle[k-1] + np.sin(lam) * other) + shock * z[k-1, 0],
            rho * (-np.sin(lam) * cycle[k-1] + np.cos(lam) * other) + shock * z[k-1, 1],
        )
    m.cycle = m.to_pandas(cycle[1:])

    # E[exp(c_t - c_0)] = exp(amplitude^2 (1 - rho^k cos(lambda k))): take it out
    k = np.arange(m.length + 1).reshape(-1, 1)
    lift = m.amplitude**2 * (1 - rho**k * np.cos(lam * k))
    return np.diff(cycle - lift, axis=0)


def _on_top(m, prices, steps) -> pd.Series | pd.DataFrame:
    """A price model's output times exp(the summed log steps of an ingredient)."""
    return m.to_pandas(prices.to_numpy().reshape(m.length, m.num_paths) * np.exp(np.cumsum(steps, axis=0)))


class _Jumps:
    """Merton's jumps on a price model: `lmbda`, `jump_mu` and `var`, as in Merton."""

    def __init__(self, *args, lmbda: float = 1.0, jump_mu: float = -0.05, var: float = 0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.lmbda = lmbda
        self.jump_mu = jump_mu
        self.var = var

    @_price_transform
    def transform(self, matrix=None, copula=None):
        """
        The engine's prices with Merton's jumps on top.

        Parameters
        ----------
        matrix : pd.DataFrame or np.array, optional
            As in the engine's `transform`.
        copula : object, optional
            As in the engine's `transform`.

        Returns
        -------
        pd.Series | pd.DataFrame
            The prices.
        """
        return _on_top(self, super().transform(matrix, copula), _jumps(self))


class _Season:
    """A fixed season on a price model: `amplitude`, `omega` and `peak`, as in Seasonal."""

    def __init__(self, *args, amplitude: float = 0.1, omega: float = 1.0, peak: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.amplitude = amplitude
        self.omega = omega
        self.peak = peak

    @_price_transform
    def transform(self, matrix=None, copula=None):
        """
        The engine's prices with Seasonal's season on top.

        Parameters
        ----------
        matrix : pd.DataFrame or np.array, optional
            As in the engine's `transform`.
        copula : object, optional
            As in the engine's `transform`.

        Returns
        -------
        pd.Series | pd.DataFrame
            The prices.
        """
        return _on_top(self, super().transform(matrix, copula), _season(self))


class _Cycle:
    """A random cycle on a price model: `amplitude`, `period` and `halflife`, as in Cyclical."""

    def __init__(self, *args, amplitude: float = 0.15, period: float = 4.0, halflife: float = 3.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.amplitude = amplitude
        self.period = period
        self.halflife = halflife

    @_price_transform
    def transform(self, matrix=None, copula=None):
        """
        The engine's prices with Cyclical's cycle on top.

        Parameters
        ----------
        matrix : pd.DataFrame or np.array, optional
            As in the engine's `transform`.
        copula : object, optional
            As in the engine's `transform`.

        Returns
        -------
        pd.Series | pd.DataFrame
            The prices.
        """
        return _on_top(self, super().transform(matrix, copula), _cycle(self))


class Bates(_Jumps, Heston):
    """
    Heston's stochastic volatility with Merton's jumps (Bates, 1996).

    Takes Heston's parameters, and Merton's `lmbda`, `jump_mu` and `var` as
    keywords. The jumps are compensated, so E[S_T] = start_value exp(rf T).
    `variance` is Heston's and `jumps` holds each step's jumps, in log;
    `matrix` and `copula` tie the price shocks across paths, and the jumps
    stay independent.

    Example
    -------
    >>> model = Bates(length=504, num_paths=5, lmbda=4, jump_mu=-0.06, var=0.03**2, seed=1)
    >>> prices = model.transform()
    """


class SeasonalHeston(_Season, Heston):
    """
    Heston's stochastic volatility around Seasonal's fixed season.

    Takes Heston's parameters, and Seasonal's `amplitude`, `omega` and `peak`
    as keywords. E[S_t] = start_value exp(rf t) times the seasonal factor.
    """


class CyclicalHeston(_Cycle, Heston):
    """
    Heston's stochastic volatility around Cyclical's random cycle.

    Takes Heston's parameters, and Cyclical's `amplitude`, `period` and
    `halflife` as keywords. E[S_t] = start_value exp(rf t); `cycle` holds the
    cycle behind each row.
    """


class SeasonalMerton(_Season, Merton):
    """
    Merton's jump diffusion around Seasonal's fixed season.

    Takes Merton's parameters, and Seasonal's `amplitude`, `omega` and `peak`
    as keywords. E[S_t] = 100 exp(mu t) times the seasonal factor.
    """


class CyclicalMerton(_Cycle, Merton):
    """
    Merton's jump diffusion around Cyclical's random cycle.

    Takes Merton's parameters, and Cyclical's `amplitude`, `period` and
    `halflife` as keywords. E[S_t] = 100 exp(mu t); `cycle` holds the cycle
    behind each row.
    """


class Regimes(BaseSynthetic):
    """
    Prices that switch between price models over time (Hamilton, 1989).

    Note
    ----
    Each regime's model runs over the whole horizon in the background, on the
    same dates and paths; each step keeps the log return of the regime active
    at that step, chained from 100. So the price never gaps at a switch, and
    Heston's variance and a cycle keep running while their regime is off
    (Haas et al., 2004). `matrix` and `copula` can switch too: on a step in
    regime k, the paths' shocks, and the OHLC bridge's, follow k's
    (Rodriguez, 2007; Okimoto, 2008).

    The regimes follow a chain: a spell in a regime lasts a geometric number
    of steps with mean `durations[name]` (a Markov chain), or a draw from a
    law (semi-Markov), then moves on as `switch` says. Or `schedule` fixes the
    regime of each step. After `transform`, `regime` holds the regime of each
    step (the truth, which a strategy must never see) and `models` the models
    that ran, with their `variance`, `jumps` or `cycle`.

    Attributes
    ----------
    models : dict
        {name: price model}: GeometricBrownianMotion, Heston, Merton,
        LevyStable, Seasonal, Cyclical or a combined model, all with the same
        `delta`. Their length, num_paths, freq and seed are not used.
    durations : dict, optional
        {name: expected spell, in steps, at least 1}: a Markov chain, which
        stays with probability 1 - 1/d. Or {name: law}, whose
        `rvs(random_state=)` gives whole steps, at least 1 (a semi-Markov
        chain, such as regular spells).
    switch : array-like, optional
        K x K, in the order of `models` (a DataFrame by its labels): where a
        spell goes when it ends (zero diagonal, rows summing to 1). Default:
        any other regime, equally likely.
    schedule : array-like, optional
        The regime name of each step, instead of a chain (another Regimes'
        `regime` works as is). Not with `durations`.
    start : str, optional
        The first regime. Default: drawn from the long-run shares, so a Markov
        chain starts in its stationary law (a semi-Markov one nearly: its
        first spell is not length-biased).
    shared : bool, optional
        One chain for every path (a market-wide regime), or one per path
        (independent scenarios; then no `matrix` or `copula`). Default True.
    length, num_paths, freq, seed : optional
        As in the other models. Each regime's model gets its own seed from
        `seed`.

    Example
    -------
    >>> market = Regimes(
    ...     {'calm': GeometricBrownianMotion(sigma=0.10), 'crash': Merton(sigma=0.30, lmbda=25)},
    ...     durations={'calm': 250, 'crash': 10}, length=2520, num_paths=2, seed=1,
    ... )
    >>> prices = market.transform(copula={'calm': gaussian, 'crash': clayton})
    >>> market.regime.value_counts()
    """

    def __init__(
        self,
        models: dict,
        durations: dict = None,
        switch=None,
        schedule=None,
        start: str = None,
        shared: bool = True,
        length: int | pd.DatetimeIndex = 252,
        num_paths: int = 1,
        freq: str = 'D',
        seed: int = None
    ):
        prices = (GeometricBrownianMotion, Heston, Merton, LevyStable, Seasonal, Cyclical)
        if not models or not all(isinstance(m, prices) for m in models.values()):
            raise ValueError("Regimes takes {name: price model}, at least one.")
        deltas = {m.delta for m in models.values()}
        if len(deltas) > 1:
            raise ValueError(f"Every regime's model needs the same delta, not {sorted(deltas)}.")
        if (durations is None) == (schedule is None):
            raise ValueError("Pass durations (a chain) or a schedule, one of the two.")
        super().__init__(length=length, num_paths=num_paths, delta=deltas.pop(), freq=freq, seed=seed)
        K = len(models)
        if durations is not None:
            if set(durations) != set(models):
                raise ValueError("durations needs one entry per regime.")
            if any(not 1 <= (d.mean() if hasattr(d, 'rvs') else d) < np.inf for d in durations.values()):
                raise ValueError(
                    "A duration, or a law's mean, is a finite number of steps, at least 1 (a schedule fixes the regimes)."
                )
        if switch is None:
            switch = np.ones((1, 1)) if K == 1 else (1 - np.eye(K)) / (K - 1)
        if isinstance(switch, pd.DataFrame):
            switch = switch.reindex(index=list(models), columns=list(models))  # by name; a missing one fails below
        switch = np.asarray(switch, dtype=float)
        if (switch.shape != (K, K) or (switch < 0).any() or not np.allclose(switch.sum(axis=1), 1)
                or (K > 1 and np.diag(switch).any())):
            raise ValueError("switch is K x K in the order of models: rows summing to 1, a zero diagonal.")
        if start is not None and start not in models:
            raise ValueError(f"start {start!r} is not a regime.")
        self.models = dict(models)
        self.durations = durations
        self.switch = switch
        self.schedule = schedule
        self.start = start
        self.shared = shared

    # #### The chain #### #

    def _duration(self, name) -> float:
        d = self.durations[name]
        return d.mean() if hasattr(d, 'rvs') else float(d)

    @property
    def shares(self) -> pd.Series | None:
        """Long-run share of time in each regime: nu_k E[D_k], nu the stationary law of `switch`."""
        if self.durations is None:
            return None
        K = len(self.models)
        a = np.vstack([self.switch.T - np.eye(K), np.ones(K)])
        nu = np.linalg.lstsq(a, np.r_[np.zeros(K), 1.0], rcond=None)[0]
        w = np.clip(nu, 0, None) * np.array([self._duration(name) for name in self.models])
        return pd.Series(w / w.sum(), index=list(self.models))

    @property
    def transition(self) -> pd.DataFrame | None:
        """A Markov chain's one-step transition matrix: diag(1 - 1/d) + diag(1/d) switch."""
        if self.durations is None or any(hasattr(d, 'rvs') for d in self.durations.values()):
            return None
        leave = 1 / np.array([self._duration(name) for name in self.models])
        return pd.DataFrame(
            np.diag(1 - leave) + leave[:, None] * self.switch, index=list(self.models), columns=list(self.models)
        )

    @property
    def params(self) -> pd.DataFrame:
        """Each regime's model and parameters, with its expected duration and long-run share."""
        shares = self.shares
        rows = {}
        for name, m in self.models.items():
            row = {'model': type(m).__name__, 'sigma': m.sigma, 'delta': m.delta}
            row.update({k: v for k, v in vars(m).items() if not k.startswith('_') and np.isscalar(v)})
            if shares is not None:
                row.update(duration=self._duration(name), share=shares[name])
            rows[name] = row
        return pd.DataFrame(rows)

    def _chain(self, rng) -> np.ndarray:
        names, K, n = list(self.models), len(self.models), self.length
        k = names.index(self.start) if self.start is not None else rng.choice(K, p=self.shares.to_numpy())
        out = np.empty(n, dtype=np.int64)
        t = 0
        while t < n:
            d = self.durations[names[k]]
            if hasattr(d, 'rvs'):
                d = d.rvs(random_state=rng)
                if d < 1 or d != int(d):
                    raise ValueError("A duration law must give whole numbers of steps, at least 1.")
            else:
                d = rng.geometric(1 / d)
            out[t:t + int(d)] = k
            t += int(d)
            k = rng.choice(K, p=self.switch[k])
        return out

    def _labels(self) -> np.ndarray:
        """The regime index of each step and path (T x N)."""
        if self.schedule is not None:
            codes = pd.Index(list(self.models)).get_indexer(np.asarray(self.schedule))
            if codes.shape != (self.length,) or (codes < 0).any():
                raise ValueError("schedule needs one regime name per step.")
            return np.repeat(codes[:, None].astype(np.int64), self.num_paths, axis=1)
        rng = self._rng(6)  # the chain's own stream
        if self.shared:
            return np.repeat(self._chain(rng)[:, None], self.num_paths, axis=1)
        return np.column_stack([self._chain(rng) for _ in range(self.num_paths)])

    # #### The prices #### #

    def _dependence(self, name, matrix, copula) -> tuple:
        """Regime `name`'s matrix and copula: the one for every regime, or its entry in a dict."""
        out = []
        for x in (matrix, copula):
            if isinstance(x, dict):
                if set(x) - set(self.models):
                    raise ValueError(f"Unknown regimes: {sorted(set(x) - set(self.models))}.")
                x = x.get(name)
            out.append(x)
        return tuple(out)

    def _run(self, k, name, matrix, copula) -> np.ndarray:
        """Regime k's model, run over the whole horizon on its own seed: its log returns (T x N)."""
        m = copy.copy(self.models[name])
        m.__dict__.pop('white_noise', None)
        m._length, m._num_paths = self.index, self.num_paths
        m._seed = None if self.seed is None else int(
            np.random.SeedSequence(self.seed, spawn_key=(7, k)).generate_state(1)[0]
        )
        self.models[name] = m
        prices = m.transform(*self._dependence(name, matrix, copula)).to_numpy().reshape(m.length, -1)
        start = np.full((1, m.num_paths), getattr(m, 'start_value', 100.0))
        return np.diff(np.log(np.vstack([start, prices])), axis=0)

    @_price_transform
    def transform(self, matrix=None, copula=None) -> pd.Series | pd.DataFrame:
        """
        Generate regime-switching prices.

        Parameters
        ----------
        matrix : pd.DataFrame or np.array, or dict, optional
            One correlation matrix for every regime, or {name: matrix} to
            switch the dependence with the regime (a regime left out has
            independent paths).
        copula : object or dict, optional
            One copula for every regime, as in the other models, or
            {name: copula}. A regime takes a matrix or a copula, not both.

        Returns
        -------
        pd.Series | pd.DataFrame
            Prices starting one step after 100.
        """
        if not self.shared and (matrix is not None or copula is not None):
            raise ValueError("With one chain per path, paths in different regimes cannot share a matrix or copula.")
        names = list(self.models)
        self._lab = self._labels()
        returns = np.stack([self._run(k, name, matrix, copula) for k, name in enumerate(names)])
        self.regime = (
            pd.Series(pd.Categorical.from_codes(self._lab[:, 0], names), index=self.index, name='regime')
            if self.shared or self.num_paths == 1
            else self.to_pandas(self._lab).apply(lambda c: pd.Categorical.from_codes(c, names))
        )
        return self.to_pandas(self.to_prices(np.take_along_axis(returns, self._lab[None], axis=0)[0]))


def _intraday(m):
    """
    Each step's diffusion variance, its jumps, their count and one jump's
    variance in log (T x N), after `transform`: what the OHLC bridge needs so
    that the open does not predict the rest of the step. With regimes, each
    step's come from its regime's model.
    """
    if isinstance(m, Regimes):
        parts = zip(*(_intraday(r) for r in m.models.values()))
        return tuple(np.take_along_axis(np.stack(p), m._lab[None], axis=0)[0] for p in parts)
    if isinstance(m, LevyStable):
        raise ValueError("ohlc needs each step's variance; LevyStable's stable steps have none.")
    shape = (m.length, m.num_paths)
    if isinstance(m, Heston):
        var = m.variance.to_numpy().reshape(shape) * m.delta
    else:
        var = np.full(shape, m.sigma**2 * m.delta)
    if isinstance(m, (Cyclical, _Cycle)):
        # The cycle's own shock, of variance amplitude^2 (1 - rho^2) per step
        var = var + m.amplitude**2 * (1 - 0.5 ** (2 * m.delta / m.halflife))
    if isinstance(m, (Merton, _Jumps)):
        return var, m.jumps.to_numpy().reshape(shape), m._jump_count, np.full(shape, m.var)
    return var, np.zeros(shape), np.zeros(shape, dtype=int), np.zeros(shape)


def _normals(m, slices, rng, matrix, copula) -> np.ndarray:
    """`slices` normal draws per step and path (T x slices x N), as dependent across paths as the model's shocks."""
    if copula is not None:
        z = norm.ppf(m._copula_uniforms(copula, m.length * slices, rng, matrix))
    else:
        z = rng.standard_normal((m.length * slices, m.num_paths))
        if matrix is not None:
            z = m.cholesky_transform(z, matrix)
    return z.reshape(m.length, slices, m.num_paths)


def _bars(m, prices, matrix, copula, overnight, slices=8):
    """
    Open, high, low and close bars around a price model's closes (its `ohlc`
    argument). Each step's log move is a Brownian bridge, in the step's own
    variance-time, from the previous close to this one: the open is the bridge
    at the `overnight` share of the step, and the high and low are its exact
    maximum and minimum over the session, drawn on `slices`. The bridge uses
    each model's own variance per step and places each jump at its own random
    time, so the open does not predict the rest of the step. Its draws come
    from the model's stream 5, with the model's `matrix` or `copula`. The
    closes are the model's, unchanged.
    """
    if not 0 <= overnight < 1:
        raise ValueError("ohlc (the overnight share) must be in [0, 1).")
    var, jumps, count, jump_var = _intraday(m)
    shape = (m.length, m.num_paths)
    rng = m._rng(5)  # the bars' own stream
    if isinstance(m, Regimes) and (matrix is not None or copula is not None):
        # Each step's draws follow its regime's matrix or copula (one chain for all paths)
        z = np.stack([_normals(m, slices, rng, *m._dependence(name, matrix, copula)) for name in m.models])
        z = z[m._lab[:, 0], np.arange(m.length)]
    else:
        z = _normals(m, slices, rng, matrix, copula)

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
    c0 = np.vstack([np.full((1, m.num_paths), np.log(getattr(m, 'start_value', 100.0))), c1[:-1]])
    end = c1 - jumps
    after = 1 + rng.integers(0, slices, shape)  # the slice whose end the session's jumps land on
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
            high = np.maximum(high, (a + b + np.sqrt((b - a)**2 - 2 * tau * np.log(rng.random(shape)))) / 2)
            low = np.minimum(low, (a + b - np.sqrt((b - a)**2 - 2 * tau * np.log(rng.random(shape)))) / 2)
        previous, p = point, t
    o, c = np.exp(opened), prices.to_numpy(dtype=float).reshape(shape)
    # The high and low hold the open and close; this makes it exact after rounding
    bars = dict(
        Open=o,
        High=np.maximum(np.exp(high), np.maximum(o, c)),
        Low=np.minimum(np.exp(low), np.minimum(o, c)),
    )
    return pd.concat({**{f: m.to_pandas(v) for f, v in bars.items()}, 'Close': prices}, axis=1)
