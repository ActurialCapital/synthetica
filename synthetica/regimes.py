import copy

import numpy as np
import pandas as pd

from .base import CHAIN, REGIME_SEEDS, PriceModel


def _mean(d) -> float:
    """A spell's mean in steps: a number, or a law's mean."""
    with np.errstate(divide="ignore", invalid="ignore"):  # scipy divides by 0 for a one-point law, randint(5, 6)
        return d.mean() if hasattr(d, 'rvs') else float(d)


class Regimes(PriceModel):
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
    (Rodriguez, 2007; Okimoto, 2008): pass `transform` one matrix or copula
    for every regime, or {name: matrix} or {name: copula} (a regime left out
    has independent paths; a regime takes a matrix or a copula, not both).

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
        if not models or not all(isinstance(m, PriceModel) and not isinstance(m, Regimes) for m in models.values()):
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
            if any(not 1 <= _mean(d) < np.inf for d in durations.values()):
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
        return _mean(self.durations[name])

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
        rng = self._rng(CHAIN)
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
            np.random.SeedSequence(self.seed, spawn_key=(REGIME_SEEDS, k)).generate_state(1)[0]
        )
        self.models[name] = m
        return m._steps(*self._dependence(name, matrix, copula))

    def _steps(self, matrix, copula) -> np.ndarray:
        """Each step's log return from its regime's model; sets `regime`."""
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
        return np.take_along_axis(returns, self._lab[None], axis=0)[0]

    def _intraday(self) -> tuple:
        """What the OHLC bridge needs (PriceModel._intraday), each step's from its regime's model."""
        parts = zip(*(m._intraday() for m in self.models.values()))
        return tuple(np.take_along_axis(np.stack(p), self._lab[None], axis=0)[0] for p in parts)

    def _bar_normals(self, slices, rng, matrix, copula) -> np.ndarray:
        if matrix is None and copula is None:
            return super()._bar_normals(slices, rng, None, None)
        # Each step's draws follow its regime's matrix or copula (one chain for all paths)
        draw = super()._bar_normals
        z = np.stack([draw(slices, rng, *self._dependence(name, matrix, copula)) for name in self.models])
        return z[self._lab[:, 0], np.arange(self.length)]
