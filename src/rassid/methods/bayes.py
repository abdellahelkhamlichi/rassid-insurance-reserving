"""The changing settlement rate model of Meyers (2019), the best published answer to "are 90% intervals honest?".

log(paid) at accident year w and lag d is normal around: log premium + loss ratio + year effect + lag effect x speed-up of year w.
Optional: needs `pip install rassid[bayes]`. Results are stored in artifacts/evidence, so nothing else depends on it.
"""

from __future__ import annotations

import numpy as np

N = 10


def _model(y, premium):
    import pymc as pm
    import pytensor.tensor as pt

    w, d = np.array([(i, j) for i in range(N) for j in range(N - i)]).T
    with pm.Model() as model:
        observed, log_premium = pm.Data("y", y), pm.Data("log_premium", premium)
        year = pm.Normal("year", 0, 3.162, shape=N - 1)
        lag = pm.Normal("lag", 0, 3.162, shape=N - 1)
        ratio = pm.Normal("ratio", -0.4, 3.162)
        speed = pm.Normal("speed", 0, 0.05)
        a = pm.Uniform("a", 0, 1, shape=N)
        sigma = pt.sqrt(pt.cumsum(a[::-1])[::-1])          # variance decreases with development
        level = log_premium + ratio + pt.concatenate([[0.0], year])
        pattern = pt.concatenate([lag, [0.0]])
        pm.Normal("likelihood", level[w] + pattern[d] * (1 - speed) ** w, sigma[d], observed=observed)
    return model


def _summary(trace, premium, latest, rng) -> np.ndarray:
    """Simulated total paid at the last lag: the oldest year is known, the others are drawn."""
    post = trace.posterior
    flat = {k: post[k].to_numpy().reshape(-1, *post[k].shape[2:]) for k in ("year", "ratio", "a")}
    centre = premium[None, 1:] + flat["ratio"][:, None] + flat["year"]
    return latest + np.exp(centre + np.sqrt(flat["a"][:, -1])[:, None] * rng.standard_normal(centre.shape)).sum(1)


def settlement_rate(paid: np.ndarray, premium: np.ndarray, draws: int = 1500, tune: int = 1000, chains: int = 2, seed: int = 1,
                    progress=None) -> tuple[np.ndarray, np.ndarray]:
    """Quantiles of the total paid at lag 10 for each triangle, and the share of divergent draws."""
    import nutpie

    from rassid.intervals import LEVELS

    w, d = np.array([(i, j) for i in range(N) for j in range(N - i)]).T
    y = np.log(np.maximum(paid[:, w, d], 1))
    log_premium = np.log(premium)
    compiled = nutpie.compile_pymc_model(_model(y[0], log_premium[0]))
    quantiles, trouble = np.empty((len(paid), len(LEVELS))), np.empty(len(paid))
    for t in range(len(paid)):
        trace = nutpie.sample(compiled.with_data(y=y[t], log_premium=log_premium[t]), draws=draws, tune=tune, chains=chains, cores=2,
                              seed=seed + t, target_accept=0.95, progress_bar=False)
        rng = np.random.default_rng([seed, t])
        quantiles[t] = np.quantile(_summary(trace, log_premium[t], paid[t, 0, N - 1], rng), LEVELS)
        trouble[t] = float(trace.sample_stats["diverging"].mean())
        if progress:
            progress(t)
    return quantiles, trouble
