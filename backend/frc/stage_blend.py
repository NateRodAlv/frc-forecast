"""NEW. Season-stage blend: match win odds during a season, from every rating model at once, with weights that change
as the season goes on. Early on, models that start from a preseason forecast deserve more trust; later, models built on
this season's matches do. It only changes in-season match probabilities, never team strengths or preseason forecasts.

    logit p = sum over models i and stage signals j of  w[i,j] x logit p_i x f_j

f = 1, exp(-n/8), exp(-n/30), exp(-e/4), is_playoff, where n / e are the average matches the six teams have already
played this season / at this event. Every input is known before the match, and swapping red and blue swaps p."""
import math
from collections import Counter

import numpy as np
from scipy.optimize import minimize

from . import ratings

L2 = 3e-4
MIN_ROWS = 500


def stage_features(data):
    """{match key: (year, red_won or None for a tie, f)} in the order the rating models see the matches."""
    out, season, event = {}, Counter(), Counter()
    year = ev = None
    for y, e, m in ratings.chronological_matches(data):
        if e["type"] == 99:
            continue
        if y != year:
            season.clear()
            year = y
        if e["key"] != ev:
            event.clear()
            ev = e["key"]
        teams = m["red"] + m["blue"]
        n = sum(season[t] for t in teams) / len(teams)
        k = sum(event[t] for t in teams) / len(teams)
        f = (1.0, math.exp(-n / 8), math.exp(-n / 30), math.exp(-k / 4), float(m["lvl"] != "qm"))
        out[m["key"]] = (y, None if m["rs"] == m["bs"] else float(m["rs"] > m["bs"]), f)
        for t in teams:
            season[t] += 1
            event[t] += 1
    return out


def _matrix(preds, members, keys, feats):
    L = np.column_stack([ratings._logit(np.array([preds[n].get(k, 0.5) for k in keys])) for n in members])
    F = np.array([feats[k][2] for k in keys])
    return np.einsum("ni,nj->nij", L, F).reshape(len(keys), -1)


def apply(model, preds, keys, feats):
    """P(red wins) for `keys` from a fitted blend and the member models' probabilities."""
    X = _matrix(preds, model["members"], keys, feats)
    return 1.0 / (1.0 + np.exp(-np.clip(X @ np.asarray(model["weights"]), -30, 30)))


def metrics(p, y):
    q = np.clip(p, 1e-4, 1 - 1e-4)
    return {"logloss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))), "brier": float(np.mean((p - y) ** 2)),
            "acc": float(np.mean((p > 0.5) == (y == 1.0))), "n": int(len(y))}


def _fit(X, y):
    def loss(w):
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        return float(np.mean(np.logaddexp(0, z) - y * z) + L2 * w @ w), X.T @ (p - y) / len(y) + 2 * L2 * w

    res = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return [float(v) for v in res.x]


def build(data, preds, test_years):
    """Fit on seasons before `test_years` and score on them (that score decides whether the blend is used), then refit
    on all of `data`. Pass only seasons before the one being forecast. Returns None when there is too little data."""
    feats = stage_features(data)
    members = sorted(preds)
    decided = [(k, v) for k, v in feats.items() if v[1] is not None]
    train = [k for k, v in decided if v[0] < min(test_years)]
    test = [k for k, v in decided if v[0] in test_years]
    if len(train) < MIN_ROWS or len(test) < MIN_ROWS or len(members) < 2:
        return None
    w = _fit(_matrix(preds, members, train, feats), np.array([feats[k][1] for k in train]))
    model = {"members": members, "weights": w, "gate_weights": w}
    model["test"] = metrics(apply(model, preds, test, feats), np.array([feats[k][1] for k in test]))
    # the score above is out of sample; the weights actually used are then refitted on every season we have
    model["weights"] = _fit(_matrix(preds, members, train + test, feats), np.array([feats[k][1] for k in train + test]))
    keys = list(feats)
    model["preds"] = dict(zip(keys, (float(v) for v in apply(model, preds, keys, feats))))
    return model
