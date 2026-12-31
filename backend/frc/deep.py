"""NEW. Deep match model: a small neural network that looks at the six robots, not just two alliance totals.

Before every match it gathers, for each of the six teams, what is known at that moment (every rating model's number,
how unsure the Kalman filter is, recent over/under-performance, matches played, record, age, preseason forecast).
The same little network reads each team, the three readings of an alliance are combined (sum and best), and a second
network compares red with blue. Swapping red and blue swaps the odds exactly. A direct "skip" path carries the
season-stage blend's inputs, so the network only has to learn what that blend misses.

Everything is causal: a match's inputs come only from matches played before it. Plain numpy, fixed random seeds."""
import math
from collections import Counter, defaultdict, deque

import numpy as np

from . import phases, ratings, stage_blend
from .kalman import Kalman

RATERS = ("elo", "epa_seeded", "pridge_seeded", "dpr_seeded", "ropr", "bt")     # per-team numbers, besides the Kalman filter's


def _rater_strengths(data, name, params, keys):
    """Each of the six teams' current strength, according to rating model `name`, before every match in `keys`."""
    model = ratings.MODELS[name](**params)
    out = {}

    def hook(y, e, m, p):
        out[m["key"]] = [model.strength(t) for t in m["red"] + m["blue"]]

    ratings.run(model, data, on_match=hook)
    return np.array([out.get(k, [0.0] * 6) for k in keys], dtype=np.float32)


def team_table(data, params=None):
    """One row per non-offseason match: teams (n, 6, F), context (n, C), antisymmetric extras (n, A)."""
    params = params or {}
    seeds = (data.get("seeds") or {}).get("seeds", {})
    rookie = data.get("rookie") or {}
    kp = params.get("kalman_seeded") or ratings.GRID_SEEDED["kalman_seeded"][0]
    K = Kalman(**kp)
    keys, years, won, T, C, A = [], [], [], [], [], []
    recent = defaultdict(lambda: deque(maxlen=4))
    season, record, margin, start, best, events = Counter(), Counter(), Counter(), {}, {}, Counter()
    at_event, series = Counter(), Counter()
    here = defaultdict(lambda: [0.0, 0.0, 0.0])                 # this event: margin, own score, opponents' score
    wins_here = Counter()
    state = {"year": None, "event": None, "last": None}

    def settle():
        if state["last"] is None:
            return
        red, blue, mu, res, win, sk, scores = state["last"]
        if scores is not None:
            for side, own, opp in ((red, scores[0], scores[1]), (blue, scores[1], scores[0])):
                for t in side:
                    h_ = here[t]
                    h_[0] += own - opp
                    h_[1] += own - 1.0
                    h_[2] += opp - 1.0
            for t in red:
                wins_here[t] += win
            for t in blue:
                wins_here[t] -= win
        if res is not None:
            for t in red:
                recent[t].append(res - mu)
                margin[t] += res
            for t in blue:
                recent[t].append(mu - res)
                margin[t] -= res
        for t in red:
            record[t] += win
        for t in blue:
            record[t] -= win
        series[sk] += win

    def hook(y, e, m, p):
        settle()
        red, blue = m["red"], m["blue"]
        if y != state["year"]:
            state["year"] = y
            for d_ in (recent, season, record, margin, start, best, events):
                d_.clear()
        if e["key"] != state["event"]:
            if state["event"] is not None:
                for t in at_event:                          # best single-event form so far this season
                    best[t] = max(best.get(t, -9.0), K.m.get(t, 0.0))
                    events[t] += 1
            state["event"] = e["key"]
            at_event.clear()
            series.clear()
            here.clear()
            wins_here.clear()
        mu, var = K.margin_var(red, blue)
        sd = math.sqrt(var)
        rows = []
        for slot, t in enumerate(red + blue):
            i = K.idx[t]
            x, v = float(K.x[i]), math.sqrt(max(float(K.P[i, i]), 0.0))
            start.setdefault(t, x)
            n = season[t]
            seed = seeds.get(y, {}).get(t)
            ry = rookie.get(t)
            r = recent[t]
            rows.append([x, v, x - start[t], best.get(t, x) - x, sum(r) / len(r) if r else 0.0, r[-1] if r else 0.0,
                         math.log1p(n), math.log1p(at_event[t]), min(events[t], 4),
                         record[t] / (n + 2.0), margin[t] / (n + 2.0),
                         seed if seed is not None else 0.0, float(seed is None),
                         min(max(y - ry, 0), 25) / 10.0 if ry else 0.5,
                         *[h_ / (at_event[t] + 2.0) for h_ in here.get(t, (0.0, 0.0, 0.0))],
                         wins_here[t] / (at_event[t] + 2.0),
                         # in playoffs TBA lists an alliance as captain, first pick, second pick
                         float(m["lvl"] != "qm" and slot % 3 == 0), float(m["lvl"] != "qm" and slot % 3 == 1)])
        T.append(rows)
        playoff = m["lvl"] != "qm"
        done = sum(season[t] for t in red + blue) / 6.0
        C.append([sd, float(playoff), float(m["lvl"] == "f"), math.exp(-done / 8), math.exp(-done / 30),
                  math.exp(-sum(at_event[t] for t in red + blue) / 24.0), float(e["type"] == 0), float(e["type"] in (1, 2, 5)),
                  float(e["type"] in (3, 4))])
        sk = (m["lvl"], m["set"], frozenset(red), frozenset(blue))
        rk = (m["lvl"], m["set"], frozenset(blue), frozenset(red))
        lead = float(series[sk] - series[rk]) if playoff else 0.0       # wins so far in this playoff series
        A.append([mu / sd, mu, lead])
        keys.append(m["key"])
        years.append(y)
        won.append(None if m["rs"] == m["bs"] else float(m["rs"] > m["bs"]))
        res = (m["rs"] - m["bs"]) / K.S if K.S > 0 else None
        state["last"] = (red, blue, mu, res, (m["rs"] > m["bs"]) - (m["rs"] < m["bs"]), sk,
                         (m["rs"] / K.S, m["bs"] / K.S) if K.S > 0 else None)
        for t in red + blue:
            season[t] += 1
            at_event[t] += 1

    ratings.run(K, data, on_match=hook)
    T = np.array(T, dtype=np.float32)
    extra = []
    for name in RATERS:
        p = params.get(name) or (ratings.GRID.get(name) or ratings.GRID_SEEDED[name])[0]
        extra.append(_rater_strengths(data, name, p, keys))
    T = np.concatenate([T] + [e[:, :, None] for e in extra], axis=2)
    ph_teams, ph_anti = phases.team_phases(data, keys, kp)
    return {"phase": ph_teams, "phase_anti": ph_anti, "keys": keys, "year": np.array(years), "won": np.array([np.nan if w is None else w for w in won]),
            "teams": T, "ctx": np.array(C, dtype=np.float32), "anti": np.array(A, dtype=np.float32)}


def skip_inputs(table, data, preds):
    """Direct inputs: the season-stage blend's (rating logits x stage signals) plus the Kalman margin and series lead."""
    feats = stage_blend.stage_features(data)
    members = sorted(preds)
    S = stage_blend._matrix(preds, members, table["keys"], feats)
    return np.concatenate([S, table["anti"]], axis=1).astype(np.float32), members


class Net:
    """logit = h(red, blue) - h(blue, red) + skip . w, where each alliance is sum and max of a shared team encoder."""

    def __init__(self, n_team, n_ctx, n_skip, seed=0, hidden=32, emb=12, head=24):
        rng = np.random.default_rng(seed)
        init = lambda a, b, s=1.0: (rng.normal(0, s / math.sqrt(a), (a, b))).astype(np.float32)  # noqa
        self.p = {"W1": init(n_team, hidden), "b1": np.zeros(hidden, np.float32), "W2": init(hidden, emb),
                  "b2": np.zeros(emb, np.float32), "H1": init(4 * emb + n_ctx, head), "c1": np.zeros(head, np.float32),
                  "H2": init(head, 1, 0.1), "w": np.zeros(n_skip, np.float32)}
        self.rng = rng

    def forward(self, T, C, S, train=False, drop=0.0):
        p, n = self.p, len(T)
        h1 = np.maximum(T @ p["W1"] + p["b1"], 0)                      # (n, 6, hidden)
        if train and drop:
            h1 *= (self.rng.random(h1.shape) >= drop).astype(np.float32) / (1 - drop)
        e = np.maximum(h1 @ p["W2"] + p["b2"], 0)                      # (n, 6, emb)
        red, blue = e[:, :3], e[:, 3:]
        ar = np.concatenate([red.sum(1), red.max(1)], 1)
        ab = np.concatenate([blue.sum(1), blue.max(1)], 1)
        X = np.concatenate([np.concatenate([ar, ab, C], 1), np.concatenate([ab, ar, C], 1)], 0)
        g = np.maximum(X @ p["H1"] + p["c1"], 0)
        o = (g @ p["H2"])[:, 0]
        z = o[:n] - o[n:] + S @ p["w"]
        return (z, (T, h1, e, red, blue, X, g, S)) if train else z

    def backward(self, cache, dz):
        p = self.p
        T, h1, e, red, blue, X, g, S = cache
        n, m = len(T), p["W2"].shape[1]
        G = {"w": S.T @ dz}
        do = np.concatenate([dz, -dz])[:, None]
        G["H2"] = g.T @ do
        dg = do @ p["H2"].T * (g > 0)
        G["H1"], G["c1"] = X.T @ dg, dg.sum(0)
        dX = dg @ p["H1"].T
        dar = dX[:n, :2 * m] + dX[n:, 2 * m:4 * m]
        dab = dX[:n, 2 * m:4 * m] + dX[n:, :2 * m]
        de = np.empty_like(e)
        for half, d_, sl in ((red, dar, slice(0, 3)), (blue, dab, slice(3, 6))):
            top = half == half.max(1, keepdims=True)
            top = top / top.sum(1, keepdims=True)
            de[:, sl] = d_[:, None, :m] + d_[:, None, m:] * top
        de *= e > 0
        G["W2"], G["b2"] = np.einsum("nsk,nsm->km", h1, de), de.sum((0, 1))
        dh = de @ p["W2"].T * (h1 > 0)
        G["W1"], G["b1"] = np.einsum("nsf,nsk->fk", T, dh), dh.sum((0, 1))
        return G

    def fit(self, T, C, S, y, epochs=14, batch=512, lr=3e-3, decay=3e-2, drop=0.1, w0=None):
        if w0 is not None:
            self.p["w"] = np.array(w0, dtype=np.float32)
        mom = {k: np.zeros_like(v) for k, v in self.p.items()}
        sq = {k: np.zeros_like(v) for k, v in self.p.items()}
        n, step = len(y), 0
        total = epochs * max(1, n // batch)
        for _ in range(epochs):
            order = self.rng.permutation(n)
            for a in range(0, max(1, n - batch + 1), batch):
                i = order[a:a + batch]
                z, cache = self.forward(T[i], C[i], S[i], train=True, drop=drop)
                dz = ((1 / (1 + np.exp(-np.clip(z, -30, 30))) - y[i]) / len(i)).astype(np.float32)
                G = self.backward(cache, dz)
                step += 1
                rate = lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(step / total, 1.0))))
                for k, v in self.p.items():
                    mom[k] = 0.9 * mom[k] + 0.1 * G[k]
                    sq[k] = 0.99 * sq[k] + 0.01 * G[k] ** 2
                    shrink = decay if v.ndim == 2 and k != "w" else 3e-4
                    v -= rate * (mom[k] / (1 - 0.9 ** step) / (np.sqrt(sq[k] / (1 - 0.99 ** step)) + 1e-8) + shrink * v)
        return self


def with_phases(table, skip):
    """The same table and skip inputs with the match-phase ratings added."""
    return ({**table, "teams": np.concatenate([table["teams"], table["phase"]], axis=2)},
            np.concatenate([skip, table["phase_anti"]], axis=1))


def fit_predict(table, skip, train_mask, pred_mask, seeds=3, **kw):
    """Train on `train_mask` rows (ties dropped), return red-win probabilities for `pred_mask` rows."""
    tr = train_mask & ~np.isnan(table["won"])
    T, C, S = table["teams"], table["ctx"], skip
    scale = lambda x, axes: (x[tr].mean(axes), x[tr].std(axes) + 1e-6)  # noqa
    tm, ts = scale(T, (0, 1))
    cm, cs = scale(C, 0)
    ss = S[tr].std(0) + 1e-6                                           # no centring: keeps red/blue symmetry
    norm = lambda m: (np.clip((T[m] - tm) / ts, -6, 6), (C[m] - cm) / cs, S[m] / ss)  # noqa
    Xt, y = norm(tr), table["won"][tr].astype(np.float32)
    w0 = stage_blend._fit(Xt[2], y)
    Xp = norm(pred_mask)
    out = np.zeros(int(pred_mask.sum()))
    for s in range(seeds):
        net = Net(T.shape[2], C.shape[1], S.shape[1], seed=s).fit(*Xt, y, w0=w0, **kw)
        z = np.concatenate([net.forward(*[a[i:i + 4096] for a in Xp]) for i in range(0, len(out), 4096)]) if len(out) else out
        out += 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    return out / seeds


# ---------------------------------------------------------------- walk-forward evaluation of every in-season approach
INSEASON = [("stage", "Season-stage blend"), ("state", "Blend + Kalman state"), ("gbm", "Boosted-tree stacker"),
            ("mlp", "Plain neural stacker"), ("deep", "Six-robot neural net"),
            ("phase", "Six-robot net + match phases")]
TRAIN_SEASONS = 8          # each season's models learn from this many seasons before it


def flat_inputs(table, skip):
    """(antisymmetric, symmetric) columns: alliance sums and maxima of the team features, for the flat models."""
    T = table["teams"]
    red = np.concatenate([T[:, :3].sum(1), T[:, :3].max(1)], 1)
    blue = np.concatenate([T[:, 3:].sum(1), T[:, 3:].max(1)], 1)
    return (np.concatenate([red - blue, skip], 1).astype(np.float32),
            np.concatenate([red + blue, table["ctx"]], 1).astype(np.float32))


def season_predictions(table, skip, year, log=lambda *a: None):
    """{model: red-win probability for every row of season `year`}, each model trained only on earlier seasons."""
    import warnings
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier
    yrs, won = table["year"], table["won"]
    past = sorted(set(yrs[yrs < year].tolist()))[-TRAIN_SEASONS:]
    tr = np.isin(yrs, past) & ~np.isnan(won)
    te = yrs == year
    if tr.sum() < 2000 or not te.any():
        return None
    y = won[tr].astype(float)
    n_stage = skip.shape[1] - table["anti"].shape[1]
    A, S = flat_inputs(table, skip)
    out = {}
    # "stage" is fitted exactly as in stage_blend; "state" adds the alliance summaries (scaled, so one penalty fits all)
    for name, M, scale in (("stage", skip[:, :n_stage], 1.0), ("state", A, A[tr].std(0) + 1e-9)):
        w = np.array(stage_blend._fit(M[tr] / scale, y))
        out[name] = 1.0 / (1.0 + np.exp(-np.clip((M[te] / scale) @ w, -30, 30)))
    X = np.concatenate([np.concatenate([A[tr], S[tr]], 1), np.concatenate([-A[tr], S[tr]], 1)])
    yy = np.concatenate([y, 1 - y])
    Xp, Xm = np.concatenate([A[te], S[te]], 1), np.concatenate([-A[te], S[te]], 1)
    g = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=500,
                                       l2_regularization=5.0, early_stopping=False, random_state=0).fit(X, yy)
    out["gbm"] = (g.predict_proba(Xp)[:, 1] + 1 - g.predict_proba(Xm)[:, 1]) / 2
    mu, sd = X.mean(0), X.std(0) + 1e-6
    z = lambda M: np.clip((M - mu) / sd, -6, 6)  # noqa
    warnings.simplefilter("ignore", ConvergenceWarning)         # the MLP is deliberately stopped after a few passes
    net = MLPClassifier((24,), alpha=1e-2, batch_size=512, learning_rate_init=2e-3,
                        max_iter=max(4, min(15, 1_500_000 // len(yy))), random_state=0).fit(z(X), yy)
    out["mlp"] = (net.predict_proba(z(Xp))[:, 1] + 1 - net.predict_proba(z(Xm))[:, 1]) / 2
    out["deep"] = fit_predict(table, skip, tr, te, seeds=2, epochs=max(5, min(14, 1_200_000 // int(tr.sum()))))
    # NEW: the same net, also given the match-phase ratings. Only once most of its training matches have breakdowns
    # (they start in 2015); learning those columns from mostly empty rows goes badly wrong.
    if table["phase"][te].any() and table["phase"][tr, 0, -1].mean() > 0.5:
        t2, s2 = with_phases(table, skip)
        out["phase"] = fit_predict(t2, s2, tr, te, seeds=2, epochs=max(5, min(14, 1_200_000 // int(tr.sum()))))
    else:
        out["phase"] = out["deep"]
    log(f"  in-season models for {year}: trained on {int(tr.sum()):,} matches")
    return out


def metrics(table, year, preds):
    m = (table["year"] == year) & ~np.isnan(table["won"])
    sub = ~np.isnan(table["won"][table["year"] == year])
    return {k: stage_blend.metrics(p[sub], table["won"][m]) for k, p in preds.items()}


def choose(by_year, year, margin=5e-4, window=3):
    """Which model the backtest would have trusted going into `year`: the best over the previous seasons, and only
    if it beats the season-stage blend there."""
    past = [y for y in sorted(by_year) if y < year][-window:]
    if not past:
        return "stage"
    ll = {k: float(np.mean([by_year[y][k]["logloss"] for y in past])) for k, _ in INSEASON}
    best = min(ll, key=ll.get)
    return best if ll[best] < ll["stage"] - margin else "stage"


def evaluate(main, years, cache=None, log=lambda *a: None):
    """Walk-forward test of every in-season approach on `years`, from one build_forecast result (needs its seeds).
    Returns (summary for the site, {year: {model: {match key: p}}}, table). `cache` is a folder for saved seasons."""
    import hashlib
    import json
    from pathlib import Path
    train, sel = main["train"], main["sel"]
    params = {r["model"]: r["params"] for r in sel["board"] if r.get("params")}
    table = team_table({**train, "seeds": main["seeds"]}, params)
    skip, _ = skip_inputs(table, train, main["all_preds"])
    keys = np.array(table["keys"])
    code = b"".join((Path(__file__).parent / f).read_bytes() for f in ("deep.py", "kalman.py", "phases.py", "stage_blend.py", "ratings.py"))
    by_year, preds = {}, {}
    for year in sorted(years):
        upto = table["year"] <= year
        h = hashlib.sha256(code)
        for part in (table["teams"][upto], table["phase"][upto], skip[upto], table["won"][upto]):
            h.update(np.ascontiguousarray(part).tobytes())
        f = Path(cache) / f"inseason_{year}.json" if cache else None
        saved = json.loads(f.read_text()) if f and f.exists() else {}
        rows = table["year"] == year
        if saved.get("fingerprint") == h.hexdigest():
            p = {k: np.array(v) for k, v in saved["preds"].items()}
        else:
            p = season_predictions(table, skip, year, log)
            if p is None:
                continue
            if f:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"fingerprint": h.hexdigest(), "preds": {k: v.tolist() for k, v in p.items()}}))
        by_year[year] = metrics(table, year, p)
        preds[year] = {k: dict(zip(keys[rows].tolist(), v.tolist())) for k, v in p.items()}
    if not by_year:
        return None, preds, table
    seasons = [{"year": y, "n": m["stage"]["n"], "chosen": choose(by_year, y), "models": m} for y, m in by_year.items()]
    total = sum(s_["n"] for s_ in seasons)
    pooled = {k: {x: sum(s_["n"] * s_["models"][k][x] for s_ in seasons) / total for x in ("logloss", "brier", "acc")}
              for k, _ in INSEASON}
    summary = {"models": [{"key": k, "label": l, "new": k != "stage"} for k, l in INSEASON], "seasons": seasons,
               "pooled": pooled, "n": total, "chosen_next": choose(by_year, main["target"]),
               "train_seasons": TRAIN_SEASONS}
    return summary, preds, table
