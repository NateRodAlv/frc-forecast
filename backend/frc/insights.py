"""Plain-language numbers for the site: team tiers, expected points, and the scorecard checks for both."""
import numpy as np

from . import forecast, ratings, score, simulate, stage_blend

# (key, label, share of teams at or above this tier). Based on the rank of the preseason forecast.
TIERS = [("elite", "Elite", 0.05), ("contender", "Contender", 0.20), ("solid", "Solid", 0.50), ("developing", "Developing", 1.0)]
FORECASTERS = [("persist", "Same as last year", False, None), ("trend", "Trend model", False, "blend"),
               ("trend2", "Trend v2", True, "blend2"), ("trend3", "Trend v3", True, "blend3"),
               ("trend4", "Trend v4 (v3 + neural net)", True, "blend_trend4"), ("trend4k", "Trend v4 + Kalman", True, "blend_trend4k"),
               ("net", "Neural net", True, "blend_net"), ("boost", "Boosted trees", True, "blend_boost")]
MIN_MATCHES = 8


def tiers(means):
    """{team: forecast mean} -> {team: tier key}."""
    order = sorted(means, key=lambda t: -means[t])
    out = {}
    for i, t in enumerate(order):
        share = (i + 1) / len(order)
        out[t] = next((k for k, _, top in TIERS if share <= top + 1e-9), TIERS[-1][0])
    return out


def points_scale(data, z, year):
    """Fit qualification alliance score = a + b x (sum of the three teams' strength) for one season.
    A team's expected points per match is then a/3 + b x strength."""
    X, y = [], []
    zy = z.get(year) or {}
    for e in data["events"]:
        if e["year"] != year or e["type"] not in (0, 1):
            continue
        for m in data["matches"].get(e["key"], []):
            if m["lvl"] != "qm" or m["rs"] is None or m["bs"] is None:
                continue
            for side, s in (("red", m["rs"]), ("blue", m["bs"])):
                X.append(sum(zy.get(t, 0.0) for t in m[side]))
                y.append(s)
    if len(y) < 200:
        return None
    X, y = np.array(X), np.array(y, float)
    b, a = np.polyfit(X, y, 1)
    return {"year": year, "base": float(a) / 3.0, "per_z": float(b), "avg_alliance": float(y.mean()), "n": int(len(y))}


def match_points(scale, mean):
    return None if not scale else round(max(0.0, scale["base"] + scale["per_z"] * mean), 1)


def event_points_curve(rules, beta, year, field_means, field_sd, nsims=400, field=40, grid=None, seed=11):
    """Expected district-style points at a typical event, as a function of a team's strength. The other teams are
    evenly spaced quantiles of the whole forecast field, so every team is judged against the same opposition.
    Age bonus points are not included. Returns {z: [...], qual: [...], alliance: [...], playoff: [...], awards: [...]}."""
    grid = np.arange(-2.5, 4.51, 0.5) if grid is None else np.asarray(grid)
    others = np.quantile(np.asarray(field_means), (np.arange(field - 1) + 0.5) / (field - 1))
    out = {"z": [float(v) for v in grid], "qual": [], "alliance": [], "playoff": [], "awards": []}
    for v in grid:
        sim = simulate.Sim(rules, beta=beta, nsims=nsims, seed=seed)      # same random draws at every grid point
        sim.single_elim = year < simulate.DOUBLE_ELIM_FROM
        mu = np.r_[v, others]
        S = mu[:, None] + field_sd * sim.rng.normal(size=(field, nsims))
        r = sim.event(list(range(field)), mu, S, {}, year, rules["district_points"]["awards"])
        for key, src in (("qual", "qual"), ("alliance", "as"), ("playoff", "po"), ("awards", "aw")):
            out[key].append(round(float(r[src][0].mean()), 2))
    return out


def event_points(curve, mean):
    if not curve:
        return None
    parts = {k: round(float(np.interp(mean, curve["z"], curve[k])), 1) for k in ("qual", "alliance", "playoff", "awards")}
    return {**parts, "total": round(sum(parts.values()), 1)}


# ---------------------------------------------------------------- scorecard checks
def score_forecasters(fc, fb, z_actual, counts_actual, used):
    """Every forecaster (each blended with analogs as its own backtest chose) against the ratings actually earned."""
    teams = [t for t in fc if t in z_actual and counts_actual.get(t, 0) >= MIN_MATCHES]
    if len(teams) < 50:
        return None
    y = np.array([z_actual[t] for t in teams])
    rows = []
    for key, label, new, blend in FORECASTERS:
        field = {"persist": "z_last", "trend": "ridge"}.get(key, key)
        if any(field not in fc[t] for t in teams):
            continue
        p = np.array([fc[t][field] for t in teams])
        if blend:
            w = fb[blend]["analog_weight"] if fb and blend in fb else 0.4
            p = (1 - w) * p + w * np.array([fc[t]["analog"] for t in teams])
        rows.append({"key": key, "label": label, "new": new, "used": key == used,
                     "n": len(teams), "rmse": float(np.sqrt(np.mean((y - p) ** 2)))})
    return rows


def score_tiers(year, fc, z_actual, counts_actual, data):
    """What teams in each preseason tier went on to do."""
    means = {t: f["mean"] for t, f in fc.items()}
    tier = tiers(means)
    ranked = {t: v for t, v in z_actual.items() if counts_actual.get(t, 0) >= MIN_MATCHES}
    if len(ranked) < 50:
        return None
    cut = float(np.quantile(list(ranked.values()), 0.80))
    winners = set()
    for e in data["events"]:
        if e["year"] == year and e["type"] in (0, 1):
            res = score.finals_outcome(data["matches"].get(e["key"], []))
            if res:
                winners |= res[0]
    out = []
    for key, label, _ in TIERS:
        ts = [t for t in ranked if tier.get(t) == key]
        if ts:
            out.append({"key": key, "label": label, "n": len(ts),
                        "top20": float(np.mean([ranked[t] >= cut for t in ts])),
                        "above_avg": float(np.mean([ranked[t] > 0 for t in ts])),
                        "won_event": float(np.mean([t in winners for t in ts]))})
    return out


def score_points(year, data, fc, scale):
    """Preseason expected alliance score vs actual, both as a share of that season's (or the fitting season's)
    average score, because the point values change with every game. Baseline: every alliance scores average."""
    if not scale:
        return None
    actual, pred = [], []
    for e in data["events"]:
        if e["year"] != year or e["type"] not in (0, 1):
            continue
        for m in data["matches"].get(e["key"], []):
            if m["lvl"] != "qm" or m["rs"] is None or m["bs"] is None:
                continue
            for side, s in (("red", m["rs"]), ("blue", m["bs"])):
                if all(t in fc for t in m[side]):
                    actual.append(s)
                    pred.append(sum(scale["base"] + scale["per_z"] * fc[t]["mean"] for t in m[side]))
    if len(actual) < 100:
        return None
    actual = np.array(actual, float) / max(1.0, float(np.mean(actual)))
    pred = np.array(pred, float) / max(1.0, scale["avg_alliance"])
    return {"n": int(len(actual)), "mae": float(np.mean(np.abs(actual - pred))),
            "mae_average": float(np.mean(np.abs(actual - 1.0)))}


def score_inseason(year, rep_sel, preds, feats):
    """In-season match odds for one replayed season: the blends are the ones fitted by the replay (seasons before
    `year` only), applied to each rating model's before-the-match probabilities for that season."""
    stage = rep_sel.get("stage")
    if not stage:
        return None
    s = rep_sel["selected"]
    used = [s["name"]] if s["kind"] == "single" else [m["model"] for m in s["members"]]
    keys = [k for k, v in feats.items() if v[0] == year and v[1] is not None]
    if len(keys) < 100 or any(n not in preds for n in set(used) | set(stage["members"])):
        return None
    y = np.array([feats[k][1] for k in keys])
    base = np.array([ratings.selected_match_p({"selected": s, "preds": preds}, k) or 0.5 for k in keys], float)
    return {"n": len(keys), "used": bool(stage["used"]), "current": stage_blend.metrics(base, y),
            "stage": stage_blend.metrics(stage_blend.apply(stage, preds, keys, feats), y)}


def pool(replays):
    """Pool the three checks above across replayed seasons (weighted by cases)."""
    out = {}
    fs = [r["forecasters"] for r in replays if r.get("forecasters")]
    rows = []
    for key, label, new, _ in FORECASTERS:
        parts = [x for f in fs for x in f if x["key"] == key]
        if parts:
            n = sum(p["n"] for p in parts)
            rows.append({"key": key, "label": label, "new": new, "n": n, "seasons": len(parts),
                         "used_seasons": sum(p["used"] for p in parts),
                         "rmse": float(np.sqrt(sum(p["n"] * p["rmse"] ** 2 for p in parts) / n))})
    out["forecasters"] = rows or None
    ts = [r["tiers"] for r in replays if r.get("tiers")]
    rows = []
    for key, label, _ in TIERS:
        parts = [x for t in ts for x in t if x["key"] == key]
        if parts:
            n = sum(p["n"] for p in parts)
            rows.append({"key": key, "label": label, "n": n,
                         **{k: sum(p["n"] * p[k] for p in parts) / n for k in ("top20", "above_avg", "won_event")}})
    out["tiers"] = rows or None
    ins = [r["inseason_models"] for r in replays if r.get("inseason_models")]
    if ins:
        n = sum(i["n"] for i in ins)
        out["inseason_models"] = {"n": n, "seasons": len(ins), "used_seasons": sum(i["used"] for i in ins),
                                  **{m: {k: sum(i["n"] * i[m][k] for i in ins) / n for k in ("logloss", "brier", "acc")}
                                     for m in ("current", "stage")},
                                  # what the site would really have shown: the blend only in seasons where it passed
                                  "as_used": {k: sum(i["n"] * i["stage" if i["used"] else "current"][k] for i in ins) / n
                                              for k in ("logloss", "brier", "acc")}}
    else:
        out["inseason_models"] = None
    ps = [r["points"] for r in replays if r.get("points")]
    n = sum(p["n"] for p in ps)
    out["points"] = {"n": n, "seasons": len(ps), **{k: sum(p["n"] * p[k] for p in ps) / n for k in ("mae", "mae_average")}} if ps else None
    return out
