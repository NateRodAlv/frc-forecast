#!/usr/bin/env python3
"""Build the public, paired FRC Forecast vs. Statbotics match-prediction comparison.

This deliberately evaluates only probabilities published before each match. FRC Forecast
is replayed walk-forward with a strict season cutoff; Statbotics' stored EPA match prediction
is fetched from its public v3 API. Only exact shared TBA match keys are scored.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

import run as backend_run  # noqa: E402
from frc import compare, deep, pipeline, rivals, stage_blend  # noqa: E402
from frc.tba import TBA  # noqa: E402
from frc.compare import export_frc_replay_rows  # noqa: E402

API_BASE = os.environ.get("STATBOTICS_API_BASE", "https://api-statbotics.popcornpenguins.com/v3").rstrip("/")
API_CACHE = ROOT / "data" / "statbotics_cache"
FRC_CACHE = ROOT / "data" / "comparison_cache"
MATCH13_CACHE = ROOT / "data" / "match13_cache"
# compared only on the matches each one covers, so a gap there does not shrink the main comparison
OTHERS = {"tba": "The Blue Alliance predictions", "match13": "match13 xP"}
SITE_DATA = ROOT / "site" / "data"
PAGE_SIZE = 1000
MODELS = ("frc_current", "frc_stage", "frc_kalman", "frc_state", "frc_gbm", "frc_mlp", "frc_deep", "frc_phase", "statbotics_epa")
LABELS = {
    "frc_current": "FRC Forecast — rating blend",
    "frc_stage": "FRC Forecast — season-stage blend",
    "frc_kalman": "FRC Forecast — Kalman filter",
    "frc_state": "FRC Forecast — blend + Kalman state",
    "frc_gbm": "FRC Forecast — boosted-tree stacker",
    "frc_mlp": "FRC Forecast — plain neural stacker",
    "frc_deep": "FRC Forecast — six-robot neural net",
    "frc_phase": "FRC Forecast — neural net + match phases",
    "statbotics_epa": "Statbotics — EPA",
}
CSV_FIELDS = [
    "year", "event", "match_key", "level", "week", "red_teams", "blue_teams",
    "actual_red_win", "frc_current", "frc_stage", "frc_kalman", "frc_state", "frc_gbm", "frc_mlp", "frc_deep", "frc_phase",
    "statbotics_epa", "tba",
    "avg_team_matches_this_season", "avg_team_matches_at_event",
]


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, default=_json_default, separators=(",", ":")), encoding="utf-8")


def _finite_prob(value):
    try:
        p = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(p):
        return None
    # Defensive support for APIs that serialize probabilities as percentages.
    if 1 < p <= 100:
        p /= 100.0
    return p if 0 <= p <= 1 else None


def _alliance_teams(match, side):
    alliances = match.get("alliances") or {}
    alliance = alliances.get(side) or {}
    values = alliance.get("team_keys") or []
    if not values:
        values = [match.get(f"{side}_{i}") for i in (1, 2, 3)]
    out = []
    for value in values:
        if value is None:
            continue
        try:
            out.append(int(str(value).replace("frc", "")))
        except ValueError:
            return None
    return sorted(out) if out else None


def _statbotics_probability(match):
    pred = match.get("pred") or {}
    # Match V3's public object maps EPA's stored prediction to pred.red_win_prob.
    return _finite_prob(pred.get("red_win_prob", match.get("red_win_prob")))


def fetch_statbotics_matches(year, session=None):
    """Fetch one season in API-sized pages; cache each immutable historical page."""
    session = session or requests.Session()
    year_dir = API_CACHE / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    offset = 0
    while True:
        cache_file = year_dir / f"{offset}.json"
        if cache_file.exists():
            page = _read_json(cache_file)
        else:
            params = {"year": year, "limit": PAGE_SIZE, "offset": offset}
            headers = {
                "User-Agent": "FRC-Forecast paired benchmark (github.com/NateRodAlv/frc-forecast)",
                "Accept": "application/json",
            }
            response = None
            last_error = None
            for attempt in range(4):
                try:
                    response = session.get(f"{API_BASE}/matches", params=params, headers=headers, timeout=90)
                    if response.status_code == 429 or response.status_code >= 500:
                        last_error = RuntimeError(f"Statbotics HTTP {response.status_code}")
                        time.sleep(2 ** attempt)
                        continue
                    response.raise_for_status()
                    page = response.json()
                    break
                except (requests.RequestException, ValueError) as exc:
                    last_error = exc
                    time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"Could not fetch Statbotics {year} offset {offset}: {last_error}")
            if isinstance(page, dict):
                page = page.get("data", page.get("matches", page.get("results")))
            if not isinstance(page, list):
                raise RuntimeError(f"Unexpected Statbotics response for {year} offset {offset}")
            _write_json(cache_file, page)
        if not page:
            break
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
    return rows


def _event_fingerprint(year, data, rules, main, target_year):
    digest = hashlib.sha256()
    digest.update(backend_run.replay_fingerprint(year, data, rules, 1, main).encode())
    digest.update(str(target_year).encode())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def build_frc_predictions(data, target_year, years, rules, log=print):
    """Recreate the production rolling replay and cache per-match FRC probabilities."""
    quiet = lambda *args: None
    main = pipeline.build_forecast(data, target_year, rules, nsims=1, log=quiet, use_schedules=False)
    features = stage_blend.stage_features(data)
    FRC_CACHE.mkdir(parents=True, exist_ok=True)
    all_rows = []

    # the NEWER in-season models, each season trained on earlier seasons only
    walk = {}
    if main.get("seeds"):
        _, preds_by_year, _ = deep.evaluate(main, years, log=log)
        walk = preds_by_year

    for year in years:
        fingerprint = _event_fingerprint(year, data, rules, main, target_year)
        cache_file = FRC_CACHE / f"{year}.json"
        if cache_file.exists():
            cached = _read_json(cache_file)
            if cached.get("fingerprint") == fingerprint:
                rows = cached.get("rows", [])
                log(f"FRC comparison predictions {year}: cache hit ({len(rows):,} matches)")
                all_rows.extend(rows)
                continue

        log(f"FRC comparison predictions {year}: replaying with cutoff before {year}")
        replay = pipeline.build_forecast(data, year, rules, nsims=1, log=quiet, use_schedules=False, seed=2)
        rows = export_frc_replay_rows(year, data, replay, main, features)
        _write_json(cache_file, {"fingerprint": fingerprint, "rows": rows})
        all_rows.extend(rows)
        log(f"  exported {len(rows):,} pre-match predictions")
    return compare.add_models(all_rows, main, walk)


def _match_result_scores(match):
    result = match.get("result") or {}
    red = result.get("red_score", match.get("red_score"))
    blue = result.get("blue_score", match.get("blue_score"))
    try:
        return float(red), float(blue)
    except (TypeError, ValueError):
        return None, None


def join_predictions(frc_rows, statbotics_rows):
    """Join by exact FRC/TBA key and enforce matching alliances and results."""
    by_key = {}
    for match in statbotics_rows:
        key = match.get("key")
        if key:
            by_key[key] = match

    joined = []
    missing_key = missing_probability = roster_mismatch = score_mismatch = 0
    for row in frc_rows:
        stat = by_key.get(row["match_key"])
        if stat is None:
            missing_key += 1
            continue
        probability = _statbotics_probability(stat)
        if probability is None:
            missing_probability += 1
            continue

        stat_red = _alliance_teams(stat, "red")
        stat_blue = _alliance_teams(stat, "blue")
        if stat_red is not None and stat_blue is not None:
            if stat_red != sorted(row["red_teams"]) or stat_blue != sorted(row["blue_teams"]):
                roster_mismatch += 1
                continue

        stat_red_score, stat_blue_score = _match_result_scores(stat)
        if stat_red_score is not None and stat_blue_score is not None:
            if stat_red_score != float(row["red_score"]) or stat_blue_score != float(row["blue_score"]):
                score_mismatch += 1
                continue

        if row["frc_current"] is None or row["frc_stage"] is None:
            missing_probability += 1
            continue
        joined.append({**row, "statbotics_epa": probability})

    coverage = {
        "frc_prediction_rows": len(frc_rows),
        "statbotics_match_rows": len(by_key),
        "exact_key_matches": len(frc_rows) - missing_key,
        "joined_matches": len(joined),
        "missing_statbotics_key": missing_key,
        "missing_statbotics_probability": missing_probability,
        "alliance_mismatches": roster_mismatch,
        "score_mismatches": score_mismatch,
        "coverage_pct": len(joined) / len(frc_rows) if frc_rows else 0.0,
    }
    return joined, coverage


def _model_metrics(rows, model):
    if not rows:
        return {"n": 0, "accuracy": None, "brier": None, "logloss": None, "ece": None}
    p = np.asarray([float(row[model]) for row in rows], dtype=float)
    y = np.asarray([int(row["actual_red_win"]) for row in rows], dtype=float)
    clipped = np.clip(p, 1e-4, 1 - 1e-4)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = 0.0
    for idx in range(10):
        mask = bins == idx
        if mask.any():
            ece += float(mask.mean()) * abs(float(p[mask].mean() - y[mask].mean()))
    return {
        "n": int(len(rows)),
        "accuracy": float(np.mean((p > 0.5) == (y == 1.0))),
        "brier": float(np.mean((p - y) ** 2)),
        "logloss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
        "ece": float(ece),
    }


def _calibration(rows, model):
    p = np.asarray([float(row[model]) for row in rows], dtype=float)
    y = np.asarray([int(row["actual_red_win"]) for row in rows], dtype=float)
    bins = np.minimum((p * 10).astype(int), 9)
    result = []
    for idx in range(10):
        mask = bins == idx
        if mask.any():
            result.append({
                "range": f"{idx * 10}-{(idx + 1) * 10}%",
                "n": int(mask.sum()),
                "predicted": float(p[mask].mean()),
                "actual": float(y[mask].mean()),
            })
        else:
            result.append({"range": f"{idx * 10}-{(idx + 1) * 10}%", "n": 0, "predicted": None, "actual": None})
    return result


def active_models(rows, models=MODELS):
    """The models that have a probability on every row, so all are scored on the same matches."""
    return [m for m in models if rows and all(row.get(m) is not None for row in rows)]


def _paired_event_bootstrap(rows, models, repetitions=5000, seed=20261230, reference="statbotics_epa"):
    """Stratified event-cluster bootstrap. Returns each model minus `reference` deltas and 95% CIs."""
    event_rows = defaultdict(list)
    by_year = defaultdict(list)
    for row in rows:
        event_rows[(row["year"], row["event"])].append(row)
    event_keys = sorted(event_rows)
    models = active_models(rows, models)
    if not event_keys or reference not in models:
        return {}

    stats = np.zeros((len(event_keys), len(models), 4), dtype=float)
    year_indices = defaultdict(list)
    for idx, key in enumerate(event_keys):
        year_indices[key[0]].append(idx)
        group = event_rows[key]
        for j, model in enumerate(models):
            p = np.asarray([float(r[model]) for r in group], dtype=float)
            y = np.asarray([int(r["actual_red_win"]) for r in group], dtype=float)
            q = np.clip(p, 1e-4, 1 - 1e-4)
            stats[idx, j, 0] = len(group)
            stats[idx, j, 1] = np.sum((p > 0.5) == (y == 1.0))
            stats[idx, j, 2] = np.sum((p - y) ** 2)
            stats[idx, j, 3] = np.sum(-(y * np.log(q) + (1 - y) * np.log(1 - q)))

    rng = np.random.default_rng(seed)
    other = models.index(reference)
    suffix = "statbotics" if reference == "statbotics_epa" else reference
    comparisons = [(f"{m}_vs_{suffix}", i, other) for i, m in enumerate(models) if i != other]
    deltas = {name: {"accuracy": [], "brier": [], "logloss": []} for name, _, _ in comparisons}
    for _ in range(max(100, repetitions)):
        chosen = []
        for indices in year_indices.values():
            chosen.extend(rng.choice(indices, size=len(indices), replace=True).tolist())
        totals = stats[np.asarray(chosen, dtype=int)].sum(axis=0)
        for name, a, b in comparisons:
            for metric, column in (("accuracy", 1), ("brier", 2), ("logloss", 3)):
                deltas[name][metric].append(float(totals[a, column] / totals[a, 0] - totals[b, column] / totals[b, 0]))

    output = {}
    for name, comparisons_by_metric in deltas.items():
        output[name] = {}
        for metric, samples in comparisons_by_metric.items():
            low, high = np.quantile(np.asarray(samples), [0.025, 0.975])
            point_a = _model_metrics(rows, name.split("_vs_")[0])[metric]
            point_b = _model_metrics(rows, reference)[metric]
            delta = point_a - point_b
            if metric == "accuracy":
                verdict = "FRC Forecast favoured" if low > 0 else "Statbotics favoured" if high < 0 else "not separated"
            else:
                verdict = "FRC Forecast favoured" if high < 0 else "Statbotics favoured" if low > 0 else "not separated"
            output[name][metric] = {
                "delta": float(delta), "ci_low": float(low), "ci_high": float(high), "verdict": verdict,
            }
    return output


def _metrics_for_slice(rows, models):
    return {model: _model_metrics(rows, model) for model in models}


def head_to_head(rows, models, bootstrap=5000):
    """Every model against each other source, on the matches that source also predicted."""
    out = []
    for key, label in OTHERS.items():
        part = [row for row in rows if row.get(key) is not None]
        if len(part) < 100 or not models:
            continue
        everyone = tuple(models) + (key,)
        metrics = _metrics_for_slice(part, everyone)
        best = min((m for m in models if m.startswith("frc_")), key=lambda m: metrics[m]["logloss"], default=None)
        paired = _paired_event_bootstrap(part, everyone, bootstrap, reference=key)
        out.append({"key": key, "label": label, "n": len(part), "coverage": len(part) / len(rows),
                    "events": len({(r["year"], r["event"]) for r in part}), "models": metrics, "best": best,
                    "best_vs_source": paired.get(f"{best}_vs_{key}")})
    return out


def add_other_sources(rows, years, log=print):
    """Attach TBA and match13 probabilities to the joined rows. Returns notes about sources that were left out."""
    notes = []
    try:
        found = rivals.fetch_tba({row["event"] for row in rows}, TBA(), log=log)
        for row in rows:
            row["tba"] = found.get(row["match_key"])
    except Exception as exc:                      # an extra source must never stop the comparison
        notes.append(f"The Blue Alliance predictions unavailable ({type(exc).__name__})")
        log(f"TBA predictions unavailable: {exc}")
    key = os.environ.get("MATCH13_KEY")
    if not key:
        notes.append("match13 is not included: no MATCH13_KEY secret is set")
        return notes
    try:
        found = {}
        for year in years:
            found.update(rivals.fetch_match13(year, key, MATCH13_CACHE, log=log))
        for row in rows:
            row["match13"] = found.get(row["match_key"])
    except Exception as exc:
        notes.append(f"match13 unavailable ({type(exc).__name__})")
        log(f"match13 unavailable: {exc}")
    return notes


def build_summary(rows, coverage, requested_years, failed_years, bootstrap=5000):
    models = active_models(rows)
    by_year = []
    for year in requested_years:
        part = [row for row in rows if row["year"] == year]
        if part:
            by_year.append({"year": year, "events": len({r["event"] for r in part}), "metrics": _metrics_for_slice(part, models)})

    qual = [row for row in rows if row["level"] == "qm"]
    playoffs = [row for row in rows if row["level"] != "qm"]
    early = [row for row in rows if row["avg_team_matches_at_event"] < 2]
    middle = [row for row in rows if 2 <= row["avg_team_matches_at_event"] < 5]
    late = [row for row in rows if row["avg_team_matches_at_event"] >= 5]
    slices = {
        "qualification": {"n": len(qual), "metrics": _metrics_for_slice(qual, models)},
        "playoffs": {"n": len(playoffs), "metrics": _metrics_for_slice(playoffs, models)},
        "early_event": {"n": len(early), "metrics": _metrics_for_slice(early, models)},
        "mid_event": {"n": len(middle), "metrics": _metrics_for_slice(middle, models)},
        "late_event": {"n": len(late), "metrics": _metrics_for_slice(late, models)},
    }
    return {
        "generated": _now(),
        "status": "complete" if rows and not failed_years else "partial" if rows else "unavailable",
        "years": requested_years,
        "failed_years": failed_years,
        "source": {
            "statbotics": "https://api-statbotics.popcornpenguins.com/v3/matches",
            "statbotics_site": "https://statbotics.popcornpenguins.com/",
            "tba": "https://www.thebluealliance.com/",
            "method": "Exact match-key join; model probabilities captured before the match; official matches only.",
        },
        "scope": {
            **coverage,
            "events": len({(r["year"], r["event"]) for r in rows}),
            "cluster_bootstrap_repetitions": max(100, bootstrap),
            "confidence_interval": "95% event-cluster bootstrap, stratified by season",
        },
        "models": _metrics_for_slice(rows, models),
        "labels": {model: LABELS[model] for model in models},
        "paired": _paired_event_bootstrap(rows, MODELS, bootstrap),
        "head_to_head": head_to_head(rows, models, bootstrap),
        "by_year": by_year,
        "slices": slices,
        "calibration": {model: _calibration(rows, model) for model in models},
        "interpretation": {
            "accuracy": "Higher is better.",
            "brier": "Lower is better.",
            "logloss": "Lower is better.",
            "ece": "Lower is better; measures probability calibration.",
            "paired_delta": "FRC Forecast minus Statbotics on the same matches. Negative favours FRC for Brier/log loss; positive favours FRC for accuracy.",
        },
    }


def write_match_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            output = {field: row.get(field) for field in CSV_FIELDS}
            output["red_teams"] = " ".join(map(str, row["red_teams"]))
            output["blue_teams"] = " ".join(map(str, row["blue_teams"]))
            writer.writerow(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-year", type=int, default=int(os.environ.get("TARGET_YEAR", "2027")))
    parser.add_argument("--years", default="", help="Comma-separated completed seasons; default is the three before target-year.")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--frc-rows", default="", help="Probabilities already written by run.py; skips replaying.")
    args = parser.parse_args()
    years = sorted({int(x.strip()) for x in args.years.split(",") if x.strip()}) if args.years.strip() else list(range(args.target_year - 3, args.target_year))
    years = [year for year in years if year >= 2023 and year < args.target_year]

    SITE_DATA.mkdir(parents=True, exist_ok=True)
    output_path = SITE_DATA / "comparison.json"
    csv_path = SITE_DATA / "comparison_matches.csv"
    print(f"Building paired comparison for seasons: {years}", flush=True)

    try:
        saved = Path(args.frc_rows) if args.frc_rows else None
        frc_rows = []
        if saved and saved.exists():
            frc_rows = [row for row in _read_json(saved)["rows"] if row["year"] in years]
        if {row["year"] for row in frc_rows} == set(years):
            print(f"Using {len(frc_rows):,} probabilities from {saved}", flush=True)
        else:
            data = backend_run.load_real(2002, args.target_year, lambda *items: print(*items, flush=True))
            rules = json.loads((ROOT / "config" / "rules.json").read_text(encoding="utf-8"))
            frc_rows = build_frc_predictions(data, args.target_year, years, rules, log=lambda *items: print(*items, flush=True))

        session = requests.Session()
        statbotics_rows = []
        failed_years = []
        for year in years:
            try:
                matches = fetch_statbotics_matches(year, session)
                statbotics_rows.extend(matches)
                print(f"Statbotics {year}: fetched {len(matches):,} matches", flush=True)
            except Exception as exc:
                failed_years.append({"year": year, "error": f"{type(exc).__name__}: {exc}"})
                print(f"Statbotics {year}: unavailable ({exc})", flush=True)

        joined, coverage = join_predictions(frc_rows, statbotics_rows)
        notes = add_other_sources(joined, years, log=lambda *items: print(*items, flush=True)) if joined else []
        summary = build_summary(joined, coverage, years, failed_years, args.bootstrap)
        summary["left_out"] = notes
        if not joined:
            summary["message"] = "No common match predictions were available. The comparison will populate after the source data is reachable."
        write_match_csv(joined, csv_path)
        _write_json(output_path, summary)
        print(f"Comparison: {len(joined):,} shared matches across {summary['scope']['events']} events ({summary['status']})", flush=True)
    except Exception as exc:
        # Never block the normal FRC Forecast deployment because the comparison source is temporarily offline.
        unavailable = {
            "generated": _now(), "status": "unavailable", "years": years,
            "failed_years": [{"error": f"{type(exc).__name__}: {exc}"}],
            "source": {"statbotics_site": "https://statbotics.popcornpenguins.com/"},
            "scope": {"joined_matches": 0, "frc_prediction_rows": 0, "events": 0},
            "models": {}, "paired": {}, "by_year": [], "slices": {}, "calibration": {},
            "message": f"Comparison refresh failed: {type(exc).__name__}: {exc}",
        }
        _write_json(output_path, unavailable)
        write_match_csv([], csv_path)
        print(unavailable["message"], flush=True)


if __name__ == "__main__":
    main()
