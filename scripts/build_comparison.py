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
from frc import pipeline, ratings, stage_blend  # noqa: E402

API_BASE = os.environ.get("STATBOTICS_API_BASE", "https://api-statbotics.popcornpenguins.com/v3").rstrip("/")
API_CACHE = ROOT / "data" / "statbotics_cache"
FRC_CACHE = ROOT / "data" / "comparison_cache"
SITE_DATA = ROOT / "site" / "data"
PAGE_SIZE = 1000
MODELS = ("frc_current", "frc_stage", "statbotics_epa")
LABELS = {
    "frc_current": "FRC Forecast — rating blend",
    "frc_stage": "FRC Forecast — season-stage blend",
    "statbotics_epa": "Statbotics — EPA",
}
CSV_FIELDS = [
    "year", "event", "match_key", "level", "week", "red_teams", "blue_teams",
    "actual_red_win", "frc_current", "frc_stage", "statbotics_epa",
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


def _selected_rating_probability(selection, predictions, key):
    """Apply the replay's selected single model or logit ensemble, without applying the stage layer."""
    wrapper = {"selected": selection["selected"], "preds": predictions}
    value = ratings.selected_match_p(wrapper, key)
    return 0.5 if value is None else float(value)


def export_frc_replay_rows(year, data, replay, main, features):
    """Return every scored official match's two FRC pre-match probabilities."""
    predictions = main["all_preds"]
    replay_selection = replay["sel"]
    stage = replay_selection.get("stage")
    meta_by_key = {}
    for event in data["events"]:
        if event["year"] != year or event["type"] == 99:
            continue
        for match in data["matches"].get(event["key"], []):
            meta_by_key[match["key"]] = (event, match)

    keys = [
        key for key, feature in features.items()
        if feature[0] == year and feature[1] is not None and key in meta_by_key
    ]
    if not keys:
        return []

    current = [_selected_rating_probability(replay_selection, predictions, key) for key in keys]
    stage_values = None
    if stage and all(name in predictions for name in stage.get("members", [])):
        stage_values = stage_blend.apply(stage, predictions, keys, features)

    output = []
    for i, key in enumerate(keys):
        event, match = meta_by_key[key]
        actual_red = int(features[key][1])
        feature_vector = features[key][2]
        season_matches = max(0.0, -8.0 * math.log(max(float(feature_vector[1]), 1e-12)))
        event_matches = max(0.0, -4.0 * math.log(max(float(feature_vector[3]), 1e-12)))
        output.append({
            "year": int(year),
            "event": event["key"],
            "event_name": event.get("name", event["key"]),
            "event_type": event.get("type"),
            "week": event.get("week"),
            "match_key": key,
            "level": match["lvl"],
            "red_teams": match["red"],
            "blue_teams": match["blue"],
            "red_score": match["rs"],
            "blue_score": match["bs"],
            "actual_red_win": actual_red,
            "frc_current": current[i],
            "frc_stage": float(stage_values[i]) if stage_values is not None else None,
            "avg_team_matches_this_season": season_matches,
            "avg_team_matches_at_event": event_matches,
        })
    return output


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
    return all_rows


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


def _paired_event_bootstrap(rows, models, repetitions=5000, seed=20261230):
    """Stratified event-cluster bootstrap. Returns FRC-minus-Statbotics deltas and 95% CIs."""
    event_rows = defaultdict(list)
    by_year = defaultdict(list)
    for row in rows:
        event_rows[(row["year"], row["event"])].append(row)
    event_keys = sorted(event_rows)
    if not event_keys:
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
    deltas = {
        "frc_stage_vs_statbotics": {"accuracy": [], "brier": [], "logloss": []},
        "frc_current_vs_statbotics": {"accuracy": [], "brier": [], "logloss": []},
    }
    comparisons = [
        ("frc_stage_vs_statbotics", 1, 2),
        ("frc_current_vs_statbotics", 0, 2),
    ]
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
            point_b = _model_metrics(rows, "statbotics_epa")[metric]
            delta = point_a - point_b
            if metric == "accuracy":
                verdict = "FRC Forecast favoured" if low > 0 else "Statbotics favoured" if high < 0 else "not separated"
            else:
                verdict = "FRC Forecast favoured" if high < 0 else "Statbotics favoured" if low > 0 else "not separated"
            output[name][metric] = {
                "delta": float(delta), "ci_low": float(low), "ci_high": float(high), "verdict": verdict,
            }
    return output


def _metrics_for_slice(rows):
    return {model: _model_metrics(rows, model) for model in MODELS}


def build_summary(rows, coverage, requested_years, failed_years, bootstrap=5000):
    by_year = []
    for year in requested_years:
        part = [row for row in rows if row["year"] == year]
        if part:
            by_year.append({"year": year, "events": len({r["event"] for r in part}), "metrics": _metrics_for_slice(part)})

    qual = [row for row in rows if row["level"] == "qm"]
    playoffs = [row for row in rows if row["level"] != "qm"]
    early = [row for row in rows if row["avg_team_matches_at_event"] < 2]
    middle = [row for row in rows if 2 <= row["avg_team_matches_at_event"] < 5]
    late = [row for row in rows if row["avg_team_matches_at_event"] >= 5]
    slices = {
        "qualification": {"n": len(qual), "metrics": _metrics_for_slice(qual)},
        "playoffs": {"n": len(playoffs), "metrics": _metrics_for_slice(playoffs)},
        "early_event": {"n": len(early), "metrics": _metrics_for_slice(early)},
        "mid_event": {"n": len(middle), "metrics": _metrics_for_slice(middle)},
        "late_event": {"n": len(late), "metrics": _metrics_for_slice(late)},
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
        "models": _metrics_for_slice(rows),
        "paired": _paired_event_bootstrap(rows, MODELS, bootstrap),
        "by_year": by_year,
        "slices": slices,
        "calibration": {model: _calibration(rows, model) for model in MODELS},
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
    args = parser.parse_args()
    years = sorted({int(x.strip()) for x in args.years.split(",") if x.strip()}) if args.years.strip() else list(range(args.target_year - 3, args.target_year))
    years = [year for year in years if year >= 2023 and year < args.target_year]

    SITE_DATA.mkdir(parents=True, exist_ok=True)
    output_path = SITE_DATA / "comparison.json"
    csv_path = SITE_DATA / "comparison_matches.csv"
    print(f"Building paired comparison for seasons: {years}", flush=True)

    try:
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
        summary = build_summary(joined, coverage, years, failed_years, args.bootstrap)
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
