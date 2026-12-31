"""Per-match FRC Forecast probabilities for the model comparison page. run.py writes them while it replays each
season; scripts/build_comparison.py joins them to Statbotics (and can rebuild them itself if the file is missing)."""
import math

from . import ratings, stage_blend

EXTRA_MODELS = {"frc_kalman": None, "frc_state": "state", "frc_gbm": "gbm", "frc_mlp": "mlp", "frc_deep": "deep",
                "frc_phase": "phase"}


def comparison_years(target):
    return [y for y in range(target - 3, target) if y >= 2023]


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


def add_models(rows, main, walk_preds):
    """Attach the NEWER models' pre-match probabilities (Kalman filter and the walk-forward stackers) to the rows.
    `walk_preds` is {year: {model: {match key: p}}}."""
    kalman = main["all_preds"].get("kalman_seeded") or main["all_preds"].get("kalman") or {}
    for row in rows:
        key = row["match_key"]
        year = (walk_preds or {}).get(row["year"]) or {}
        for field, name in EXTRA_MODELS.items():
            row[field] = kalman.get(key) if name is None else (year.get(name) or {}).get(key)
    return rows
