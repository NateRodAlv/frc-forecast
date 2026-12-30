from scripts.build_comparison import MODELS, _model_metrics, _paired_event_bootstrap, join_predictions


def _row(year, event, key, actual, current, stage, stat):
    return {
        "year": year,
        "event": event,
        "match_key": key,
        "level": "qm",
        "red_teams": [1, 2, 3],
        "blue_teams": [4, 5, 6],
        "red_score": 100 if actual else 90,
        "blue_score": 90 if actual else 100,
        "actual_red_win": int(actual),
        "frc_current": current,
        "frc_stage": stage,
        "statbotics_epa": stat,
    }


def test_model_metrics_are_probability_metrics():
    rows = [
        _row(2024, "2024test", "m1", True, 0.9, 0.8, 0.7),
        _row(2024, "2024test", "m2", False, 0.2, 0.3, 0.4),
    ]
    metrics = _model_metrics(rows, "frc_stage")
    assert metrics["n"] == 2
    assert metrics["accuracy"] == 1.0
    assert round(metrics["brier"], 4) == 0.065
    assert metrics["logloss"] > 0


def test_join_requires_same_match_key_roster_and_result():
    frc = [_row(2024, "2024test", "2024test_qm1", True, 0.8, 0.85, None)]
    stat = [{
        "key": "2024test_qm1",
        "alliances": {
            "red": {"team_keys": ["frc1", "frc2", "frc3"]},
            "blue": {"team_keys": ["frc4", "frc5", "frc6"]},
        },
        "pred": {"red_win_prob": 0.75},
        "result": {"red_score": 100, "blue_score": 90},
    }]
    joined, coverage = join_predictions(frc, stat)
    assert len(joined) == 1
    assert joined[0]["statbotics_epa"] == 0.75
    assert coverage["joined_matches"] == 1

    bad_roster = [{
        **stat[0],
        "alliances": {
            "red": {"team_keys": ["frc7", "frc2", "frc3"]},
            "blue": {"team_keys": ["frc4", "frc5", "frc6"]},
        },
    }]
    joined, coverage = join_predictions(frc, bad_roster)
    assert not joined
    assert coverage["alliance_mismatches"] == 1


def test_event_bootstrap_returns_paired_intervals():
    rows = []
    for event in ("2024a", "2024b", "2025a", "2025b"):
        year = int(event[:4])
        for i in range(20):
            actual = i % 2 == 0
            stat = 0.65 if actual else 0.35
            rows.append(_row(year, event, f"{event}_{i}", actual, stat, stat + (0.02 if actual else -0.02), stat))
    paired = _paired_event_bootstrap(rows, MODELS, repetitions=100)
    assert "frc_stage_vs_statbotics" in paired
    assert paired["frc_stage_vs_statbotics"]["logloss"]["ci_low"] <= paired["frc_stage_vs_statbotics"]["logloss"]["ci_high"]
