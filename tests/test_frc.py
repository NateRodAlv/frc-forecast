"""Rules + model sanity tests. Run: cd frc-forecast && python -m pytest -q tests"""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from frc import forecast, insights, pipeline, ratings, season_stats, simulate, stage_blend, synth

ROOT = Path(__file__).resolve().parents[1]


def test_qual_points_match_manual_sample():
    # Manual 11.1.1 sample, 40-team event: rank1=22, 2=21, 3=20, 4=19, 19=13, 20=13, 21=12, 37=6, 38=6, 39=5, 40=4
    exp = {1: 22, 2: 21, 3: 20, 4: 19, 19: 13, 20: 13, 21: 12, 37: 6, 38: 6, 39: 5, 40: 4}
    for r, v in exp.items():
        assert simulate.qual_points(np.array([r]), 40)[0] == v, r


def test_age_points():
    assert simulate.age_points(2027, 2027) == 10
    assert simulate.age_points(2027, 2026) == 5
    assert simulate.age_points(2027, 2020) == 0


def test_bracket_is_valid_double_elim_and_favours_strong():
    rng = np.random.default_rng(0)
    SA = [3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5]
    wins = np.zeros(8)
    for _ in range(3000):
        w, f, th, fo, ww, wf = simulate.play_bracket(SA, 1.0, rng.random(30))
        assert len({w, f, th, fo}) == 4 and ww == 2 and wf in (0, 1)
        wins[w] += 1
    assert wins[0] == wins.max() and wins.sum() == 3000


def test_each_event_places_exactly_three_winners_and_eight_captains():
    rules = json.loads((ROOT / "config/rules.json").read_text())
    sim = simulate.Sim(rules, beta=1.0, nsims=60)
    n = 40
    S = np.random.default_rng(1).normal(size=(n, 60))
    r = sim.event(list(range(n)), S.mean(1), S, {}, 2027, rules["district_points"]["awards"])
    assert np.all(r["won"].sum(0) == 3)
    assert np.all((r["rank"] <= 8).sum(0) == 8)
    assert r["qual"].max() == 22 and r["qual"].min() >= 4


def test_district_slots_conserved():
    rules = json.loads((ROOT / "config/rules.json").read_text())
    rules["districts"]["syn"] = {"name": "s", "cmp_slots": 20, "dcmp_capacity": 50, "impact": 2, "ei": 1, "ras": 1, "aliases": ["syn"]}
    d = synth.make_dataset(n_teams=400, years=range(2024, 2027), seed=2)
    ev = [e for e in d["events"] if e["year"] == 2026]
    st = {t: (0.0, 0.8) for k, v in d["event_teams"].items() if k.startswith("2026") for t in v}
    out = simulate.run_season(simulate.Sim(rules, 1.0, nsims=60), 2026, ev, {k: v for k, v in d["event_teams"].items() if k.startswith("2026")}, st, d["rookie"], log=lambda *_: None)
    assert abs(out["districts"]["syn"]["expected_cmp_teams"] - 20) < 1.0
    assert out["districts"]["syn"]["expected_dcmp_teams"] <= 50.0001


def test_ratings_beat_coinflip_and_no_lookahead():
    d = synth.make_dataset(n_teams=400, years=range(2018, 2027), seed=4)
    board, name, _ = ratings.backtest(d, [2025, 2026])
    assert board[0]["test_logloss"] < math.log(2) - 0.02
    # shuffle match results -> accuracy must collapse to ~50% (a leak would keep it high)
    rng = np.random.default_rng(0)
    for ms in d["matches"].values():
        sc = [(m["rs"], m["bs"]) for m in ms]; rng.shuffle(sc)
        for m, (a, b) in zip(ms, sc): m["rs"], m["bs"] = a, b
    board2, _, _ = ratings.backtest(d, [2025, 2026])
    assert board2[0]["test_acc"] < 0.55


def test_forecaster_beats_persistence_and_finds_planted_rebound():
    d = synth.make_dataset(n_teams=900, years=range(2012, 2027), seed=3)
    _, es = ratings.run(ratings.EPA(carry=0.7, lr0=0.6), d)
    z = forecast.zscores(es)
    fb = forecast.walk_forward(z, [2023, 2024, 2025, 2026])
    assert fb["ridge"]["rmse"] < fb["persist"]["rmse"]
    assert 0.6 < fb["analog_interval_coverage_10_90"] < 0.95


def _synthetic_history():
    d = synth.make_dataset(n_teams=900, years=range(2012, 2027), seed=3)
    m = ratings.EPA(carry=0.7, lr0=0.6)
    _, es = ratings.run(m, d)
    return d, forecast.zscores(es, m.season_counts), m.season_counts


def test_new_forecasters_are_reported_beside_the_originals_and_leave_them_unchanged():
    d, z, counts = _synthetic_history()
    yrs = [2023, 2024, 2025, 2026]
    old = forecast.walk_forward(z, yrs)
    new = forecast.walk_forward(z, yrs, counts=counts)
    for k in ("persist", "ridge", "analog", "analog_nomatch"):          # originals identical with or without the new models
        assert new[k] == old[k]
    assert new["blend"] == old["blend"] and "trend2" not in old and "sd" not in old
    assert new["trend2"]["rmse"] < new["persist"]["rmse"]
    assert 0.0 <= new["blend2"]["analog_weight"] <= 1.0 and new["blend2"]["rmse"] <= new["trend2"]["rmse"] + 1e-12
    for key in ("analog", "sd2"):
        s = new["sd"][key]
        assert 0.6 < s["cov80"] < 0.97 and 0.3 < s["cov50"] < 0.8 and s["nll"] > 0 and s["mean_sd"] >= 0.25
    assert all("trend2" in v for v in new["by_age"].values())


def test_new_forecasters_in_predict_next_and_no_lookahead():
    d, z, counts = _synthetic_history()
    rk = d["rookie"]
    base = forecast.predict_next(z, 2027, blend_w=0.0, rookie=rk)
    both = forecast.predict_next(z, 2027, blend_w=0.0, rookie=rk, counts=counts)      # defaults = original models
    t2 = forecast.predict_next(z, 2027, blend_w=0.0, rookie=rk, counts=counts, trend="trend2", sd_model="sd2")
    assert set(base) == set(both) == set(t2)
    assert all(abs(base[t]["mean"] - both[t]["mean"]) < 1e-12 and abs(base[t]["sd"] - both[t]["sd"]) < 1e-12 for t in base)
    assert all(v["sd"] >= 0.3 - 1e-9 and v["sd"] == v["sd2"] and v["mean"] == v["trend2"] for v in t2.values())
    assert all("trend2" in v and "sd_analog" in v and "sd2" in v for v in both.values()) and not any("trend2" in v for v in base.values())
    assert any(abs(t2[t]["mean"] - base[t]["mean"]) > 1e-6 for t in base)          # genuinely a different model
    try:
        forecast.predict_next(z, 2027, rookie=rk, trend="trend2")
    except ValueError:
        pass
    else:
        raise AssertionError("trend2 without counts must be refused")
    # the v2 features read only the last observed season's match count: other seasons' counts cannot change them
    h = forecast.histories(z)
    t = next(t for t, s in h.items() if len(s) >= 5)
    ser = h[t][:-1]
    c2 = {y: {tt: 1 for tt in v} for y, v in counts.items() if y != ser[-1][0]}
    c2[ser[-1][0]] = counts[ser[-1][0]]
    assert np.allclose(forecast.features_v2(t, ser, 4, counts), forecast.features_v2(t, ser, 4, c2))


def test_seeds_use_only_earlier_seasons():
    d, z, counts = _synthetic_history()
    rk = d["rookie"]
    a = forecast.preseason_seeds(z, counts, rk)
    ys = sorted(a["seeds"])
    assert ys and ys[0] >= min(z) + 5 and all(set(a["seeds"][y]) for y in ys)
    y = ys[-1]
    z2 = {k: dict(v) for k, v in z.items()}
    z2[y] = {t: v + 3.0 for t, v in z2[y].items()}          # the season being seeded: must not matter
    b = forecast.preseason_seeds(z2, counts, rk)
    assert all(abs(a["seeds"][y][t] - b["seeds"][y][t]) < 1e-12 for t in a["seeds"][y])
    assert a["rookie_z"][y] == b["rookie_z"][y]
    z3 = {k: dict(v) for k, v in z.items()}
    z3[y - 1] = {t: v + 3.0 for t, v in z3[y - 1].items()}  # the season before it: must matter
    c = forecast.preseason_seeds(z3, counts, rk)
    assert any(abs(a["seeds"][y][t] - c["seeds"][y][t]) > 1e-6 for t in a["seeds"][y])


def test_seeded_rating_models_are_separate_exact_at_mix0_and_run_with_seeds():
    d, z, counts = _synthetic_history()
    seeds = forecast.preseason_seeds(z, counts, d["rookie"])
    sd = {**d, "seeds": seeds}
    assert {"pridge_seeded", "dpr_seeded", "epa_seeded"} <= set(ratings.MODELS) and set(ratings.GRID_SEEDED) <= set(ratings.MODELS)
    cases = {"epa_seeded": ("epa", {"carry": 0.5, "lr0": 1.0, "lr_min": 0.1, "prior_n": 3.0}),
             "pridge_seeded": ("pridge", {"lam": 3.0, "carry": 0.8, "eta": 0.95, "decay": 0.99, "every": 4}),
             "dpr_seeded": ("dpr", {"lam": 5.0, "carry": 0.65, "eta": 0.9, "decay": 1.0})}
    for name, (base, params) in cases.items():
        m0, _ = ratings.run(ratings.MODELS[base](**params), d)
        mz, _ = ratings.run(ratings.MODELS[name](mix=0.0, **params), sd)          # mix 0 == base model, bit for bit
        assert all(abs(m0[y]["logloss"] - mz[y]["logloss"]) < 1e-12 for y in m0)
        mn, _ = ratings.run(ratings.MODELS[name](mix=1.0, **params), d)           # no seeds supplied == base model too
        assert all(abs(m0[y]["logloss"] - mn[y]["logloss"]) < 1e-12 for y in m0)
        m1, _ = ratings.run(ratings.MODELS[name](mix=1.0, **params), sd)
        ys = [y for y in m1 if y in seeds["seeds"]]
        assert ys and any(abs(m0[y]["logloss"] - m1[y]["logloss"]) > 1e-6 for y in ys)      # genuinely different
        a0, a1 = np.mean([m0[y]["logloss"] for y in ys]), np.mean([m1[y]["logloss"] for y in ys])
        assert a1 < a0 + 0.02                                                           # and not broken
    # the original models are untouched by the new ones being registered
    assert ratings.MODELS["pridge"] is not ratings.MODELS["pridge_seeded"] and "seeds" not in ratings.GRID


def test_second_stage_selection_leaves_the_first_stage_untouched():
    d, z, counts = _synthetic_history()
    seeds = forecast.preseason_seeds(z, counts, d["rookie"])
    yrs = [2023, 2024, 2025]
    g1 = {"epa": [{"carry": 0.5, "lr0": 1.0, "lr_min": 0.1, "prior_n": 3.0}], "elo": [{"k": 40, "carry": 0.75}]}
    g2 = {"epa_seeded": [{"carry": 0.5, "lr0": 1.0, "lr_min": 0.1, "prior_n": 3.0, "mix": 1.0}]}
    s1 = ratings.select_model(d, yrs, grid=g1)
    flags = [(r["model"], r["selected"]) for r in s1["board"]]
    assert sum(f for _, f in flags) == 1
    s2 = ratings.select_model({**d, "seeds": seeds}, yrs, grid=g2, prior=s1)
    assert [(r["model"], r["selected"]) for r in s1["board"]] == flags               # stage one unchanged
    assert sum(r["selected"] for r in s2["board"]) >= 1 and any(r["model"] == "epa_seeded" for r in s2["board"])
    assert {"epa", "elo", "epa_seeded"} <= set(s2["preds"])


def test_tba_parsing_with_schema_shaped_fixtures(monkeypatch, tmp_path):
    from frc import tba as tbamod
    monkeypatch.setattr(tbamod, "CACHE", tmp_path)
    api = tbamod.TBA(key="x")
    fake = {
        "/events/2027": [{"key": "2027chcmp", "year": 2027, "name": "Dist Event", "event_type": 1, "district": {"abbreviation": "chs"},
                          "start_date": "2027-03-05", "end_date": "2027-03-07", "week": 1, "country": "USA", "state_prov": "VA"}],
        "/event/2027chcmp/teams/keys": ["frc1", "frc2"],
        "/event/2027chcmp/matches": [{"key": "2027chcmp_qm1", "comp_level": "qm", "set_number": 1, "match_number": 1, "time": 1, "predicted_time": 2,
            "alliances": {"red": {"team_keys": ["frc1", "frc2", "frc3"], "score": -1}, "blue": {"team_keys": ["frc4", "frc5", "frc6"], "score": 70}}}],
        "/teams/2027/0": [{"team_number": 1, "nickname": "A", "rookie_year": 2000, "state_prov": "VA", "country": "USA"}],
    }
    monkeypatch.setattr(api, "get", lambda p, retries=3: fake.get(p))
    ev = api.events(2027)[0]
    assert ev["district"] == "chs" and ev["type_name"] == "district" and ev["start"] == "2027-03-05"
    assert api.event_teams("2027chcmp") == [1, 2]
    m = api.event_matches("2027chcmp")[0]
    assert m["rs"] is None and m["bs"] == 70 and m["red"] == [1, 2, 3]
    assert api.teams_year(2027)[1]["rookie_year"] == 2000


def test_tba_suffixed_offseason_team_keys(monkeypatch, tmp_path):
    from frc import tba as tbamod
    monkeypatch.setattr(tbamod, "CACHE", tmp_path)
    api = tbamod.TBA(key="x")
    ok = {"team_keys": ["frc1", "frc2", "frc3"], "score": 10}
    bad = {"team_keys": ["frc4B", "frc5", "frc6"], "score": 20}
    fake = {"/event/e/matches/simple": [
        {"key": "e_qm1", "comp_level": "qm", "set_number": 1, "match_number": 1, "alliances": {"red": ok, "blue": bad}},
        {"key": "e_qm2", "comp_level": "qm", "set_number": 1, "match_number": 2, "alliances": {"red": ok, "blue": {"team_keys": ["frc7", "frc8", "frc9"], "score": 5}}}],
        "/event/e/teams/keys": ["frc1", "frc254B", "frc2"]}
    monkeypatch.setattr(api, "get", lambda p, retries=3: fake.get(p))
    assert [m["key"] for m in api.event_matches("e")] == ["e_qm2"]
    assert api.event_teams("e") == [1, 2]


def test_tba_retries_dropped_connections(monkeypatch, tmp_path):
    import requests
    from frc import tba as tbamod
    monkeypatch.setattr(tbamod, "CACHE", tmp_path)
    monkeypatch.setattr(tbamod.time, "sleep", lambda s: None)
    api = tbamod.TBA(key="x")
    calls = {"n": 0}

    class R:
        status_code, headers, text = 200, {}, "[1]"
        def json(self): return [1]

    def flaky(url, headers=None, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.ConnectionError("Remote end closed connection")
        return R()
    monkeypatch.setattr(api.s, "get", flaky)
    assert api.get("/x") == [1] and calls["n"] == 3


def test_schedule_all_event_sizes():
    rules = json.loads((ROOT / "config/rules.json").read_text())
    sim = simulate.Sim(rules, beta=1.0, nsims=10, seed=3)
    for n in list(range(6, 110)) + [150]:
        sch = sim.schedule(n)
        assert all(len(set(r + b)) == 6 for r, b in sch)
        counts = np.bincount([t for r, b in sch for t in r + b], minlength=n)
        assert counts.min() >= 1 and counts.max() <= sim.mpt + 2


def test_small_events_are_skipped_not_crashed():
    rules = json.loads((ROOT / "config/rules.json").read_text())
    rules["districts"]["syn"] = {"name": "s", "cmp_slots": 5, "dcmp_capacity": 30, "impact": 1, "ei": 1, "ras": 1, "aliases": ["syn"]}
    evs = [{"key": f"e{i}", "year": 2027, "name": "x", "type": 1, "type_name": "district", "district": "syn",
            "start": f"2027-03-{i+1:02d}", "country": "USA"} for i in range(3)]
    teams = {"e0": list(range(1, 21)), "e1": list(range(10, 60)), "e2": list(range(100, 117))}   # 20, 50, 17 teams
    st = {t: (0.0, 0.8) for v in teams.values() for t in v}
    out = simulate.run_season(simulate.Sim(rules, 1.0, nsims=30), 2027, evs, teams, st, {}, log=lambda *_: None)
    assert set(out["events"]) == {"e1"} and sorted(out["skipped_small_events"]) == ["e0", "e2"]


def test_season_normalisation_uses_teams_with_enough_matches():
    rng = np.random.default_rng(0)
    d = {2024: {t: float(rng.normal(5, 2)) for t in range(300)}}
    counts = {2024: {t: (20 if t < 200 else 2) for t in range(300)}}
    for t in range(200, 300):
        d[2024][t] = 5.0                      # thinly observed teams sit on the prior
    z = forecast.zscores(d, counts)[2024]
    ref = np.array([z[t] for t in range(200)])
    assert abs(ref.mean()) < 1e-9 and abs(ref.std() - 1) < 1e-9
    pc = forecast.percentiles(forecast.zscores(d, counts), counts)[2024]
    assert all(0 <= v <= 100 for v in pc.values())
    assert pc[int(np.argmax([z[t] for t in range(200)]))] > 99


def test_every_candidate_model_runs_and_ensemble_only_when_better():
    d = synth.make_dataset(n_teams=500, years=range(2018, 2027), seed=9)
    sel = ratings.select_model(d, [2025, 2026])
    names = {r["model"] for r in sel["board"] if not r["model"].startswith("ensemble")}
    assert names == set(ratings.GRID)
    singles = [r for r in sel["board"] if not r["model"].startswith("ensemble")]
    ens = [r for r in sel["board"] if r["model"].startswith("ensemble")]
    if sel["selected"]["kind"] == "ensemble":
        assert ens and ens[0]["test_logloss"] < min(r["test_logloss"] for r in singles)
    else:
        assert not ens or ens[0]["test_logloss"] >= min(r["test_logloss"] for r in singles) - 5e-4
    es = ratings.selected_strengths(sel)
    assert 2026 in es and len(es[2026]) > 100
    assert sum(r["selected"] for r in sel["board"]) == 1


# ------------------------------------------------------------------ replay / age / scoring
def _rules_syn():
    rules = json.loads((ROOT / "config/rules.json").read_text())
    rules["districts"]["syn"] = {"name": "s", "cmp_slots": 20, "dcmp_capacity": 60, "impact": 1, "ei": 1, "ras": 1, "aliases": ["syn"]}
    return rules


def test_cutoff_blocks_target_season_results():
    """Forecast for season T must not change if T's match RESULTS are deleted or scrambled."""
    from frc import pipeline
    d = synth.make_dataset(n_teams=450, years=range(2017, 2027), seed=21)
    rules = _rules_syn()
    for e in d["events"]:
        if e["year"] == 2026:
            e["district"] = "syn"
    a = pipeline.build_forecast(d, 2026, rules, nsims=30, log=lambda *_: None, use_schedules=False)
    rng = np.random.default_rng(0)
    for e in d["events"]:
        if e["year"] == 2026:
            for m in d["matches"][e["key"]]:
                m["rs"], m["bs"] = int(rng.integers(0, 200)), int(rng.integers(0, 200))
    b = pipeline.build_forecast(d, 2026, rules, nsims=30, log=lambda *_: None, use_schedules=False)
    assert a["sel"]["selected"] == b["sel"]["selected"] and a["beta"] == b["beta"]
    assert all(abs(a["fc"][t]["mean"] - b["fc"][t]["mean"]) < 1e-12 for t in a["fc"])
    assert a["season"]["teams"] == b["season"]["teams"]
    assert max(a["z"]) == 2025                     # 2026 never reaches the rating history


def test_age_matched_analogs_use_same_age_and_history():
    d = synth.make_dataset(n_teams=700, years=range(2012, 2027), seed=5)
    _, es = ratings.run(ratings.EPA(carry=0.7, lr0=0.6), d)
    z = forecast.zscores(es)
    h = forecast.histories(z)
    X, y, meta = forecast.build_pairs(h, d["rookie"], min(z))
    an = forecast.Analog(k=40, min_pool=50).fit(X, y, meta)
    q = X[0]
    for band, lc in (("2", 2), ("1", 1), ("13+", 3)):
        idx, w, dist, level, n = an.neighbours(q, band, lc)
        if level == 0:
            assert all(meta[i][5] == band and meta[i][6] == lc for i in idx)
    # with 1 season of history only the rating level is compared: changing momentum features must not change neighbours
    q2 = q.copy(); q2[1] += 3.0; q2[3] += 2.0
    i1 = an.neighbours(q, "13+", 1)[0]; i2 = an.neighbours(q2, "13+", 1)[0]
    assert list(i1) == list(i2)


def test_tags_are_consistent():
    d = synth.make_dataset(n_teams=700, years=range(2012, 2027), seed=6)
    _, es = ratings.run(ratings.EPA(carry=0.7, lr0=0.6), d)
    z = forecast.zscores(es)
    for w in (0.0, 0.5):
        fc = forecast.predict_next(z, 2027, blend_w=w, rookie=d["rookie"])
        for v in fc.values():
            s, o = " ".join(v["shape_flags"]), " ".join(v["outlook_flags"])
            assert not ("big jump" in s and "big drop" in s)
            assert not ("did better" in o and "did worse" in o)
            assert not ("improve" in o and "regress" in o)
            if w == 0.0:
                assert "similar teams" not in o       # analog tags hidden while analogs have no weight


def test_scoring_helpers():
    from frc import score
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.6, 3000); o = (rng.random(3000) < p).astype(float)
    m = score.prob_metrics(p, o)
    assert m["skill"] > 0.05 and "expected" not in m and "actual" not in m     # the sum-of-probabilities check was removed as redundant
    assert all(abs(b["pred"] - b["actual"]) < 0.12 for b in m["bins"] if b["n"] > 100)     # calibrated by construction
    assert score.prob_metrics([0.5] * 5, [1] * 5) is None                                 # too few cases
    mk = lambda lvl, n, r, b: {"lvl": lvl, "set": 1, "num": n, "red": [1, 2, 3], "blue": [4, 5, 6], "rs": r, "bs": b}
    assert score.finals_outcome([mk("f", 1, 10, 5), mk("f", 2, 4, 9), mk("f", 3, 8, 2)]) == ({1, 2, 3}, {4, 5, 6})
    assert score.finals_outcome([mk("f", 1, 10, 5)]) is None                              # undecided
    ev = {"year": 2026, "key": "e", "type": 1}
    data = {"events": [ev], "matches": {"e": [mk("sf", 1, 1, 0), mk("sf", 1, 1, 0)] + [dict(mk("sf", 1, 1, 0), set=n) for n in (3, 13)] + [mk("f", 1, 10, 5), mk("f", 2, 9, 3)]}}
    sim = {"e": {"teams": {str(t): {"p_win": 0.5 if t <= 3 else 0.0, "p_finalist": 1.0 if t <= 6 else 0.0} for t in range(1, 25)}}}
    r = score.score_events(2026, data, sim, "double")
    assert r["events"] == 1 and round(r["win"]["base_rate"] * r["win"]["n"]) == 3


def test_advancement_not_scored_without_rosters():
    from frc import score
    rules = _rules_syn()
    season = {"teams": {t: {"model": "district", "district": "syn", "p_dcmp": 0.5, "p_cmp": 0.1} for t in range(60)}}
    data = {"events": [], "event_teams": {}, "matches": {}}
    r = score.score_advancement(2026, data, season, {"syn": "syn"})
    assert r["dcmp"] is None and r["cmp_district"] is None and "slots" not in r


def test_pooling_across_seasons():
    from frc import score
    rng = np.random.default_rng(3)
    def season(n, lo, hi):
        p = rng.uniform(lo, hi, n); return score.prob_metrics(p, (rng.random(n) < p).astype(float))
    a, b = season(2000, 0.02, 0.5), season(4000, 0.05, 0.7)
    pool = score.pool_prob([a, b, None])
    assert pool["n"] == 6000 and pool["seasons"] == 2
    assert sum(x["n"] for x in pool["bins"]) == 6000                                    # bins merge exactly
    assert abs(pool["brier"] - (2000 * a["brier"] + 4000 * b["brier"]) / 6000) < 1e-12
    assert abs(pool["skill"] - (1 - pool["brier"] / pool["brier_base"])) < 1e-12
    assert score.pool_prob([a])["brier"] == a["brier"] and score.pool_prob([None]) is None
    s1 = {"n": 100, "rmse_forecast": 0.6, "rmse_persistence": 0.7, "rmse_always_average": 1.0, "coverage_10_90": 0.8, "spearman": 0.7, "by_age": {}}
    s2 = {"n": 300, "rmse_forecast": 0.8, "rmse_persistence": 0.9, "rmse_always_average": 1.0, "coverage_10_90": 0.9, "spearman": 0.6, "by_age": {}}
    ps = score.pool_strength([s1, s2])
    assert abs(ps["rmse_forecast"] - ((100 * 0.36 + 300 * 0.64) / 400) ** 0.5) < 1e-12      # RMSE pools through the squares
    assert abs(ps["coverage_10_90"] - 0.875) < 1e-12
    rep = lambda y, ev, adv: {"year": y, "strength": s1, "matches": None, "events": ev, "advancement": adv}
    pr = score.pool_replays([rep(2022, None, None), rep(2023, {"events": 5, "win": a, "finalist": b}, None)])
    assert pr["seasons"] == [2022, 2023] and pr["events"]["seasons"] == [2023] and pr["advancement"] is None


def test_replayable_years():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
    import run
    played = [2016, 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026]
    ok, skipped = run.replayable_years(played, 2027, 4)
    assert ok == [2022, 2023, 2024, 2025, 2026]                                         # every year with 4+ earlier seasons
    reasons = {s["year"]: s["reason"] for s in skipped}
    assert set(reasons) == {2016, 2017, 2018, 2019, 2020, 2021} and "COVID" in reasons[2020] and "0 earlier" in reasons[2016]
    assert run.replayable_years(played, 2027, 4, only={2025})[0] == [2025]
    assert run.replayable_years(played, 2026, 4)[0] == [2022, 2023, 2024, 2025]          # never replays the target or later


def test_single_elimination_bracket_and_format_detection():
    from frc import score, simulate
    rng = np.random.default_rng(5)
    SA = np.array([3.0, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0])
    wins = np.zeros(8); fin = np.zeros(8); n = 4000
    for _ in range(n):
        w, f, th, fo, ww, wf = simulate.play_bracket_single(SA, 0.8, rng.random(24))
        assert len({w, f, th, fo}) == 4 and ww == 2 and wf in (0, 1)
        wins[w] += 1; fin[w] += 1; fin[f] += 1
    assert wins[0] > wins[3] > wins[7] and abs(wins.sum() - n) < 1e-9 and abs(fin.sum() - 2 * n) < 1e-9
    mk = lambda lvl, st: {"lvl": lvl, "set": st, "num": 1, "red": [1, 2, 3], "blue": [4, 5, 6], "rs": 1, "bs": 0}
    single = [mk("qf", i) for i in (1, 2, 3, 4)] + [mk("sf", 1), mk("sf", 2), mk("f", 1)]
    assert score.playoff_format(single) == "single8"
    assert score.playoff_format(single + [mk("sf", 9)]) == "double"
    assert score.playoff_format([mk("qf", 1), mk("f", 1)]) == "other" and score.playoff_format([]) is None
    ev = {"year": 2019, "key": "e", "type": 1}
    data = {"events": [ev], "matches": {"e": single + [dict(mk("f", 1), rs=9), dict(mk("f", 1), rs=9)]}}
    sim = {"e": {"teams": {str(t): {"p_win": 0.5, "p_finalist": 1.0} for t in range(1, 7)}}}
    assert score.score_events(2019, data, sim, "double")["events"] == 0                    # wrong format is not scored
    assert score.score_events(2019, data, sim, "single8")["events"] == 1


def test_trend3_is_reported_beside_the_others_without_changing_them():
    d, z, counts = _synthetic_history()
    stats = season_stats.season_stats(d)
    a = forecast.walk_forward(z, [2025, 2026], counts=counts)
    b = forecast.walk_forward(z, [2025, 2026], counts=counts, stats=stats)
    for k in ("persist", "ridge", "analog", "trend2", "blend", "blend2"):
        assert a[k] == b[k]
    assert "trend3" not in a and b["trend3"]["rmse"] < b["persist"]["rmse"]
    fc = forecast.predict_next(z, 2027, blend_w=0.0, rookie=d["rookie"], counts=counts, stats=stats, trend="trend3")
    assert all(v["mean"] == v["trend3"] for v in fc.values())


def test_season_stats_respect_the_cutoff():
    d = synth.make_dataset(n_teams=300, years=range(2022, 2027), seed=8)
    d["awards"] = {e["key"]: [{"type": 0, "teams": d["event_teams"][e["key"]][:1]}] for e in d["events"]}
    before = season_stats.season_stats(pipeline.cut(d, 2026))
    assert before and max(y for _, y in before) == 2025 and sum(v["impact"] for v in before.values()) > 0
    for e in d["events"]:                      # scramble everything from the target season on
        if e["year"] >= 2026:
            d["awards"][e["key"]] = []
            for m in d["matches"][e["key"]]:
                m["rs"], m["bs"] = m["bs"], m["rs"]
    assert season_stats.season_stats(pipeline.cut(d, 2026)) == before


def test_tiers_and_expected_points():
    tiers = insights.tiers({t: -t for t in range(100)})
    assert [sum(v == k for v in tiers.values()) for k in ("elite", "contender", "solid", "developing")] == [5, 15, 30, 50]
    rules = _rules_syn()
    curve = insights.event_points_curve(rules, 1.0, 2027, np.random.default_rng(0).normal(size=500), 0.6, nsims=150)
    weak, strong = insights.event_points(curve, -1.5), insights.event_points(curve, 2.5)
    assert strong["total"] > weak["total"] + 10
    assert abs(strong["total"] - sum(strong[k] for k in ("qual", "alliance", "playoff", "awards"))) < 0.11
    assert insights.match_points({"base": 10.0, "per_z": 5.0}, -9) == 0.0 and insights.match_points(None, 1.0) is None


def test_stage_blend_is_causal_symmetric_and_only_changes_match_odds():
    d = synth.make_dataset(n_teams=300, years=range(2021, 2027), seed=9)
    preds = {}
    for name in ("elo", "epa"):
        rec = {}
        ratings.run(ratings.MODELS[name](), d, on_match=lambda y, e, m, p, rec=rec: rec.__setitem__(m["key"], p))
        preds[name] = rec
    model = stage_blend.build(d, preds, [2025, 2026])
    assert model["test"]["logloss"] < math.log(2)
    feats = stage_blend.stage_features(d)
    keys = list(feats)[:200]
    swapped = {n: {k: 1 - p for k, p in v.items()} for n, v in preds.items()}
    assert np.allclose(stage_blend.apply(model, preds, keys, feats) + stage_blend.apply(model, swapped, keys, feats), 1.0)
    # weights are fitted before the test seasons: flipping those results must not change them
    for e in d["events"]:
        if e["year"] >= 2025:
            for m in d["matches"][e["key"]]:
                m["rs"], m["bs"] = m["bs"], m["rs"]
    assert np.allclose(stage_blend.build(d, preds, [2025, 2026])["gate_weights"], model["gate_weights"])
    sel = {"selected": {"kind": "single", "name": "elo"}, "preds": preds, "stage": {**model, "used": False}}
    k = keys[-1]
    assert ratings.selected_match_p(sel, k) == preds["elo"][k]
    sel["stage"]["used"] = True
    assert ratings.selected_match_p(sel, k) == model["preds"][k]


def test_kalman_is_symmetric_and_learns():
    from frc.kalman import Kalman
    k = Kalman()
    k.new_season()
    k.start_event({"year": 2016})
    strong, weak = [1, 2, 3], [4, 5, 6]
    assert abs(k.p_red(strong, weak) - 0.5) < 1e-9
    for _ in range(8):
        k.update(strong, weak, 120, 60)
    p = k.p_red(strong, weak)
    assert p > 0.8 and abs(p + k.p_red(weak, strong) - 1) < 1e-9
    k.end_event()
    assert k.strength(1) > k.strength(4)


def test_deep_match_net_is_antisymmetric_and_causal():
    from frc import deep, ratings, synth
    data = synth.make_dataset(n_teams=150, years=range(2016, 2019))
    table = deep.team_table(data)
    n = len(table["keys"])
    assert table["teams"].shape[:2] == (n, 6) and np.isfinite(table["teams"]).all()
    # inputs for a match must not change when later results change
    cut = {**data, "events": [e for e in data["events"] if e["year"] < 2018]}
    early = deep.team_table(cut)
    np.testing.assert_allclose(early["teams"], table["teams"][: len(early["keys"])], rtol=1e-5, atol=1e-5)
    rng = np.random.default_rng(0)
    net = deep.Net(table["teams"].shape[2], table["ctx"].shape[1], 4, seed=1)
    net.p["w"] = rng.normal(size=4).astype(np.float32)
    T, C, S = table["teams"][:50], table["ctx"][:50], rng.normal(size=(50, 4)).astype(np.float32)
    swapped = np.concatenate([T[:, 3:], T[:, :3]], axis=1)
    np.testing.assert_allclose(net.forward(T, C, S), -net.forward(swapped, C, -S), atol=1e-4)


def test_net_gradient_matches_finite_difference():
    from frc import deep
    rng = np.random.default_rng(3)
    net = deep.Net(5, 2, 3, seed=2)
    net.p = {k: v.astype(np.float64) for k, v in net.p.items()}
    T, C, S, y = rng.normal(size=(20, 6, 5)), rng.normal(size=(20, 2)), rng.normal(size=(20, 3)), rng.integers(0, 2, 20)
    loss = lambda: float(np.mean(np.logaddexp(0, net.forward(T, C, S)) - y * net.forward(T, C, S)))  # noqa
    z, cache = net.forward(T, C, S, train=True)
    grad = net.backward(cache, (1 / (1 + np.exp(-z)) - y) / len(y))
    for name in net.p:
        i = np.unravel_index(np.argmax(np.abs(grad[name])), grad[name].shape)
        old = net.p[name][i]
        net.p[name][i] = old + 1e-6
        up = loss()
        net.p[name][i] = old - 1e-6
        down = loss()
        net.p[name][i] = old
        assert abs((up - down) / 2e-6 - grad[name][i]) < 1e-5, name


def test_match_phases_map_every_season_to_four_numbers():
    from frc import phases
    b2024 = {"autoPoints": 20, "teleopPoints": 50, "endGameTotalStagePoints": 10, "foulPoints": 5}
    b2026 = {"totalAutoPoints": 60, "totalTeleopPoints": 240, "endGameTowerPoints": 20, "foulPoints": 0}
    assert phases.extract(b2024) == [20, 40, 10, 5]
    assert phases.extract(b2026) == [60, 220, 20, 0]
    assert phases.extract({"adjustPoints": 0}) is None
    assert phases.of_match({"red": b2024, "blue": None}) is None


def test_match_phase_ratings_use_only_earlier_matches():
    from frc import phases, ratings, synth
    data = synth.make_dataset(n_teams=120, years=range(2016, 2018))
    for ms in data["matches"].values():
        for m in ms:
            m["sb"] = {s: [m[k] * 0.3, m[k] * 0.5, m[k] * 0.2, 0.0] for s, k in (("red", "rs"), ("blue", "bs"))}
    keys = [m["key"] for _, _, m in ratings.chronological_matches(data)]
    params = ratings.GRID["kalman"][0]
    teams, anti = phases.team_phases(data, keys, params)
    assert teams.shape == (len(keys), 6, 9) and anti.shape == (len(keys), 4) and np.abs(anti).sum() > 0
    half = {**data, "events": [e for e in data["events"] if e["year"] == 2016]}
    early, _ = phases.team_phases(half, keys, params)
    n = sum(k.startswith("2016") for k in keys)
    np.testing.assert_allclose(early[:n], teams[:n], rtol=1e-5, atol=1e-6)


def test_other_prediction_sources_are_read_as_red_win_chances():
    from frc import rivals
    tba = {"match_predictions": {"qual": {"a_qm1": {"prob": 0.8, "winning_alliance": "blue"},
                                          "a_qm2": {"prob": 0.6, "winning_alliance": "red"}}, "playoff": None}}
    got = rivals.tba_probabilities(tba)
    assert abs(got["a_qm1"] - 0.2) < 1e-9 and got["a_qm2"] == 0.6 and rivals.tba_probabilities(None) == {}
    m13 = {"events": [{"key": "2025x", "matches": [{"key": "2025x_qm1", "pred": {"winProb": 0.7}},
                                                   {"key": "2025x_qm2", "unplayed": True, "pred": {"winProb": 0.1}}]}]}
    assert rivals.match13_probabilities(m13) == {"2025x_qm1": 0.7}
