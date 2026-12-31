"""The browser event simulator (site/sim.js) must agree with the Python one it mirrors."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from frc import simulate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs node")


def run_js(payload):
    out = subprocess.run(["node", str(ROOT / "tests" / "sim_parity.js")], input=json.dumps(payload),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.parametrize("year", [2019, 2027])
def test_browser_simulator_matches_python(year):
    n, m, beta = 36, 6000, 1.0
    mu = np.linspace(2.0, -1.5, n)
    sd = np.full(n, 0.6)
    rules = json.loads((ROOT / "config" / "rules.json").read_text())
    py = simulate.Sim(rules, beta=beta, nsims=m, seed=3)
    py.single_elim = year < simulate.DOUBLE_ELIM_FROM
    S = mu[:, None] + sd[:, None] * py.rng.normal(size=(n, m))
    sched = py.schedule(n)          # one fixed schedule for both, so schedule luck cancels out
    r = py.event(list(range(n)), mu, S, {}, year, rules["district_points"]["awards"], sched)
    js = run_js({"field": [{"team": i, "mean": float(mu[i]), "sd": float(sd[i])} for i in range(n)],
                 "beta": beta, "doubleElim": not py.single_elim, "nsims": m, "seed": 5, "sched": sched})
    rows = js["rows"]
    assert js["qual_points"] == [int(v) for v in simulate.qual_points(np.arange(1, n + 1), n)]
    for key, ref, tol in (("p_win", r["won"].mean(1), 0.025), ("p_finalist", r["finalist"].mean(1), 0.03),
                          ("p_top8", (r["rank"] <= 8).mean(1), 0.03), ("exp_rank", r["rank"].mean(1), 0.5),
                          ("exp_pts", (r["qual"] + r["as"] + r["po"]).mean(1), 0.8)):
        assert np.abs(np.array([x[key] for x in rows]) - ref).max() < tol, key
    assert sum(x["p_win"] for x in rows) == pytest.approx(3.0)


def test_browser_brackets_and_selection():
    js = run_js({"field": [{"team": i, "mean": 0.0, "sd": 0.5} for i in range(24)], "beta": 1.0,
                 "doubleElim": True, "nsims": 10, "seed": 1})
    double, single = js["checks"]
    assert double["matches"] == 15 and double["result"]["winner"] == 0       # 13 matches + a 2-0 final
    assert single["matches"] == 14 and single["result"]["winner"] == 0       # seven 2-0 series
    # alliance 1 invites seed 4: the seeds below move up and seed 9 becomes the last captain
    assert js["captains_after_invite"] == [0, 1, 2, 4, 5, 6, 7, 8]
    assert js["second_turn_can_invite"] == [2, 4, 5, 6, 7, 8]
    assert js["first_available"] == list(range(1, 30))             # lower captains can be invited in round 1
    teams = [t for a in js["full"] for t in a]
    assert len(teams) == 24 and len(set(teams)) == 24 and all(len(a) == 3 for a in js["full"])
