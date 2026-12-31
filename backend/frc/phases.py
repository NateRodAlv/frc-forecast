"""NEW. Match phases: how many points each alliance scored in autonomous, teleop, the endgame and from fouls.

TBA publishes a score breakdown from 2015 on, with field names that change every game, so they are mapped onto four
phases that mean the same thing every season. Each phase then gets its own Kalman filter, giving every team an
"auto rating", "teleop rating" and so on, all expressed in units of the season's average total score."""
import math

import numpy as np

from . import ratings
from .kalman import Kalman

FIRST_YEAR = 2015
PHASES = ("auto", "teleop", "endgame", "foul")
AUTO = ("totalAutoPoints", "autoPoints", "auto_points")
TELEOP = ("totalTeleopPoints", "teleopPoints", "teleop_points")
FOUL = ("foulPoints", "foul_points")
# the first group with any field present is that season's endgame; its fields are added up
ENDGAME = (("endGameTowerPoints",), ("endGameBargePoints",), ("endGameTotalStagePoints",),
           ("endGameChargeStationPoints", "endGameParkPoints"), ("endgamePoints",), ("habClimbPoints",),
           ("teleopTakeoffPoints",), ("teleopChallengePoints", "teleopScalePoints"))


def _first(side, names):
    for n in names:
        if isinstance(side.get(n), (int, float)):
            return float(side[n])
    return None


def extract(side):
    """[auto, teleop without endgame, endgame, foul points received] from one alliance's breakdown, or None."""
    if not isinstance(side, dict):
        return None
    auto, teleop = _first(side, AUTO), _first(side, TELEOP)
    if auto is None or teleop is None:
        return None
    end = 0.0
    for group in ENDGAME:
        if any(isinstance(side.get(n), (int, float)) for n in group):
            end = float(sum(side.get(n) or 0 for n in group))
            break
    return [auto, max(teleop - end, 0.0), end, _first(side, FOUL) or 0.0]


def of_match(breakdown):
    """{"red": [...], "blue": [...]} from TBA's score_breakdown, or None."""
    if not isinstance(breakdown, dict):
        return None
    red, blue = extract(breakdown.get("red")), extract(breakdown.get("blue"))
    return {"red": red, "blue": blue} if red and blue else None


def team_phases(data, keys, params):
    """For the matches in `keys`, what each phase's Kalman filter knew beforehand:
    teams (n, 6, 9) = rating and uncertainty per phase plus a "have phase data" flag, anti (n, 4) = red-minus-blue
    rating per phase. Matches or seasons without breakdowns are zeros."""
    index = {k: i for i, k in enumerate(keys)}
    teams = np.zeros((len(keys), 6, 2 * len(PHASES) + 1), dtype=np.float32)
    total, running = {}, {}                             # match key -> running mean alliance score of its season
    for y, e, m in ratings.chronological_matches(data):
        s = running.setdefault(y, [0.0, 0])
        for v in (m["rs"], m["bs"]):
            s[1] += 1
            s[0] += (v - s[0]) / s[1]
        total[m["key"]] = max(s[0], 1.0)
    params = {**params, "mix": 0.0, "power": 1.0, "win_bonus": 0.0, "defense": 0.0}
    for p, _ in enumerate(PHASES):
        matches = {k: [{**m, "rs": m["sb"]["red"][p], "bs": m["sb"]["blue"][p]} for m in ms if m.get("sb")]
                   for k, ms in data["matches"].items()}
        model = Kalman(**params)

        def hook(y, e, m, prob, model=model, p=p):
            i = index.get(m["key"])
            if i is None:
                return
            scale = max(model.S, 1.0) / total[m["key"]]
            for slot, t in enumerate(m["red"] + m["blue"]):
                j = model.idx[t]
                teams[i, slot, 2 * p] = model.x[j] * scale
                teams[i, slot, 2 * p + 1] = math.sqrt(max(model.P[j, j], 0.0)) * scale
                teams[i, slot, -1] = 1.0

        ratings.run(model, {**data, "matches": matches, "seeds": None}, on_match=hook)
    strength = teams[:, :, 0:2 * len(PHASES):2]
    return teams, (strength[:, :3].sum(1) - strength[:, 3:].sum(1))
