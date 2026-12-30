"""Per team-season facts that the single strength rating throws away: how form moved between events, playoff depth,
and judged awards. Inputs to Trend v3. Everything comes from the season it describes, so features built from season y
are known before season y+1 starts."""
from collections import defaultdict

import numpy as np

CHAMPIONSHIP = (2, 3, 4, 5)       # district championship, divisions, finals: attending one is itself a signal
IMPACT, WINNER, FINALIST, ENGINEERING_INSPIRATION = 0, 1, 2, 9    # TBA award_type numbers


def event_ratings(matches, lam=2.0):
    """One event's ridge OPR, standardised within the event. Returns (teams, z)."""
    teams = sorted({t for m in matches for t in m["red"] + m["blue"]})
    ix = {t: i for i, t in enumerate(teams)}
    A, y = np.zeros((2 * len(matches), len(teams))), np.zeros(2 * len(matches))
    for k, m in enumerate(matches):
        for j, (side, score) in enumerate((("red", "rs"), ("blue", "bs"))):
            A[2 * k + j, [ix[t] for t in m[side]]] = 1.0
            y[2 * k + j] = m[score]
    y = y / max(1.0, y.mean())
    w = np.linalg.solve(A.T @ A + lam * np.eye(len(teams)), A.T @ (y - y.mean()))
    return teams, (w - w.mean()) / (w.std() or 1.0)


def season_stats(data):
    """{(team, year): facts} from every non-offseason event in `data`."""
    acc = defaultdict(lambda: {"ev": [], "playoff": 0, "final": 0, "win": 0, "champ": 0, "w": 0.0, "q": 0,
                               "impact": 0, "ei": 0, "judged": 0})
    awards = data.get("awards") or {}
    for e in sorted(data["events"], key=lambda e: (e["year"], e["start"], e["key"])):
        if e["type"] not in (0, 1, 2, 3, 4, 5):
            continue
        y, k = e["year"], e["key"]
        ms = [m for m in data["matches"].get(k, []) if m["rs"] is not None and m["bs"] is not None]
        qm = [m for m in ms if m["lvl"] == "qm"]
        if len(qm) > 8:
            for t, v in zip(*event_ratings(qm)):
                acc[(t, y)]["ev"].append(float(v))
        for m in qm:
            for side, mine, other in (("red", "rs", "bs"), ("blue", "bs", "rs")):
                for t in m[side]:
                    a = acc[(t, y)]
                    a["w"] += 1.0 if m[mine] > m[other] else 0.0
                    a["q"] += 1
        for t in {t for m in ms if m["lvl"] != "qm" for t in m["red"] + m["blue"]}:
            acc[(t, y)]["playoff"] += 1
        wins, side_of = {"red": 0, "blue": 0}, {}
        for m in ms:
            if m["lvl"] != "f":
                continue
            if m["rs"] != m["bs"]:
                wins["red" if m["rs"] > m["bs"] else "blue"] += 1
            for side in ("red", "blue"):
                for t in m[side]:
                    side_of[t] = side
        for t, side in side_of.items():
            acc[(t, y)]["final"] += 1
            acc[(t, y)]["win"] += int(wins[side] > wins["blue" if side == "red" else "red"])
        if e["type"] in CHAMPIONSHIP:
            for t in data["event_teams"].get(k, []):
                acc[(t, y)]["champ"] = 1
        for aw in awards.get(k, []):
            kind = ("impact" if aw["type"] == IMPACT else "ei" if aw["type"] == ENGINEERING_INSPIRATION
                    else None if aw["type"] in (WINNER, FINALIST) else "judged")
            if kind:
                for t in aw["teams"]:
                    acc[(t, y)][kind] += 1
    return dict(acc)
