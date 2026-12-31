"""Other people's pre-match predictions, for the comparison page (Statbotics is handled in build_comparison.py).

* The Blue Alliance publishes a red-win probability for every match of most events (/event/{key}/predictions),
  computed match by match from earlier matches. It needs only the TBA key this project already uses.
* match13 (match13.com) publishes "xP" forecasts, frozen when each match is played. Its API needs a free account key
  (env MATCH13_KEY). Its data is "All rights reserved", so only summary scores are published here, never its
  match-by-match numbers."""
import json
import time
from pathlib import Path

import requests

MATCH13_BASE = "https://actions.match13.com"
MATCH13_PAGE = 1000          # one page costs 10 requests of the 60 a minute
MATCH13_PAUSE = 11.0


def _prob(value):
    return float(value) if isinstance(value, (int, float)) and 0.0 <= value <= 1.0 else None


def tba_probabilities(payload):
    """{match key: red-win probability} from a TBA event predictions response. TBA gives the chance of the side it
    picked, so it is flipped when that side is blue."""
    out = {}
    for level in ((payload or {}).get("match_predictions") or {}).values():
        for key, pred in (level or {}).items():
            p = _prob((pred or {}).get("prob"))
            side = (pred or {}).get("winning_alliance")
            if p is not None and side in ("red", "blue"):
                out[key] = p if side == "red" else 1.0 - p
    return out


def fetch_tba(events, client, log=print):
    out, missing = {}, 0
    for event in sorted(events):
        found = tba_probabilities(client.get(f"/event/{event}/predictions"))
        out.update(found)
        missing += not found
    log(f"TBA predictions: {len(out):,} matches; {missing} of {len(events)} events have none")
    return out


def match13_probabilities(payload):
    """{match key: red-win probability} from any match13 matches response (matches may be nested under events)."""
    out, stack = {}, [payload]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, dict):
            pred = item.get("pred")
            if isinstance(item.get("key"), str) and isinstance(pred, dict) and not item.get("unplayed"):
                p = _prob(pred.get("winProb"))
                if p is not None:
                    out[item["key"]] = p
            stack.extend(v for v in item.values() if isinstance(v, (dict, list)))
    return out


def fetch_match13(year, key, cache, log=print, session=None, pause=MATCH13_PAUSE):
    """One season of match13 forecasts. Finished seasons are kept in `cache`."""
    saved = Path(cache) / f"{year}.json"
    if saved.exists():
        return json.loads(saved.read_text())
    session = session or requests.Session()
    out, cursor, failures = {}, None, 0
    while True:
        params = {"limit": MATCH13_PAGE, **({"cursor": cursor} if cursor else {})}
        response = session.get(f"{MATCH13_BASE}/v1/years/{year}/matches", params=params, timeout=60,
                               headers={"Authorization": f"Bearer {key}"})
        if response.status_code == 429 and failures < 3:        # honour the limit, but never stall the build
            wait = float(response.headers.get("Retry-After", 60))
            if wait <= 600:
                failures += 1
                time.sleep(wait)
                continue
        response.raise_for_status()
        payload = response.json()
        out.update(match13_probabilities(payload))
        cursor = payload.get("nextCursor")
        time.sleep(pause)
        if not cursor:
            break
    log(f"match13 {year}: {len(out):,} matches")
    if out:
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(out))
    return out
