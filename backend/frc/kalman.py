"""NEW. Kalman-filter rating models: every team's contribution is a mean AND an uncertainty.

Unlike the other rating models, which keep one number per team, this is a full Bayesian linear model:

    alliance score / season average = 1 + event offset + sum of the three contributions (+ noise)

* each team starts the season from a prior (last season's rating, blended with the preseason forecast when one is
  given) with a variance that says how sure we are,
* at an event the teams are estimated jointly, so learning about a partner also tells you about the others,
* variance grows a little with every match and between events, because robots improve,
* surprising results are clipped (one broken robot should not rewrite a rating),
* the win probability accounts for how unsure the six ratings are.

Unlike the other models it needs no season-wide score average: the scale is the running mean of the scores so far."""
import math

import numpy as np

SQRT2 = math.sqrt(2.0)


class Kalman:
    name = "kalman"
    wants_level = True                # ratings.run tells it whether a match is a playoff match
    normalize_scores = False          # it normalises by the running mean itself (no look-ahead)

    def __init__(self, v0=0.02, q=0.0003, q_ev=0.002, r=0.03, rs=1.0, carry=0.8, mix=0.8, voff=0.01, clip=2.5,
                 adapt=0.01, rookie_v=1.5, playoff_r=1.0, kappa=1.0,
                 power=1.0, win_bonus=0.0, defense=0.0, **kw):
        self.v0, self.q, self.q_ev, self.r0, self.rs, self.carry, self.mix = v0, q, q_ev, r, rs, carry, mix
        self.voff, self.clip, self.adapt, self.rookie_v, self.playoff_r, self.kappa = voff, clip, adapt, rookie_v, playoff_r, kappa
        self.power, self.win_bonus, self.defense = power, win_bonus, defense
        self.d = {}                                     # defence states, only when defense > 0
        self.m, self.v = {}, {}
        self.r = r
        self.seed_data, self._year, self._stats = None, None, None
        self.S, self.n_scores, self.off = 0.0, 0, 0.0
        self.played = {}
        self._reset_block()

    def attach(self, data):
        self.seed_data = data.get("seeds")

    # ---- lifecycle
    def _reset_block(self):
        self.idx, self.size = {}, 1                     # state 0 is the event's scoring offset
        self.x, self.P = np.zeros(64), np.zeros((64, 64))
        self.didx = {}
        self.x[0], self.P[0, 0] = self.off, self.voff

    def new_season(self):
        vals = [self.m[t] for t, c in self.played.items() if c >= 8]
        self._stats = (float(np.mean(vals)), float(np.std(vals)) + 1e-9) if len(vals) > 50 else None
        self.m = {t: self.carry * v for t, v in self.m.items()}
        self.v, self.played = {}, {}
        self.d = {t: (self.carry * m, None) for t, (m, _) in self.d.items()}
        self.S, self.n_scores, self.off, self.r = 0.0, 0, 0.0, self.r0

    def start_event(self, e):
        self._year = e["year"]
        self._reset_block()

    def end_event(self):
        for t, i in self.idx.items():
            self.m[t], self.v[t] = float(self.x[i]), float(self.P[i, i])
        for t, i in self.didx.items():
            self.d[t] = (float(self.x[i]), float(self.P[i, i]))
        self._reset_block()

    # ---- priors
    def _prior(self, t):
        mean, var = self.m.get(t), self.v.get(t)
        if var is not None:                              # already seen this season
            return mean, var + self.q_ev
        sd_, known = self.seed_data, mean is not None
        var = self.v0 if known else self.v0 * self.rookie_v
        if sd_ and self.mix > 0 and self._stats and self._year in sd_["seeds"]:
            mu, sd = self._stats
            zh = sd_["seeds"][self._year].get(t)
            if zh is None and not known:
                zh = sd_["rookie_z"].get(self._year)
            if zh is not None:
                base = mean if known else mu + sd * zh
                return (1 - self.mix) * base + self.mix * (mu + sd * zh), var
        return (mean if known else 0.0), var

    def _new_state(self, mean, var):
        i = self.size
        self.size += 1
        if i >= len(self.x):
            n = len(self.x) * 2
            x, P = np.zeros(n), np.zeros((n, n))
            x[:i], P[:i, :i] = self.x[:i], self.P[:i, :i]
            self.x, self.P = x, P
        self.x[i], self.P[i, i] = mean, var
        return i

    def _index(self, t):
        i = self.idx.get(t)
        if i is None:
            i = self.idx[t] = self._new_state(*self._prior(t))
        return i

    def _dindex(self, t):
        """State holding how many points team t takes away from the other alliance."""
        i = self.didx.get(t)
        if i is None:
            mean, var = self.d.get(t, (0.0, None))
            var = self.v0 * self.defense if var is None else var + self.q_ev * self.defense
            i = self.didx[t] = self._new_state(mean, var)
        return i

    def _states(self, red, blue):
        """State indices and their signs in the red-minus-blue margin."""
        ids = [self._index(t) for t in red] + [self._index(t) for t in blue]
        sign = [1.0] * len(red) + [-1.0] * len(blue)
        if self.defense > 0:                             # red defence lowers blue's score, so it adds to the margin
            ids += [self._dindex(t) for t in red] + [self._dindex(t) for t in blue]
            sign += [1.0] * len(red) + [-1.0] * len(blue)
        return ids, np.array(sign)

    # ---- prediction
    def strength(self, t):
        i = self.idx.get(t)
        return float(self.x[i]) if i is not None else self.m.get(t, 0.0)

    season_strength = strength

    def margin_var(self, red, blue):
        """(expected winning margin of red, its total variance), in units of the average alliance score."""
        ids, sg = self._states(red, blue)
        x, P = self.x, self.P
        mu = float(sg @ x[ids])
        return mu, float(sg @ P[np.ix_(ids, ids)] @ sg) + 2 * self.r

    def p_red(self, red, blue):
        mu, var = self.margin_var(red, blue)
        return 0.5 * (1.0 + math.erf(self.kappa * mu / math.sqrt(2 * max(var, 1e-9))))

    # ---- learning
    def _observe(self, ids, coef, y, noise):
        n = self.size
        x, P = self.x, self.P
        Ph = P[:n, ids] @ coef
        hPh = float(coef @ Ph[ids])
        var = hPh + noise
        innov = y - float(coef @ x[ids])
        lim = self.clip * math.sqrt(var)
        used = max(-lim, min(lim, innov))
        k = Ph / var
        x[:n] += k * used
        P[:n, :n] -= np.outer(k, Ph)
        return innov, hPh

    def update(self, red, blue, rs, bs, playoff=False):
        for s in (rs, bs):
            self.n_scores += 1
            self.S += (s - self.S) / self.n_scores
        S = max(self.S, 1.0)
        ids, coef = self._states(red, blue)
        for i in ids:
            self.P[i, i] += self.q
        for t in red + blue:
            self.played[t] = self.played.get(t, 0) + 1
        r = self.r * (self.playoff_r if playoff else 1.0)
        yr, yb = (max(rs, 0) / S) ** self.power, (max(bs, 0) / S) ** self.power
        # margin and total are independent pieces of information with different noise
        won = (rs > bs) - (rs < bs)
        innov, hPh = self._observe(ids, coef, (yr - yb) / self.power + self.win_bonus * won, 2 * r)
        if not playoff:
            self.r += self.adapt * (max((innov * innov - hPh) / 2, 0.2 * self.r0) - self.r)
        n = len(red) + len(blue)
        total = np.array([2.0] + [1.0] * n + [-1.0] * (len(ids) - n))      # defence lowers the total
        self._observe([0] + ids, total, (yr + yb - 2.0) / self.power, 2 * r * self.rs)
        self.off = float(self.x[0])


def season_states(data, params):
    """{(team, year): (z, sd, change)}: where the Kalman filter left each team at the end of each season (in that
    season's z units), how unsure it was, and how far the team moved during the season. No preseason forecast goes
    in (mix 0), so these are safe inputs for forecasting the next season."""
    from . import ratings                              # ratings imports this module, so import late
    model = Kalman(**{**params, "mix": 0.0})
    first, out, state = {}, {}, {"year": None}

    def close(year):
        rows = {t: (model.m[t], model.v[t], model.m[t] - first[t]) for t in first if t in model.v}
        vals = [v[0] for t, v in rows.items() if model.played.get(t, 0) >= 8]
        if len(vals) > 20:
            mu, sd = float(np.mean(vals)), float(np.std(vals)) + 1e-9
            out.update({(t, year): ((m - mu) / sd, math.sqrt(v) / sd, c / sd) for t, (m, v, c) in rows.items()})

    new_season = model.new_season

    def rolling_over():
        close(state["year"])
        first.clear()
        new_season()

    model.new_season = rolling_over

    def hook(y, e, m, p):
        state["year"] = y
        for t in m["red"] + m["blue"]:
            if t not in first:
                first[t] = model.strength(t)

    ratings.run(model, data, on_match=hook)
    if state["year"] is not None:
        close(state["year"])
    return out
