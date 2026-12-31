// Event simulator engine that runs in the browser. Mirrors backend/frc/simulate.py (same ranking-point model,
// snake draft, brackets and point values) so its odds agree with the published ones. No DOM code in here.
const Sim = (() => {
  const BONUS_A = -0.3, BONUS_B = 0.5, N_BONUS = 2, PLAYOFF_SHARPEN = 1.5, QUAL_ALPHA = 1.07, PICK_NOISE = 0.3;
  const MIN_TEAMS = 24;
  const logistic = (x) => 1 / (1 + Math.exp(-x));

  function rng(seed) {                       // mulberry32: small, fast, repeatable
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const normal = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

  function erf(x) {                          // series for small |x|, continued fraction for the tail
    const a = Math.abs(x);
    let y;
    if (a < 2.5) {
      let term = a, sum = a;
      for (let n = 1; n < 80; n++) { term *= -a * a / n; sum += term / (2 * n + 1); }
      y = sum * 2 / Math.sqrt(Math.PI);
    } else {
      let f = a;
      for (let n = 60; n > 0; n--) f = a + n / 2 / f;
      y = 1 - Math.exp(-a * a) / Math.sqrt(Math.PI) / f;
    }
    return x < 0 ? -y : y;
  }
  function erfinv(y) {
    let lo = -6, hi = 6;
    for (let i = 0; i < 70; i++) { const mid = (lo + hi) / 2; if (erf(mid) < y) lo = mid; else hi = mid; }
    return (lo + hi) / 2;
  }
  const qualPointsCache = {};
  function qualPoints(rank, n) {             // district points for a qualification finish
    const c = (qualPointsCache[n] ||= []);
    if (c[rank] == null) {
      const x = Math.max(-0.999999, Math.min(0.999999, (n - 2 * rank + 2) / (QUAL_ALPHA * n)));
      c[rank] = Math.ceil(erfinv(x) * (10 / erfinv(1 / QUAL_ALPHA)) + 12 - 1e-6);
    }
    return c[rank];
  }

  function shuffled(n, r) {
    const a = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    return a;
  }
  // random balanced schedule: every team plays about `perTeam` matches, six different teams in each
  function schedule(n, perTeam, r) {
    const count = Math.ceil((n * perTeam) / 6), flat = [], out = [];
    let i = 0;
    for (let m = 0; m < count; m++) {
      const six = [];
      while (six.length < 6) {
        if (i >= flat.length) flat.push(...shuffled(n, r));
        const t = flat[i++];
        if (!six.includes(t)) six.push(t);
      }
      out.push([six.slice(0, 3), six.slice(3)]);
    }
    return out;
  }

  const sum = (ids, S) => ids.reduce((a, i) => a + S[i], 0);
  // field: [{team, mean, sd}]. Draws how strong each team really is this tournament.
  const drawStrengths = (field, r) => field.map((t) => t.mean + t.sd * normal(r));

  function qualify(S, sched, beta, r) {
    const n = S.length, rp = Array(n).fill(0), w = Array(n).fill(0), l = Array(n).fill(0);
    const matches = sched.map(([red, blue]) => {
      const sr = sum(red, S), sb = sum(blue, S), redWins = r() < logistic(beta * (sr - sb));
      for (const t of redWins ? red : blue) { rp[t] += 2; w[t]++; }
      for (const t of redWins ? blue : red) l[t]++;
      const bonus = [[red, sr], [blue, sb]].map(([ids, s]) => {
        let got = 0;
        for (let k = 0; k < N_BONUS; k++) if (r() < logistic(BONUS_A + BONUS_B * s)) got++;
        for (const t of ids) rp[t] += got;
        return got;
      });
      return { red, blue, redWins, redBonus: bonus[0], blueBonus: bonus[1] };
    });
    const key = rp.map((v) => v + r() * 0.5);
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => key[b] - key[a]);
    return { matches, rp, w, l, order };
  }

  // Alliance selection after the given picks (team indexes, in order). Picks go 1→8 then 8→1. In the first round a
  // captain may invite a lower-seeded captain; the seeds below then move up and the next best team becomes captain.
  function selection(order, picks) {
    let next = 8;
    const alliances = order.slice(0, 8).map((c) => [c]);
    const picked = new Set();
    const turnOf = (k) => (k < 8 ? k : 15 - k);
    picks.forEach((t, k) => {
      const i = turnOf(k), j = alliances.findIndex((a, x) => x > i && a.length === 1 && a[0] === t);
      alliances[i].push(t);
      picked.add(t);
      if (k < 8 && j >= 0) {
        alliances.splice(j, 1);
        const used = new Set(alliances.flat());
        while (used.has(order[next])) next++;
        alliances.push([order[next++]]);
      }
    });
    const turn = picks.length < 16 ? turnOf(picks.length) : null;
    let available = [], captains = [];
    if (turn !== null) {
      // round 1: captains seeded below the picker are still free to invite
      const taken = new Set(picks.length < 8 ? [...picked, ...alliances.slice(0, turn + 1).flat()] : alliances.flat());
      available = order.filter((t) => !taken.has(t));
      if (picks.length < 8) captains = alliances.slice(turn + 1).map((a) => a[0]);
    }
    return { alliances, turn, round: picks.length < 8 ? 1 : 2, available, captains };
  }
  // the computer's choice: the strongest free team, with a little scouting error. It never invites a captain.
  function autoPick(state, S, noise) {
    return state.available.filter((t) => !state.captains.includes(t))
      .reduce((best, t) => (best === null || S[t] + noise[t] > S[best] + noise[best] ? t : best), null);
  }
  function autoSelect(order, S, noise, picks = []) {
    const out = picks.slice();
    while (out.length < 16) out.push(autoPick(selection(order, out), S, noise));
    return out;
  }

  // Runs a bracket of 8 alliances (indexes 0-7 by seed). decide(a, b, label) returns the winner of one match.
  function runBracket(doubleElim, decide, SA) {
    const play = (a, b, label) => { const w = decide(a, b, label); return w === a ? [a, b] : [b, a]; };
    const series = (a, b, label) => {
      let wa = 0, wb = 0;
      for (let g = 1; wa < 2 && wb < 2; g++) { if (play(a, b, `${label}, game ${g}`)[0] === a) wa++; else wb++; }
      return wa === 2 ? { w: a, l: b, ww: wa, lw: wb } : { w: b, l: a, ww: wb, lw: wa };
    };
    if (doubleElim) {
      const [w1, l1] = play(0, 7, "Match 1 · upper bracket"), [w2, l2] = play(3, 4, "Match 2 · upper bracket");
      const [w3, l3] = play(1, 6, "Match 3 · upper bracket"), [w4, l4] = play(2, 5, "Match 4 · upper bracket");
      const [w5] = play(l1, l2, "Match 5 · lower bracket"), [w6] = play(l3, l4, "Match 6 · lower bracket");
      const [w7, l7] = play(w1, w2, "Match 7 · upper bracket"), [w8, l8] = play(w3, w4, "Match 8 · upper bracket");
      const [w9] = play(l7, w6, "Match 9 · lower bracket"), [w10] = play(l8, w5, "Match 10 · lower bracket");
      const [w11, l11] = play(w7, w8, "Match 11 · upper final"), [w12, l12] = play(w9, w10, "Match 12 · lower bracket");
      const [w13, l13] = play(l11, w12, "Match 13 · lower final");
      const f = series(w11, w13, "Final");
      return { winner: f.w, finalist: f.l, third: l13, fourth: l12, winnerWins: f.ww, finalistWins: f.lw };
    }
    const q = [[0, 7], [3, 4], [1, 6], [2, 5]].map(([a, b], i) => series(a, b, `Quarterfinal ${i + 1}`).w);
    const s1 = series(q[0], q[1], "Semifinal 1"), s2 = series(q[2], q[3], "Semifinal 2");
    const f = series(s1.w, s2.w, "Final");
    const [third, fourth] = SA[s1.l] >= SA[s2.l] ? [s1.l, s2.l] : [s2.l, s1.l];
    return { winner: f.w, finalist: f.l, third, fourth, winnerWins: f.ww, finalistWins: f.lw };
  }
  const winChance = (SA, a, b, beta) => logistic(beta * PLAYOFF_SHARPEN * (SA[a] - SA[b]));
  const allianceStrengths = (alliances, S) => alliances.map((a) => sum(a, S));
  const randomDecider = (SA, beta, r) => (a, b) => (r() < winChance(SA, a, b, beta) ? a : b);

  // The playoffs so far: winners = results already decided, in match order. Returns the decided matches and either
  // the next match to play or the final placings.
  function playoffs(doubleElim, SA, winners) {
    const played = [], stop = {};
    let next = null;
    try {
      const result = runBracket(doubleElim, (a, b, label) => {
        if (played.length >= winners.length) { next = { a, b, label }; throw stop; }
        const winner = winners[played.length];
        played.push({ a, b, label, winner });
        return winner;
      }, SA);
      return { played, next: null, result };
    } catch (e) {
      if (e !== stop) throw e;
      return { played, next, result: null };
    }
  }

  // Chance of each of eight fixed alliances finishing first / in the final.
  function allianceOdds(field, alliances, beta, doubleElim, nsims, seed) {
    const r = rng(seed), win = Array(8).fill(0), final = Array(8).fill(0);
    for (let s = 0; s < nsims; s++) {
      const SA = allianceStrengths(alliances, drawStrengths(field, r));
      const res = runBracket(doubleElim, randomDecider(SA, beta, r), SA);
      win[res.winner]++;
      final[res.winner]++;
      final[res.finalist]++;
    }
    return alliances.map((_, i) => ({ p_win: win[i] / nsims, p_final: final[i] / nsims }));
  }

  // Many complete tournaments. sched = fixed published schedule (team indexes) or null for a new random one each time.
  function monteCarlo(field, { beta, doubleElim, perTeam = 10, sched = null, nsims = 2000, seed = 1 }) {
    const n = field.length, r = rng(seed);
    const acc = field.map((t) => ({ team: t.team, win: 0, final: 0, top8: 0, picked: 0, rank: 0, pts: 0 }));
    for (let s = 0; s < nsims; s++) {
      const S = drawStrengths(field, r), q = qualify(S, sched || schedule(n, perTeam, r), beta, r);
      q.order.forEach((t, k) => { acc[t].rank += k + 1; acc[t].pts += qualPoints(k + 1, n); if (k < 8) acc[t].top8++; });
      const noise = S.map(() => PICK_NOISE * normal(r)), picks = autoSelect(q.order, S, noise);
      const { alliances } = selection(q.order, picks);
      alliances.forEach((a, i) => { for (const t of a) acc[t].picked++; acc[a[0]].pts += 16 - i; });
      picks.forEach((t, k) => { acc[t].pts += 16 - k; });
      const SA = allianceStrengths(alliances, S), res = runBracket(doubleElim, randomDecider(SA, beta, r), SA);
      const give = (i, pts) => { for (const t of alliances[i]) acc[t].pts += pts; };
      give(res.winner, 20 + Math.min(10, 5 * res.winnerWins));
      give(res.finalist, 20 + Math.min(10, 5 * res.finalistWins));
      give(res.third, 13);
      give(res.fourth, 7);
      for (const t of alliances[res.winner]) { acc[t].win++; acc[t].final++; }
      for (const t of alliances[res.finalist]) acc[t].final++;
    }
    return acc.map((a) => ({ team: a.team, p_win: a.win / nsims, p_finalist: a.final / nsims, p_top8: a.top8 / nsims,
      p_playoffs: a.picked / nsims, exp_rank: a.rank / nsims, exp_pts: a.pts / nsims }));
  }

  return { MIN_TEAMS, PICK_NOISE, rng, normal, qualPoints, schedule, drawStrengths, qualify, selection, autoPick,
    autoSelect, runBracket, playoffs, winChance, allianceStrengths, allianceOdds, monteCarlo };
})();
if (typeof module !== "undefined") module.exports = Sim;
