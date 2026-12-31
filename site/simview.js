// The Simulator page: set up a field, then play a tournament step by step or run thousands of them. Everything is
// computed in this browser by sim.js. Uses the helpers in app.js.
const SimUI = { key: null, run: null };

const newSeed = () => Math.floor(Math.random() * 2 ** 32);
const UNKNOWN = { mean: -0.3, sd: 0.9 };          // a team with no forecast (same stand-in as the match predictor)
const eventRoster = (e) => {
  if (e.teams && e.teams.length) return e.teams;
  if (e.sim) return Object.keys(e.sim.teams).map(Number);
  return [...new Set((S.matches[e.key] || []).flatMap((m) => [...m.red, ...m.blue]))];
};
const parseTeams = (text) => [...new Set((text.match(/\d+/g) || []).map(Number).filter((n) => n > 0))];

function viewSimulate(key) {
  const events = S.events.filter((e) => eventRoster(e).length >= Sim.MIN_TEAMS).sort((a, b) => b.start.localeCompare(a.start) || a.name.localeCompare(b.name));
  if (SimUI.key !== (key || "")) { SimUI.key = key || ""; SimUI.run = null; }
  const picked = events.find((e) => e.key === key);
  const thisYear = S.meta.target_year, doubleFrom = S.meta.double_elim_from || 2023;

  const select = h("select", { id: "sim-event", "aria-label": "Event", style: "max-width:100%", onchange: (ev) => { location.hash = ev.target.value ? `#/simulate/${ev.target.value}` : "#/simulate"; } },
    h("option", { value: "" }, "Custom team list"), events.map((e) => h("option", { value: e.key }, `${e.year} · ${e.name}`)));
  select.value = picked ? picked.key : "";
  const box = h("textarea", { id: "sim-teams", rows: 4, "aria-label": "Team numbers", placeholder: "Team numbers, separated by spaces or commas" });
  box.value = picked ? eventRoster(picked).slice().sort((a, b) => a - b).join(" ") : (SimUI.custom || "");
  const count = h("span", { class: "muted small" });
  const recount = () => {
    const ids = parseTeams(box.value), unknown = ids.filter((t) => !S.byNum[t]).length;
    count.textContent = `${ids.length} teams` + (unknown ? ` (${unknown} without a forecast, treated as slightly below average)` : "") + (ids.length < Sim.MIN_TEAMS ? ` · need at least ${Sim.MIN_TEAMS}` : "");
    if (!picked) SimUI.custom = box.value;
  };
  box.addEventListener("input", recount);
  recount();
  const per = h("input", { type: "number", id: "sim-per", min: 4, max: 14, value: 10, style: "width:70px" });
  const published = picked ? (S.matches[picked.key] || []).filter((m) => m.lvl === "qm").sort((a, b) => a.num - b.num) : [];
  const useReal = h("input", { type: "checkbox", id: "sim-real" });
  useReal.checked = published.length > 0;
  const format = h("select", { id: "sim-format" }, h("option", { value: "double" }, "Double elimination (2023 on)"), h("option", { value: "single" }, "Best-of-3 single elimination (before 2023)"));
  format.value = (picked ? picked.year : thisYear) >= doubleFrom ? "double" : "single";
  const msg = h("p", { class: "neg" });
  const out = h("div", {});

  function setup() {
    const ids = parseTeams(box.value);
    msg.textContent = "";
    if (ids.length < Sim.MIN_TEAMS) { msg.textContent = `Enter at least ${Sim.MIN_TEAMS} teams: eight alliances of three.`; return null; }
    if (ids.length > 100) { msg.textContent = "Use 100 teams or fewer."; return null; }
    const field = ids.map((t) => { const f = S.byNum[t]?.forecast || UNKNOWN; return { team: t, mean: f.mean, sd: f.sd }; });
    const perTeam = Math.max(4, Math.min(14, Math.round(+per.value) || 10));
    let sched = null;
    if (useReal.checked && published.length) {
      const at = new Map(ids.map((t, i) => [t, i]));
      if (published.every((m) => [...m.red, ...m.blue].every((t) => at.has(t)))) sched = published.map((m) => [m.red.map((t) => at.get(t)), m.blue.map((t) => at.get(t))]);
      else msg.textContent = "The team list no longer matches the published schedule, so a random schedule was used.";
    }
    return { field, perTeam, sched, doubleElim: format.value === "double", beta: S.meta.beta };
  }

  function playOne() {
    const cfg = setup();
    if (!cfg) return;
    const r = Sim.rng(newSeed());
    const form = Sim.drawStrengths(cfg.field, r);
    const sched = cfg.sched || Sim.schedule(cfg.field.length, cfg.perTeam, r);
    SimUI.run = { ...cfg, form, quals: Sim.qualify(form, sched, cfg.beta, r), noise: form.map(() => Sim.PICK_NOISE * Sim.normal(r)), real: !!cfg.sched, picks: [], winners: [], oddsSeed: newSeed() };
    drawRun(out);
  }

  function playMany() {
    const cfg = setup();
    if (!cfg) return;
    SimUI.run = null;
    const nsims = 5000;
    out.replaceChildren(h("p", { class: "muted" }, `Running ${nsims} tournaments…`));
    setTimeout(() => {
      const rows = Sim.monteCarlo(cfg.field, { ...cfg, nsims, seed: newSeed() }).sort((a, b) => b.p_win - a.p_win);
      out.replaceChildren(
        chartCard(`${nsims} simulated tournaments`, "Chance of being on the winning alliance, top 12. Run it again and the numbers move by about a point: that is simulation noise.",
          barChart(rows.slice(0, 12).map((x) => ({ label: teamLabel(x.team), value: x.p_win })), (v) => pct(v, 0))),
        table([{ label: "Team", left: true, render: (x) => teamLabel(x.team) },
          { label: "Win event", render: (x) => bar(x.p_win) }, { label: "Finalist", render: (x) => pct(x.p_finalist) },
          { label: "Make playoffs", render: (x) => pct(x.p_playoffs) }, { label: "Top 8 seed", render: (x) => pct(x.p_top8) },
          { label: "Exp. rank", render: (x) => x.exp_rank.toFixed(1) }, { label: "Exp. points", tip: "District-style points from ranking, selection and playoffs. Awards are not included.", render: (x) => x.exp_pts.toFixed(1) }], rows));
    }, 30);
  }

  app.replaceChildren(
    h("h1", {}, "Event simulator"),
    h("p", { class: "muted" }, "Play out an event in your browser: a qualification schedule, the rankings, alliance selection and the playoffs. Choose the picks and match winners yourself, or let the computer."),
    h("div", { class: "card" },
      h("div", { class: "row" }, h("label", {}, "Start from ", select), h("button", { class: "secondary", onclick: () => { SimUI.custom = S.teams.map((t) => [Math.random(), t.team]).sort((a, b) => a[0] - b[0]).slice(0, 36).map((x) => x[1]).sort((a, b) => a - b).join(" "); if (picked) location.hash = "#/simulate"; else { box.value = SimUI.custom; recount(); } } }, "Random 36 teams")),
      box, h("div", {}, count),
      h("div", { class: "row" }, h("label", {}, "Matches per team ", per), h("label", {}, "Playoffs ", format),
        published.length ? h("label", {}, useReal, " Use the published qualification schedule") : null),
      h("div", { class: "row" }, h("button", { id: "sim-one", onclick: playOne }, "Play one tournament"), h("button", { id: "sim-many", class: "secondary", onclick: playMany }, "Run 5,000 and show the odds")),
      msg,
      h("p", { class: "muted small" }, `Uses the ${thisYear} forecast for every team, even for an older event. Each tournament draws how good each team turns out to be, so upsets happen. Bonus ranking points are a stand-in until the game is known, and awards are left out.`)),
    out);
  if (SimUI.run) drawRun(out);
}

// ---------- one tournament, step by step
function drawRun(out) {
  const run = SimUI.run, q = run.quals, num = (i) => run.field[i].team;
  const names = (ids) => ids.flatMap((i, k) => [k ? ", " : "", teamLink(num(i))]);
  const redraw = (focus) => { const y = window.scrollY; drawRun(out); window.scrollTo(0, y); if (focus) document.getElementById(focus)?.focus({ preventScroll: true }); };

  const rankRows = q.order.map((i, k) => ({ i, seed: k + 1 }));
  const rankings = table([{ label: "Seed", left: true, render: (x) => x.seed }, { label: "Team", left: true, render: (x) => teamLabel(num(x.i)) },
    { label: "RP", render: (x) => q.rp[x.i] }, { label: "W-L", render: (x) => `${q.w[x.i]}-${q.l[x.i]}` },
    { label: "Forecast", tip: "Strength the model expected (0 = average team)", render: (x) => fx(run.field[x.i].mean) },
    { label: "This run", tip: "How strong the team turned out to be in this simulated tournament", render: (x) => fx(run.form[x.i]) }], rankRows);
  const qualRows = q.matches.map((m, k) => ({ ...m, n: k + 1 }));
  const qualTable = table([{ label: "Match", left: true, render: (m) => m.n },
    { label: "Red", left: true, render: (m) => h("span", { class: "match-red" }, names(m.red)) },
    { label: "Blue", left: true, render: (m) => h("span", { class: "match-blue" }, names(m.blue)) },
    { label: "Winner", left: true, render: (m) => h("span", { class: m.redWins ? "match-red" : "match-blue" }, m.redWins ? "Red" : "Blue") },
    { label: "Bonus RP", tip: "Red – blue", render: (m) => `${m.redBonus}–${m.blueBonus}` }], qualRows);

  // alliance selection
  const sel = Sim.selection(q.order, run.picks);
  const done = sel.turn === null;
  let onClock = null;
  if (!done) {
    const choices = [...sel.available].sort((a, b) => run.field[b].mean - run.field[a].mean);
    const label = (i) => `${num(i)} ${tname(num(i))} · seed ${q.order.indexOf(i) + 1} · ${fx(run.field[i].mean)}${sel.captains.includes(i) ? " · captain" : ""}`;
    const pick = h("select", { id: "sim-pick", "aria-label": "Team to invite", style: "max-width:100%" }, choices.map((i) => h("option", { value: i }, label(i))));
    onClock = h("div", { class: "card" },
      h("p", {}, h("b", {}, `Alliance ${sel.turn + 1} is picking`), ` (captain ${num(sel.alliances[sel.turn][0])}, round ${sel.round})`),
      h("div", { class: "row" }, pick,
        h("button", { id: "sim-invite", onclick: () => { run.picks.push(+pick.value); redraw("sim-pick"); } }, "Invite"),
        h("button", { id: "sim-auto", class: "secondary", onclick: () => { run.picks.push(Sim.autoPick(sel, run.form, run.noise)); redraw("sim-auto"); } }, "Computer picks"),
        h("button", { id: "sim-autoall", class: "secondary", onclick: () => { run.picks = Sim.autoSelect(q.order, run.form, run.noise, run.picks); redraw(); } }, "Computer finishes selection")));
  }
  const allianceTable = table([{ label: "Alliance", left: true, render: (a) => a.n },
    { label: "Captain", left: true, render: (a) => teamLabel(num(a.ids[0])) },
    { label: "1st pick", left: true, render: (a) => (a.ids[1] == null ? "–" : teamLabel(num(a.ids[1]))) },
    { label: "2nd pick", left: true, render: (a) => (a.ids[2] == null ? "–" : teamLabel(num(a.ids[2]))) },
    { label: "Forecast", tip: "Sum of the three forecast strengths", render: (a) => fx(a.ids.reduce((s, i) => s + run.field[i].mean, 0)) }],
    sel.alliances.map((ids, k) => ({ ids, n: k + 1 })));
  const undoPick = run.picks.length ? h("button", { id: "sim-undopick", class: "secondary", onclick: () => { run.picks.pop(); run.winners = []; redraw(); } }, "Undo last pick") : null;

  // playoffs
  let playoffParts = [];
  if (done) {
    const SA = Sim.allianceStrengths(sel.alliances, run.form);
    const po = Sim.playoffs(run.doubleElim, SA, run.winners);
    const r = Sim.rng(newSeed());
    const simNext = (a, b) => (r() < Sim.winChance(SA, a, b, run.beta) ? a : b);
    const who = (a) => h("span", {}, h("b", {}, `Alliance ${a + 1}`), " ", h("span", { class: "muted small" }, sel.alliances[a].map(num).join(" · ")));
    const odds = Sim.allianceOdds(run.field, sel.alliances, run.beta, run.doubleElim, 4000, run.oddsSeed);
    const playAll = () => { let state = po; while (state.next) { run.winners.push(simNext(state.next.a, state.next.b)); state = Sim.playoffs(run.doubleElim, SA, run.winners); } redraw(); };
    let now;
    if (po.next) {
      const { a, b, label } = po.next;
      now = h("div", { class: "card" }, h("p", {}, h("b", {}, label)), h("p", {}, who(a), h("span", { class: "sep" }, "vs"), who(b)),
        h("div", { class: "row" },
          h("button", { id: "sim-play", onclick: () => { run.winners.push(simNext(a, b)); redraw("sim-play"); } }, "Simulate this match"),
          h("button", { class: "secondary", onclick: () => { run.winners.push(a); redraw("sim-play"); } }, `Alliance ${a + 1} wins`),
          h("button", { class: "secondary", onclick: () => { run.winners.push(b); redraw("sim-play"); } }, `Alliance ${b + 1} wins`),
          h("button", { id: "sim-playall", class: "secondary", onclick: playAll }, "Simulate the rest")));
    } else {
      const res = po.result;
      now = h("div", { class: "card" }, h("div", { class: "prob" }, `Alliance ${res.winner + 1} wins`), h("p", {}, names(sel.alliances[res.winner])),
        h("p", { class: "muted small" }, `Finalist: alliance ${res.finalist + 1}. Third: alliance ${res.third + 1}. Fourth: alliance ${res.fourth + 1}.`));
    }
    playoffParts = [h("h2", {}, "3. Playoffs"), now,
      po.played.length ? h("div", { class: "row" },
        h("button", { class: "secondary", onclick: () => { run.winners.pop(); redraw(); } }, "Undo last match"),
        h("button", { id: "sim-replay", class: "secondary", onclick: () => { run.winners = []; redraw(); } }, "Restart playoffs")) : null,
      po.played.length ? table([{ label: "Match", left: true, render: (m) => m.label },
        { label: "Alliances", left: true, render: (m) => `${m.a + 1} vs ${m.b + 1}` }, { label: "Winner", left: true, render: (m) => h("b", {}, `Alliance ${m.winner + 1}`) }], po.played) : null,
      h("h2", {}, "Odds for these alliances"),
      h("p", { class: "muted small" }, "Before any playoff match, from the forecast alone (4,000 simulated brackets). Use it to see what a different set of picks would have done."),
      table([{ label: "Alliance", left: true, render: (x) => who(x.a) }, { label: "Win event", render: (x) => bar(x.p_win) }, { label: "Reach final", render: (x) => pct(x.p_final) }],
        odds.map((o, a) => ({ ...o, a })))];
  }

  const keep = out.querySelector("details.sim-matches")?.open;
  out.replaceChildren(...[
    h("h2", {}, "1. Qualification"),
    h("p", { class: "muted small" }, run.real ? "Published schedule, simulated results." : "Random schedule, simulated results."),
    h("details", { class: "card sim-matches", open: keep ? "" : null }, h("summary", {}, `All ${q.matches.length} qualification matches`), qualTable),
    h("details", { class: "card", open: run.picks.length ? null : "" }, h("summary", {}, "Final rankings"), rankings),
    h("h2", {}, "2. Alliance selection"),
    onClock,
    allianceTable,
    undoPick ? h("div", { class: "row" }, undoPick) : null,
    ...playoffParts,
  ].filter(Boolean));
}
