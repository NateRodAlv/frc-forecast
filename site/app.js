/* FRC Forecast front end: static, reads ./data/*.json produced by backend/run.py. No frameworks, no build step. */
const S = { meta: null, teams: [], byNum: {}, events: [], matches: {}, sort: { key: "rank", dir: 1 } };
const app = document.getElementById("app");

// ---------- tiny safe DOM helper (never uses innerHTML, so TBA strings can't inject markup)
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) el.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) el.append(k.nodeType ? k : document.createTextNode(String(k)));
  return el;
}
const svg = (tag, attrs, ...kids) => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
  for (const k of kids.flat()) if (k != null) el.append(k.nodeType ? k : document.createTextNode(String(k)));
  return el;
};
const pct = (p, d = 1) => (p == null ? "–" : (p * 100).toFixed(p > 0 && p < 0.001 ? 2 : d) + "%");
const fx = (v, d = 2) => (v == null ? "–" : (v > 0 ? "+" : "") + v.toFixed(d));
const link = (href, text) => h("a", { href }, text);
const teamLink = (n) => link(`#/team/${n}`, String(n));
const tname = (n) => (S.byNum[n] && S.byNum[n].name) || "";
function bar(p) { return h("span", {}, pct(p), h("span", { class: "barbg" }, h("span", { class: "bar", style: `width:${Math.min(100, p * 100)}%` }))); }

async function load() {
  const get = (f) => fetch(`data/${f}`).then((r) => { if (!r.ok) throw new Error(f + " " + r.status); return r.json(); });
  [S.meta, S.teams, S.events, S.matches] = await Promise.all(["meta.json", "teams.json", "events.json", "matches.json"].map(get));
  S.teams.forEach((t) => (S.byNum[t.team] = t));
  document.getElementById("gen").textContent = " Updated " + new Date(S.meta.generated).toLocaleString() + ".";
  const warn = [...(S.meta.warnings || [])];
  if (warn.length) { const b = document.getElementById("banner"); b.hidden = false; b.textContent = warn.join("  •  "); }
}

// ---------- plain-language helpers and charts (NEW)
const TIER_TEXT = { elite: "Top 5% of teams in the forecast", contender: "Top 20% of teams in the forecast", solid: "Top half of teams in the forecast", developing: "Bottom half of teams in the forecast" };
const tierName = (k) => ((S.meta.tiers || []).find((x) => x.key === k) || {}).label || "–";
const tierBadge = (k) => (k ? h("span", { class: "tier " + k, title: TIER_TEXT[k] || "" }, tierName(k)) : "–");
const PARTS = [["qual", "Qualification ranking"], ["alliance", "Alliance selection"], ["playoff", "Playoffs"], ["awards", "Awards"]];
const teamLabel = (n) => h("span", {}, teamLink(n), " ", h("span", { class: "muted small" }, tname(n)));
const chartCard = (title, help, ...body) => h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, title), help ? h("p", { class: "muted small" }, help) : null, ...body);

// horizontal bars, one series. rows: [{label (node), value, tip}]
function barChart(rows, fmt, max) {
  const top = max || Math.max(...rows.map((r) => r.value), 1e-9);
  return h("div", { class: "chart" }, rows.map((r) => h("div", { class: "crow", title: r.tip || "" },
    h("div", { class: "clabel" }, r.label),
    h("div", { class: "ctrack" }, h("div", { class: "cfill", style: `width:${(100 * Math.max(0, r.value)) / top}%` })),
    h("div", { class: "cval" }, fmt(r.value)))));
}

// stacked bars: where a team's expected points come from
function pointsChart(rows) {
  const top = Math.max(...rows.map((r) => r.total), 1e-9);
  return h("div", {},
    h("div", { class: "legend" }, PARTS.map(([k, name]) => h("span", {}, h("i", { class: "sw " + k }), name))),
    h("div", { class: "chart" }, rows.map((r) => h("div", { class: "crow" },
      h("div", { class: "clabel" }, r.label),
      h("div", { class: "ctrack" }, h("div", { class: "cstack", style: `width:${(100 * r.total) / top}%` },
        PARTS.map(([k, name]) => (r[k] > 0 ? h("div", { class: "seg " + k, style: `flex:${r[k]} 1 0`, title: `${name}: ${r[k].toFixed(1)} pts` }) : null)))),
      h("div", { class: "cval" }, r.total.toFixed(1))))));
}

// dot = forecast strength, line = likely range (8 times in 10). 0 = average team.
function rangeChart(rows) {
  const lo = Math.min(-1, ...rows.map((r) => r.lo)), hi = Math.max(1, ...rows.map((r) => r.hi));
  const at = (v) => (100 * (v - lo)) / (hi - lo);
  return h("div", { class: "chart" }, rows.map((r) => h("div", { class: "crow", title: `Forecast ${fx(r.mean)}, likely range ${fx(r.lo)} to ${fx(r.hi)}` },
    h("div", { class: "clabel" }, r.label),
    h("div", { class: "ctrack range" },
      h("div", { class: "zero", style: `left:${at(0)}%` }),
      h("div", { class: "whisker", style: `left:${at(r.lo)}%;width:${at(r.hi) - at(r.lo)}%` }),
      h("div", { class: "dot", style: `left:${at(r.mean)}%` })),
    h("div", { class: "cval" }, fx(r.mean, 1)))));
}

const teamRange = (n) => {
  const f = S.byNum[n] && S.byNum[n].forecast;
  return f ? { label: teamLabel(n), mean: f.mean, lo: f.mean - 1.2816 * f.sd, hi: f.mean + 1.2816 * f.sd } : null;
};

// ---------- views
function table(cols, rows, opts = {}) {
  const sortState = opts.sort;
  const head = h("tr", {}, cols.map((c) => h("th", { class: c.left ? "l" : "", title: c.tip || "", onclick: sortState ? () => { sortState.dir = sortState.key === c.key ? -sortState.dir : (c.defDir || -1); sortState.key = c.key; opts.rerender(); } : null },
    c.label + (sortState && sortState.key === c.key ? (sortState.dir > 0 ? " ▲" : " ▼") : ""))));
  const body = rows.map((r) => h("tr", {}, cols.map((c) => h("td", { class: (c.left ? "l " : "") + (c.cls || "") }, c.render ? c.render(r) : r[c.key]))));
  return h("div", { class: "tablewrap" }, h("table", {}, h("thead", {}, head), h("tbody", {}, body)));
}

const UP_RE = /improve|jump|rebound|did better/, DOWN_RE = /regress|drop|below|did worse/;
const pill = (f) => h("span", { class: "pill " + (UP_RE.test(f) ? "up" : DOWN_RE.test(f) ? "down" : "") }, f);
// compact (table): last-season tags, an arrow, then outlook tags
function flagPills(fc) {
  const shape = fc.shape_flags || fc.flags || [], out = fc.outlook_flags || [];
  return [...shape.map(pill), out.length ? h("span", { class: "sep" }, shape.length ? "→" : "outlook:") : null, ...out.map(pill)];
}
// labelled (team page)
function flagGroups(fc) {
  const shape = fc.shape_flags || fc.flags || [], out = fc.outlook_flags || [];
  return [shape.length ? h("span", { class: "muted small" }, "Last season: ") : null, ...shape.map(pill),
    out.length ? h("span", { class: "muted small", style: "margin-left:8px" }, "Outlook: ") : null, ...out.map(pill)];
}

function viewRankings() {
  const q = (location.hash.split("?q=")[1] || "").toLowerCase();
  const rerender = () => draw();
  let rows = S.teams.filter((t) => !q || String(t.team).includes(q) || (t.name || "").toLowerCase().includes(q));
  const keyf = { rank: (t) => t.rank, team: (t) => t.team, mean: (t) => t.forecast.mean, now: (t) => t.z_now ?? -9,
    pts: (t) => t.exp_event?.total ?? -1, tier: (t) => -t.rank,
    delta: (t) => t.forecast.mean - (t.z_now ?? t.forecast.mean), dcmp: (t) => (t.adv.p_dcmp ?? t.adv.p_direct ?? -1), cmp: (t) => t.adv.p_cmp ?? -1 }[S.sort.key] || ((t) => t.rank);
  function draw() {
    rows = rows.slice().sort((a, b) => (keyf(a) - keyf(b)) * S.sort.dir);
    const cols = [
      { key: "rank", label: "#", defDir: 1, render: (t) => t.rank },
      { key: "team", label: "Team", left: true, defDir: 1, render: (t) => h("span", {}, teamLink(t.team), " ", h("span", { class: "muted small" }, t.name || "")) },
      { key: "mean", label: `${S.meta.target_year} forecast`, tip: "Predicted strength in standard deviations above the field average", render: (t) => `${fx(t.forecast.mean)} ± ${t.forecast.sd.toFixed(2)}` },
      { key: "tier", label: "Level", render: (t) => tierBadge(t.tier) },
      { key: "pts", label: "Pts/event", tip: "District-style ranking points expected at a typical event (age bonus not included)", render: (t) => (t.exp_event ? t.exp_event.total.toFixed(1) : "–") },
      { key: "now", label: "Last season", render: (t) => fx(t.z_now) },
      { key: "delta", label: "Δ", tip: "Forecast minus last season", render: (t) => { const d = t.forecast.mean - (t.z_now ?? t.forecast.mean); return h("span", { class: d > 0.05 ? "pos" : d < -0.05 ? "neg" : "" }, fx(d)); } },
      { key: "dcmp", label: "DCMP/Direct", tip: "P(qualify for district championship) or P(direct Worlds spot at a regional)", render: (t) => pct(t.adv.p_dcmp ?? t.adv.p_direct) },
      { key: "cmp", label: "Worlds", render: (t) => (t.adv.p_cmp != null ? bar(t.adv.p_cmp) : "–") },
      { key: "flags", label: "Trend signals", left: true, cls: "flags rankflags", render: (t) => flagPills(t.forecast) },
    ];
    app.replaceChildren(h("h1", {}, `Team rankings — ${S.meta.target_year} forecast`),
      h("p", { class: "muted" }, "Strength is an end-of-season rating standardised within each year (0 = average team, +1 = one standard deviation better). ",
        "The forecast comes from the team's own history plus how teams with similar trajectories actually did."),
      table(cols, rows.slice(0, 400), { sort: S.sort, rerender }),
      rows.length > 400 ? h("p", { class: "muted small" }, `Showing 400 of ${rows.length}. Use search to find a team.`) : null);
  }
  draw();
}

const AGE_ORDER = ["1", "2", "3", "4", "5-7", "8-12", "13+", "?"];
const byAge = (o) => Object.entries(o).sort((x, y) => AGE_ORDER.indexOf(x[0]) - AGE_ORDER.indexOf(y[0]));
const ordinal = (n) => { n = Math.round(n); const s = ["th", "st", "nd", "rd"], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); };

function trajectoryChart(t) {
  const f = t.forecast, W = 560, H = 215, P = 30;
  // hist rows: [year, rating (sd above season average), percentile, matches, raw model rating | null]
  const hist = t.hist && t.hist.length ? t.hist : (f.history || []).map((x) => [x[0], x[1], null, null, null]);
  const yrs = hist.map((x) => x[0]).concat([S.meta.target_year]);
  const vals = hist.map((x) => x[1]).concat([f.q10 ?? f.mean - f.sd, f.q90 ?? f.mean + f.sd, f.mean]);
  const lo = Math.min(-2, ...vals) - 0.2, hi = Math.max(2, ...vals) + 0.2;
  const x = (i) => P + (i * (W - 2 * P)) / Math.max(1, yrs.length - 1), y = (v) => H - P - ((v - lo) / (hi - lo)) * (H - 2 * P);
  const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "Season rating history and forecast" });
  g.append(svg("line", { x1: P, x2: W - P, y1: y(0), y2: y(0), stroke: "var(--line)" }));
  g.append(svg("text", { x: 4, y: y(0) + 4 }, "avg"));
  const step = Math.ceil(yrs.length / 9);   // thin the year labels so long histories stay readable
  hist.forEach((p, i) => { if ((hist.length - i) % step === 0 && x(yrs.length - 1) - x(i) > 45) g.append(svg("text", { x: x(i), y: H - 8, "text-anchor": "middle" }, p[0])); });
  g.append(svg("text", { x: x(yrs.length - 1), y: H - 8, "text-anchor": "middle" }, S.meta.target_year + " (fc)"));
  if (hist.length) {
    g.append(svg("polyline", { points: hist.map((p, i) => `${x(i)},${y(p[1])}`).join(" "), fill: "none", stroke: "var(--accent)", "stroke-width": 2 }));
    hist.forEach((p, i) => g.append(svg("circle", { cx: x(i), cy: y(p[1]), r: 3.5, fill: "var(--accent)" })));
    g.append(svg("line", { x1: x(hist.length - 1), y1: y(hist[hist.length - 1][1]), x2: x(yrs.length - 1), y2: y(f.mean), stroke: "var(--accent)", "stroke-dasharray": "4 3" }));
  }
  const xf = x(yrs.length - 1);
  g.append(svg("line", { x1: xf, x2: xf, y1: y(f.q90 ?? f.mean + f.sd), y2: y(f.q10 ?? f.mean - f.sd), stroke: "var(--accent)", "stroke-width": 8, opacity: 0.2, "stroke-linecap": "round" }));
  g.append(svg("circle", { cx: xf, cy: y(f.mean), r: 5, fill: "var(--panel)", stroke: "var(--accent)", "stroke-width": 2 }));

  // hover: one invisible column per season; shows that season's rating on the model, percentile, matches
  const tip = h("div", { class: "tip", hidden: true });
  const wrap = h("div", { class: "chartwrap" }, g, tip);
  const guide = svg("line", { y1: P / 2, y2: H - P, stroke: "var(--muted)", "stroke-dasharray": "2 3", opacity: 0 });
  g.append(guide);
  const colW = (W - 2 * P) / Math.max(1, yrs.length - 1);
  const lines = (i) => {
    if (i === yrs.length - 1) {
      return [h("b", {}, `${S.meta.target_year} forecast`), h("div", {}, `Rating: ${fx(f.mean)} sd`),
        h("div", { class: "muted" }, f.q10 != null ? `80% range ${fx(f.q10)} to ${fx(f.q90)}` : `± ${f.sd.toFixed(2)}`)];
    }
    const p = hist[i];
    return [h("b", {}, String(p[0])), h("div", {}, `Rating: ${fx(p[1])} sd above the ${p[0]} average`),
      p[2] != null ? h("div", {}, `${ordinal(p[2])} percentile`) : null,
      p[3] != null ? h("div", { class: "muted" }, `${p[3]} matches${p[3] < 8 ? " (few: less reliable)" : ""}`) : null,
      p[4] != null ? h("div", { class: "muted" }, `${S.meta.best_rating_model} raw: ${p[4]}`) : null];
  };
  yrs.forEach((_, i) => {
    const r = svg("rect", { x: x(i) - colW / 2, y: 0, width: colW, height: H, fill: "transparent", style: "cursor:crosshair", tabindex: 0 });
    const show = (ev) => {
      tip.replaceChildren(...lines(i).filter(Boolean)); tip.hidden = false;
      guide.setAttribute("x1", x(i)); guide.setAttribute("x2", x(i)); guide.setAttribute("opacity", 0.6);
      const b = wrap.getBoundingClientRect(), cx = ev.clientX != null && ev.clientX ? ev.clientX - b.left : (x(i) / W) * b.width;
      tip.style.left = Math.min(Math.max(0, cx + 12), b.width - 190) + "px"; tip.style.top = "6px";
    };
    r.addEventListener("pointerenter", show); r.addEventListener("pointermove", show); r.addEventListener("focus", show);
    const hide = () => { tip.hidden = true; guide.setAttribute("opacity", 0); };
    r.addEventListener("pointerleave", hide); r.addEventListener("blur", hide);
    g.append(r);
  });
  return wrap;
}

function miniPath(path, next) {
  const all = path.concat([next]), W = 110, H = 28, lo = Math.min(...all, -1.5), hi = Math.max(...all, 1.5);
  const pts = all.map((v, i) => `${(i * (W - 8)) / (all.length - 1) + 4},${H - 3 - ((v - lo) / (hi - lo)) * (H - 6)}`);
  return svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H },
    svg("polyline", { points: pts.slice(0, -1).join(" "), fill: "none", stroke: "var(--muted)", "stroke-width": 1.5 }),
    svg("line", { x1: pts[pts.length - 2].split(",")[0], y1: pts[pts.length - 2].split(",")[1], x2: pts[pts.length - 1].split(",")[0], y2: pts[pts.length - 1].split(",")[1], stroke: next >= path[path.length - 1] ? "var(--up)" : "var(--down)", "stroke-width": 2 }));
}

function summary(t) {
  const better = Math.round((100 * (S.teams.length - t.rank)) / Math.max(1, S.teams.length - 1));
  const d = t.z_now == null ? null : t.forecast.mean - t.z_now;
  const move = d == null ? "" : d > 0.25 ? " We expect them to do better than last season." : d < -0.25 ? " We expect them to slip from last season." : " We expect a season similar to their last one.";
  const standing = t.rank === 1 ? "the strongest team in the field" : `stronger than about ${Math.min(99, better)}% of teams`;
  return `For ${S.meta.target_year}, team ${t.team} is forecast to be ${standing}.${move}`;
}

// a median team and a top-5% team, as yardsticks on the points chart
function benchmarks() {
  const at = (share, label) => { const t = S.teams[Math.floor(share * (S.teams.length - 1))]; return t && t.exp_event ? { label: h("span", { class: "muted" }, label), ...t.exp_event } : null; };
  return [at(0.5, "Middle team"), at(0.05, "Top-5% team")].filter(Boolean);
}

function viewTeam(n) {
  const t = S.byNum[n];
  if (!t) return app.replaceChildren(h("h1", {}, `Team ${n}`), h("p", { class: "muted" }, "Not in this model's data."));
  const f = t.forecast, a = t.adv || {};
  const evs = S.events.filter((e) => e.sim && e.sim.teams[n]);
  app.replaceChildren(
    h("h1", {}, `Team ${n} ${t.name ? "· " + t.name : ""}`),
    h("div", { class: "row" }, tierBadge(t.tier), flagGroups(f), h("span", { class: "muted small" }, `Rank #${t.rank} of ${S.teams.length} · rookie year ${t.rookie_year ?? "?"}`)),
    h("p", {}, summary(t)),
    h("div", { class: "grid" },
      t.exp_event ? stat("Expected points per event", t.exp_event.total.toFixed(1), "ranking points at a typical event (age bonus not included)") : null,
      t.exp_match_pts != null && S.meta.points_scale ? stat("Expected points per match", t.exp_match_pts.toFixed(1), `this team's share of the alliance score, in ${S.meta.points_scale.year} game points`) : null,
      h("div", { class: "card stat" }, "Forecast strength", h("b", {}, fx(f.mean)), h("span", { class: "muted small" }, f.q10 != null ? `80% range ${fx(f.q10)} to ${fx(f.q90)}` : `± ${f.sd.toFixed(2)}`)),
      a.p_dcmp != null ? h("div", { class: "card stat" }, "District championship", h("b", {}, pct(a.p_dcmp)), h("span", { class: "muted small" }, `Exp. district pts ${a.exp_district_pts}`)) : null,
      a.p_direct != null ? h("div", { class: "card stat" }, "Direct Worlds (event win-type)", h("b", {}, pct(a.p_direct)), h("span", { class: "muted small" }, `Exp. regional pts ${a.exp_regional_pts}`)) : null,
      a.p_cmp != null ? h("div", { class: "card stat" }, "FIRST Championship", h("b", {}, pct(a.p_cmp)), h("span", { class: "muted small" }, a.district ? `${S.meta.districts[a.district]?.name || a.district} model` : "Regional model")) : null),
    t.exp_event ? chartCard("Where the points come from", "Expected ranking points at a typical 40-team event, compared with a middle-of-the-pack team and a top-5% team.",
      pointsChart([{ label: h("b", {}, `Team ${n}`), ...t.exp_event }, ...benchmarks()])) : null,
    h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, "Trajectory"), trajectoryChart(t),
      h("p", { class: "muted small" }, "Rating = the model's strength for that season, standardised against every team that year (0 = season average). Hover a season for details. Dashed + band: forecast and 10–90% range.",
        f.analog_edge != null ? ` Analog teams pull the forecast ${fx(f.analog_edge)} vs. a plain trend model.` : "")),
    f.analogs && f.analogs.length ? h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, "Teams that looked like this before"),
      h("p", { class: "muted small" }, f.analog_pool ? `Compared only with past team-seasons at the same age (${f.analog_pool.age_band}) and the same amount of history (${f.analog_pool.history} season${f.analog_pool.history === "1" ? "" : "s"}): ${f.analog_pool.n} candidates${f.analog_pool.level > 0 ? ", pool too small so the match was widened" : ""}. ` : "", "Closest trajectories and what they did the next year (green = improved)."),
      table([{ label: "Team", left: true, render: (r) => teamLink(r.team) }, { label: "Season", render: (r) => r.year },
        { label: "Path", render: (r) => miniPath(r.path, r.next) }, { label: "Next season", render: (r) => fx(r.next) }], f.analogs)) : null,
    evs.length ? h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, `${S.meta.target_year} events`),
      table([{ label: "Event", left: true, render: (e) => link(`#/event/${e.key}`, e.name) }, { label: "Date", render: (e) => e.start },
        { label: "Exp. points", render: (e) => e.sim.teams[n].exp_pts },
        { label: "Win", render: (e) => bar(e.sim.teams[n].p_win) }, { label: "Finalist", render: (e) => pct(e.sim.teams[n].p_finalist) },
        { label: "Exp. rank", render: (e) => e.sim.teams[n].exp_rank }], evs)) : null);
}

function viewEvents() {
  const types = [...new Set(S.events.map((e) => e.type))];
  const state = { type: "", q: "", year: String(S.meta.target_year) };
  const years = [...new Set(S.events.map((e) => e.year))].sort().reverse();
  const out = h("div", {});
  function draw() {
    const rows = S.events.filter((e) => (!state.type || e.type === state.type) && (!state.year || String(e.year) === state.year) && (!state.q || e.name.toLowerCase().includes(state.q) || (e.district || "").includes(state.q))).sort((a, b) => a.start.localeCompare(b.start));
    out.replaceChildren(table([{ label: "Event", left: true, render: (e) => link(`#/event/${e.key}`, e.name) }, { label: "Type", left: true, render: (e) => e.type + (e.district ? " · " + e.district : "") },
      { label: "Start", render: (e) => e.start }, { label: "Teams", render: (e) => e.n_teams || "–" }, { label: "Schedule", render: (e) => (e.has_schedule ? "published" : "–") },
      { label: "Predicted", render: (e) => (e.sim ? "yes" : "–") }], rows));
  }
  app.replaceChildren(h("h1", {}, "Events"),
    h("div", { class: "row" },
      h("select", { onchange: (ev) => { state.year = ev.target.value; draw(); } }, years.map((y) => h("option", { value: y, selected: String(y) === state.year }, y))),
      h("select", { onchange: (ev) => { state.type = ev.target.value; draw(); } }, h("option", { value: "" }, "All types"), types.map((t) => h("option", { value: t }, t))),
      h("input", { type: "search", placeholder: "Filter events", oninput: (ev) => { state.q = ev.target.value.toLowerCase(); draw(); } })), out);
  draw();
}

function eventCharts(e) {
  const teams = Object.entries(e.sim.teams).map(([t, v]) => ({ team: +t, ...v }));
  if (!teams.length) return [];
  const byWin = [...teams].sort((a, b) => b.p_win - a.p_win), fav = byWin[0];
  const means = teams.map((r) => S.byNum[r.team]?.forecast.mean).filter((v) => v != null);
  const avg = means.reduce((a, b) => a + b, 0) / Math.max(1, means.length);
  const all = S.teams.map((t) => t.forecast.mean), overall = all.reduce((a, b) => a + b, 0) / Math.max(1, all.length);
  const strength = avg > overall + 0.2 ? "Stronger than usual" : avg < overall - 0.2 ? "Weaker than usual" : "About average";
  const counts = (S.meta.tiers || []).map((x) => ({ label: tierBadge(x.key), value: teams.filter((r) => S.byNum[r.team]?.tier === x.key).length }));
  const withParts = teams.filter((r) => r.pts_qual != null).map((r) => ({ label: teamLabel(r.team), qual: r.pts_qual, alliance: r.pts_alliance, playoff: r.pts_playoff, awards: r.pts_awards, total: r.pts_qual + r.pts_alliance + r.pts_playoff + r.pts_awards })).sort((a, b) => b.total - a.total);
  return [
    h("div", { class: "grid" },
      stat("Favourite", String(fav.team), `${tname(fav.team)} · ${pct(fav.p_win, 0)} chance to be on the winning alliance`),
      stat("Field strength", strength, `average team here ${fx(avg)}, all teams ${fx(overall)}`),
      stat("Elite teams attending", String(teams.filter((r) => S.byNum[r.team]?.tier === "elite").length), `of ${teams.length} teams`)),
    chartCard("Who is likely to win?", "Chance of being on the winning alliance, top 12. Three teams win each event.",
      barChart(byWin.slice(0, 12).map((r) => ({ label: teamLabel(r.team), value: r.p_win })), (v) => pct(v, 0))),
    withParts.length ? chartCard("Expected ranking points", "Top 12, split by where the points come from.", pointsChart(withParts.slice(0, 12))) : null,
    chartCard("How strong are the top teams?", "Dot: forecast strength (0 = average team, marked by the line). Bar: where it lands 8 times in 10. Overlapping bars mean the order could easily flip.",
      rangeChart([...teams].sort((a, b) => (S.byNum[b.team]?.forecast.mean ?? -9) - (S.byNum[a.team]?.forecast.mean ?? -9)).slice(0, 12).map((r) => teamRange(r.team)).filter(Boolean))),
    chartCard("Mix of teams", "How many teams of each level are attending.", barChart(counts, (v) => String(v))),
  ].filter(Boolean);
}

// for events with results: how often the favourite won, grouped by how confident the pick was
function playedSummary(ms) {
  const done = ms.filter((m) => m.rs != null && m.rs !== m.bs);
  if (done.length < 5) return [];
  const hit = (m) => (m.rs > m.bs) === (m.p_red >= 0.5);
  const groups = [["Toss-up (50–60%)", 0.5, 0.6], ["Leaning (60–75%)", 0.6, 0.75], ["Confident (75%+)", 0.75, 1.01]].map(([label, lo, hi]) => {
    const g = done.filter((m) => { const c = Math.max(m.p_red, 1 - m.p_red); return c >= lo && c < hi; });
    return g.length ? { label: `${label}: ${g.length} matches`, value: g.filter(hit).length / g.length } : null;
  }).filter(Boolean);
  return [chartCard("How did the predictions do?", `The favourite won ${done.filter(hit).length} of ${done.length} matches (${pct(done.filter(hit).length / done.length, 0)}). More confident picks should be right more often.`, barChart(groups, (v) => pct(v, 0), 1))];
}

function viewEvent(key) {
  const e = S.events.find((x) => x.key === key);
  if (!e) return app.replaceChildren(h("h1", {}, "Event not found"));
  const ms = S.matches[key] || [];
  const parts = [h("h1", {}, e.name), h("p", { class: "muted" }, `${e.type}${e.district ? " · " + e.district : ""} · ${e.start} to ${e.end} · ${e.n_teams} teams`)];
  if (eventRoster(e).length >= Sim.MIN_TEAMS) parts.push(h("p", {}, link(`#/simulate/${e.key}`, "Simulate this event yourself →")));
  if (e.sim) parts.push(...eventCharts(e));
  if (ms.length) parts.push(...playedSummary(ms));
  if (e.sim) {
    const rows = Object.entries(e.sim.teams).map(([t, v]) => ({ team: +t, ...v })).sort((a, b) => b.p_win - a.p_win);
    parts.push(h("h2", {}, "Event prediction"), h("p", { class: "muted small" }, e.sim.scheduled ? "Uses the published qualification schedule." : "Qualification schedule not published yet: uses random balanced schedules.",
      ` Assumes the standard 8-alliance bracket (${e.year >= (S.meta.double_elim_from || 2023) ? "double elimination" : "best-of-3 single elimination, the format before 2023"}).`),
      table([{ label: "Team", left: true, render: (r) => h("span", {}, teamLink(r.team), " ", h("span", { class: "muted small" }, tname(r.team))) },
        { label: "Win event", render: (r) => bar(r.p_win) }, { label: "Finalist", render: (r) => pct(r.p_finalist) }, { label: "Top 8 seed", render: (r) => pct(r.p_top8) },
        { label: "Exp. rank", render: (r) => r.exp_rank }, { label: "Exp. points", render: (r) => r.exp_pts }, { label: "Level", render: (r) => tierBadge(S.byNum[r.team]?.tier) }], rows));
  }
  if (ms.length) {
    parts.push(h("h2", {}, "Matches"), table([{ label: "Match", left: true, render: (m) => `${m.lvl.toUpperCase()}${m.lvl === "qm" ? "" : " " + m.set + "-"}${m.num}` },
      { label: "Red", left: true, render: (m) => h("span", { class: "match-red" }, m.red.map((t, i) => [i ? ", " : "", teamLink(t)])) },
      { label: "Blue", left: true, render: (m) => h("span", { class: "match-blue" }, m.blue.map((t, i) => [i ? ", " : "", teamLink(t)])) },
      { label: "Win chance", render: (m) => h("span", { class: "split", title: `Red ${pct(m.p_red, 0)} · Blue ${pct(1 - m.p_red, 0)}` },
        h("span", { class: "match-red" }, pct(m.p_red, 0)), h("span", { class: "splitbar" }, h("span", { class: "r", style: `flex:${m.p_red} 1 0` }), h("span", { class: "b", style: `flex:${1 - m.p_red} 1 0` })), h("span", { class: "match-blue" }, pct(1 - m.p_red, 0))) },
      { label: "Result", render: (m) => (m.rs == null ? "–" : `${m.rs}–${m.bs} ${m.rs === m.bs ? "tie" : (m.rs > m.bs) === (m.p_red >= 0.5) ? "✓" : "✗"}`) }], ms.slice(0, 300)));
  }
  app.replaceChildren(...parts);
}

function viewAdvancement() {
  const dists = Object.entries(S.meta.districts || {});
  const state = { d: dists.length ? dists[0][0] : "" };
  const out = h("div", {});
  function draw() {
    const d = S.meta.districts[state.d];
    if (!d) { out.replaceChildren(h("p", { class: "muted" }, "No district/regional events with rosters yet for this year.")); return; }
    const isReg = state.d === "_regional";
    const rows = S.teams.filter((t) => t.adv && (isReg ? t.adv.model === "regional" : t.adv.district === state.d)).sort((a, b) => b.adv.p_cmp - a.adv.p_cmp);
    const summary = isReg ? `${d.teams} teams · ${d.direct_slots} direct slots at events · ${d.pool_slots} Regional Pool slots`
      : `${d.teams} teams · District Championship capacity ${d.dcmp_capacity} · ${d.cmp_slots} Worlds slots`;
    out.replaceChildren(h("p", { class: "muted" }, summary),
      table(isReg ? [{ label: "Team", left: true, render: (t) => h("span", {}, teamLink(t.team), " ", h("span", { class: "muted small" }, t.name || "")) },
        { label: "Direct (event)", render: (t) => pct(t.adv.p_direct) }, { label: "Worlds (any route)", render: (t) => bar(t.adv.p_cmp) }, { label: "Exp. pts", render: (t) => t.adv.exp_regional_pts }]
        : [{ label: "Team", left: true, render: (t) => h("span", {}, teamLink(t.team), " ", h("span", { class: "muted small" }, t.name || "")) },
          { label: "→ District Champ", render: (t) => bar(t.adv.p_dcmp) }, { label: "→ Worlds", render: (t) => bar(t.adv.p_cmp) },
          { label: "Exp. district pts", render: (t) => t.adv.exp_district_pts }], rows.slice(0, 300)));
  }
  app.replaceChildren(h("h1", {}, `Advancement odds — ${S.meta.target_year}`),
    h("p", { class: "muted" }, "District teams: first two district events → district championship (points ×3 there) → Worlds. Regional teams: top finishers at each event, then the Regional Pool. Rules come from the 2026 manual; the 2027 manual publishes January 9, 2027."),
    h("div", { class: "row" }, h("select", { onchange: (ev) => { state.d = ev.target.value; draw(); } },
      dists.map(([k, v]) => h("option", { value: k }, k === "_regional" ? "Regionals" : v.name)))), out);
  draw();
}

function viewPredict() {
  const mk = (cls, id) => h("div", { class: cls }, h("b", {}, id === "r" ? "Red alliance" : "Blue alliance"), h("div", { class: "alliance" }, [0, 1, 2].map((i) => h("input", { type: "number", id: `${id}${i}`, placeholder: "team #" }))));
  const out = h("div", { class: "card" }, h("span", { class: "muted" }, "Enter six teams."));
  function go() {
    const get = (id) => [0, 1, 2].map((i) => +document.getElementById(id + i).value).filter(Boolean);
    const R = get("r"), B = get("b");
    if (R.length + B.length < 2 || !R.length || !B.length) return;
    const st = (t) => (S.byNum[t] ? [S.byNum[t].forecast.mean, S.byNum[t].forecast.sd] : [-0.3, 0.9]);
    const agg = (ts) => ts.reduce((a, t) => { const [m, s] = st(t); return [a[0] + m, a[1] + s * s]; }, [0, 0]);
    const [mr, vr] = agg(R), [mb, vb] = agg(B), beta = S.meta.beta, be = beta / Math.sqrt(1 + (Math.PI / 8) * beta * beta * (vr + vb));
    const p = 1 / (1 + Math.exp(-be * (mr - mb)));
    const sc = S.meta.points_scale, score = (ts) => Math.round(ts.reduce((a, t) => a + Math.max(0, sc.base + sc.per_z * st(t)[0]), 0));
    out.replaceChildren(h("div", { class: "prob" }, `Red ${pct(p, 0)} · Blue ${pct(1 - p, 0)}`),
      sc && R.length === 3 && B.length === 3 ? h("p", {}, `Expected score (${sc.year} game points): red ${score(R)}, blue ${score(B)}.`) : null,
      h("p", { class: "muted small" }, `Alliance strength: red ${fx(mr)}, blue ${fx(mb)}. Uses the ${S.meta.target_year} forecast for each team, including its uncertainty.`));
  }
  app.replaceChildren(h("h1", {}, "Match predictor"), h("div", { class: "grid" }, mk("red card", "r"), mk("blue card", "b")), h("div", { class: "row" }, h("button", { onclick: go }, "Predict")), out);
}

function viewModel() {
  const m = S.meta, fb = m.forecast_backtest;
  const trendUsed = m.trend_model_used || "trend", sdUsed = m.sd_model_used || "analog";
  const label = (name, isNew, used) => h("span", {}, isNew ? h("span", { class: "badge" }, "NEW") : null, used ? h("span", { class: "badge used" }, "IN USE") : null, name);
  const T2 = fb && fb.trend2, T3 = fb && fb.trend3;
  const NEWER = [["trend4", "Trend v4: v3 averaged with a neural network"], ["trend4k", "Trend v4 + Kalman: also sees what the Kalman filter knew at season's end"],
    ["net", "Neural network alone"], ["boost", "Boosted trees alone"]].filter(([k]) => fb && fb[k]);
  app.replaceChildren(h("h1", {}, "Model & validation"),
    h("p", { class: "muted small" }, h("span", { class: "badge" }, "NEW"), "marks an experimental model added alongside the original, which stays in every table so you can compare them. A NEW model only drives the forecasts when it beats the original in the backtest (", h("span", { class: "badge used" }, "IN USE"), " shows which one does)."),
    h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, "1. Which rating model ranks teams best?"),
      h("p", { class: "muted small" }, `Walk-forward backtest (every match predicted before the model sees its result), tuned on seasons before ${m.test_years[0]}, scored on ${m.test_years.join(", ")}. Lower log loss is better. A stacked ensemble of the best few is used only if it beats every single model. In use: `, h("b", {}, m.best_rating_model), "."),
      m.seeded_rating_models && m.seeded_rating_models.test_logloss_seeded != null ? h("p", { class: "muted small" }, h("span", { class: "badge" }, "NEW"), `*_seeded models start every season from a preseason forecast (made only from earlier seasons) instead of just shrinking last season's rating. They are separate models listed next to the originals, and they drive the forecasts only if the best selection with them beats the best without them (${m.seeded_rating_models.test_logloss_unseeded.toFixed(4)} without → ${m.seeded_rating_models.test_logloss_seeded.toFixed(4)} with: `, h("b", {}, m.seeded_rating_models.used ? "in use" : "not in use"), ").") : null,
      table([{ label: "Model", left: true, render: (r) => h("span", {}, r.new ? h("span", { class: "badge" }, "NEW") : null, r.model) }, { label: "Log loss", render: (r) => r.test_logloss.toFixed(4) }, { label: "Brier", render: (r) => r.test_brier.toFixed(4) },
        { label: "Accuracy", render: (r) => pct(r.test_acc) }, { label: "Matches", render: (r) => r.test_matches }, { label: "Used", render: (r) => (r.selected ? "✓" : "") }], m.rating_leaderboard)),
    m.stage_blend ? h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, "1b. Match odds during the season"),
      h("p", { class: "muted small" }, "The season-stage blend (NEW) combines every rating model and changes how much it trusts each one as teams play more matches. It only affects match odds during a season, not team strengths or preseason forecasts, and is used only if it beats the model above."),
      table([{ label: "Method", left: true, render: (r) => label(r[0], r[1], r[2]) }, { label: "Log loss", render: (r) => r[3].toFixed(4) }],
        [["Selected rating model", false, !m.stage_blend.used, m.stage_blend.baseline_logloss], ["Season-stage blend", true, m.stage_blend.used, m.stage_blend.logloss]])) : null,
    m.inseason_walk ? inseasonWalkCard(m.inseason_walk, "1c. Newer in-season models") : null,
    fb ? h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, "2. Trajectory forecaster vs. baselines"),
      h("p", { class: "muted small" }, `Predicting each team's next-season strength, tested on ${fb.years.join(", ")} using only earlier seasons. RMSE in standard deviations; lower is better.`),
      table([{ label: "Method", left: true, render: (r) => label(r[0], r[1], r[2]) }, { label: "RMSE", render: (r) => r[3].toFixed(3) }, { label: "MAE", render: (r) => (r[4] == null ? "–" : r[4].toFixed(3)) }],
        [["Persistence (same as last year)", false, false, fb.persist.rmse, fb.persist.mae],
         ["Trend model (ridge + boosted trees)", false, trendUsed === "trend", fb.ridge.rmse, fb.ridge.mae],
         ...(T2 ? [["Trend v2: also sees how many matches last season's rating rests on, and the team's long-run level", true, trendUsed === "trend2", T2.rmse, T2.mae]] : []),
         ...(T3 ? [["Trend v3: also sees in-season form, playoff runs and awards", true, trendUsed === "trend3", T3.rmse, T3.mae]] : []),
         ...NEWER.map(([k, l]) => [l, true, trendUsed === k, fb[k].rmse, fb[k].mae]),
         ["Analog teams (same age band + history length)", false, false, fb.analog.rmse, fb.analog.mae],
         ...(fb.analog_nomatch ? [["Analog teams, no age matching", false, false, fb.analog_nomatch.rmse, fb.analog_nomatch.mae]] : []),
         [`Blend: Trend + analogs (analog weight ${fb.blend.analog_weight})`, false, trendUsed === "trend", fb.blend.rmse, null],
         ...(T2 && fb.blend2 ? [[`Blend: Trend v2 + analogs (analog weight ${fb.blend2.analog_weight})`, true, trendUsed === "trend2", fb.blend2.rmse, null]] : []),
         ...(T3 && fb.blend3 ? [[`Blend: Trend v3 + analogs (analog weight ${fb.blend3.analog_weight})`, true, trendUsed === "trend3", fb.blend3.rmse, null]] : []),
         ...NEWER.filter(([k]) => fb["blend_" + k]).map(([k, l]) => [`Blend: ${l.split(":")[0]} + analogs (analog weight ${fb["blend_" + k].analog_weight})`, true, trendUsed === k, fb["blend_" + k].rmse, null])]),
      h("p", { class: "muted small" }, `10–90% analog interval coverage: ${pct(fb.analog_interval_coverage_10_90, 0)} (ideal 80%). The forecaster only leans on analogs as much as the backtest justifies.`),
      fb.by_age ? h("div", {}, h("p", { class: "muted small" }, "Error by team age (RMSE, lower is better):"),
        table([{ label: "Age", left: true, render: (r) => r[0] }, { label: "Team-seasons", render: (r) => r[1].n }, { label: "Persistence", render: (r) => r[1].persist.toFixed(3) },
          { label: "Trend model (ridge + boosted trees)", render: (r) => r[1].ridge.toFixed(3) },
          ...(T2 ? [{ label: "Trend v2 (NEW)", render: (r) => (r[1].trend2 == null ? "–" : r[1].trend2.toFixed(3)) }] : []),
          ...(T3 ? [{ label: "Trend v3 (NEW)", render: (r) => (r[1].trend3 == null ? "–" : r[1].trend3.toFixed(3)) }] : []),
          { label: "Analog", render: (r) => r[1].analog.toFixed(3) }, { label: "Blend", render: (r) => r[1].blend.toFixed(3) }], byAge(fb.by_age))) : null) : null,
    fb && fb.sd ? h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, "2b. How wide is each team's forecast range?"),
      h("p", { class: "muted small" }, "The simulator draws every team's strength from its forecast and this spread, so a spread that is too wide flattens the odds (favourites look less likely to win than they are). A well-calibrated 80% range contains the real outcome 80% of the time. Same test seasons and same forecast mean for both rows, so only the spread differs."),
      table([{ label: "Method", left: true, render: (r) => label(r[0], r[1], r[2]) }, { label: "Log score", tip: "negative log likelihood per team-season; lower is better", render: (r) => r[3].nll.toFixed(3) },
        { label: "80% range hit rate", tip: "ideal 80%", render: (r) => pct(r[3].cov80, 0) }, { label: "50% range hit rate", tip: "ideal 50%", render: (r) => pct(r[3].cov50, 0) }, { label: "Average spread", render: (r) => r[3].mean_sd.toFixed(2) }],
        [["Spread of similar teams' outcomes (original)", false, sdUsed === "analog", fb.sd.analog], ["Variance model v2: predicts the error size from the team's features and the season", true, sdUsed === "sd2", fb.sd.sd2]])) : null,
    h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, "3. Candidate models not included"),
      h("ul", {}, (m.not_included || []).map((x) => h("li", {}, h("b", {}, x.model + ": "), x.why)))),
    h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, "4. Assumptions"),
      h("ul", {}, h("li", {}, m.normalization), h("li", {}, m.rules_note), h("li", {}, m.game_note), h("li", {}, `${m.nsims} Monte Carlo simulations per run; each draws one strength per team and reuses it across all that team's events.`),
        h("li", {}, "Playoffs assume 8 alliances: best-of-3 single elimination through 2022, double elimination (matches 1–13) then best-of-3 finals from 2023. Offseason events vary and are shown for strength only."))));
}


const stat = (label, val, sub) => h("div", { class: "card stat" }, label, h("b", {}, val), sub ? h("span", { class: "muted small" }, sub) : null);
const h2 = (t) => h("h2", { style: "margin-top:0" }, t);

function probCard(title, pm, blurb, why) {
  const head = h2(title);
  if (!pm) return h("div", { class: "card" }, head, blurb ? h("p", { class: "muted small" }, blurb) : null, h("p", { class: "muted" }, why || "Not enough data to score this."));
  return h("div", { class: "card" }, head, blurb ? h("p", { class: "muted small" }, blurb) : null,
    h("div", { class: "grid" }, stat("Cases scored", pm.n.toLocaleString()), stat("Brier score", pm.brier.toFixed(4), `guess-the-base-rate: ${pm.brier_base.toFixed(4)}`),
      stat("Skill vs. base rate", pm.skill == null ? "–" : (pm.skill * 100).toFixed(1) + "%", "above 0% = better than the baseline")),
    h("p", { class: "muted small" }, "Calibration: of the teams given a probability in each range, how many actually did it. Bars that match the average prediction mean the odds are honest."),
    table([{ label: "Predicted range", left: true, render: (r) => r.range }, { label: "Cases", render: (r) => r.n }, { label: "Avg predicted", render: (r) => pct(r.pred) },
      { label: "Actually happened", render: (r) => bar(r.actual) }], pm.bins));
}

function strengthCard(s, blurb) {
  return h("div", { class: "card" }, h2("Team strength forecasts"), h("p", { class: "muted small" }, blurb),
    h("div", { class: "grid" }, stat("Our forecast", s.rmse_forecast.toFixed(3), "RMSE"), stat("Same as last year", s.rmse_persistence.toFixed(3), "RMSE"), stat("Always average", s.rmse_always_average.toFixed(3), "RMSE"),
      stat("80% range hit rate", pct(s.coverage_10_90, 0), "similar-teams range; ideal: 80%"),
      s.coverage_sd_80 != null ? stat("80% range hit rate (simulator's spread)", pct(s.coverage_sd_80, 0), "forecast ± 1.28 × spread; ideal: 80%") : null,
      stat("Rank correlation", s.spearman.toFixed(2), `${s.n.toLocaleString()} team-seasons`)),
    Object.keys(s.by_age).length ? table([{ label: "Team age", left: true, render: (x) => x[0] }, { label: "Teams", render: (x) => x[1].n }, { label: "Our forecast", render: (x) => x[1].forecast.toFixed(3) },
      { label: "Same as last year", render: (x) => x[1].persistence.toFixed(3) }], byAge(s.by_age)) : null);
}

function matchCard(m, blurb) {
  return h("div", { class: "card" }, h2("Match predictions from preseason strengths only"), blurb ? h("p", { class: "muted small" }, blurb) : null,
    h("div", { class: "grid" }, stat("Accuracy", pct(m.accuracy), `${m.n.toLocaleString()} qualification matches`), stat("Log loss", m.logloss.toFixed(4), `coin flip: ${m.logloss_coinflip.toFixed(4)}`),
      m.inseason_logloss != null ? stat("With in-season ratings", m.inseason_logloss.toFixed(4), `accuracy ${pct(m.inseason_accuracy)}`) : null));
}

const yrs = (a) => (!a || !a.length ? "none" : a.length === 1 ? String(a[0]) : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]);
const whyGroups = (sk) => { const g = {}; sk.forEach((s) => (g[/^only/.test(s.reason) ? "too little earlier history" : s.reason] ||= []).push(s.year)); return Object.entries(g).map(([r, y]) => `${yrs(y)} (${r})`).join("; "); };
const TUNING = { in_sample: ["in-sample", "Settings were tuned using this season, so its score is flattering."], partly_held_out: ["partial", "Rating settings never saw this season, but the match-sharpness and playoff factors were chosen by looking at it."], held_out: ["held out", "No settings were tuned using this season."] };

function replayView(r) {
  const ns = r.not_scored || {};
  const parts = [h("p", { class: "muted" }, `Run as if it were the ${r.year} preseason: trained only on seasons through ${r.trained_through} (${r.history_seasons ?? "?"} seasons; model: ${r.rating_model}; analog weight ${r.analog_weight}), no ${r.year} match results, random qualification schedules.`)];
  const one = { forecasters: r.forecasters && r.forecasters.map((x) => ({ ...x, seasons: 1, used_seasons: x.used ? 1 : 0 })), tiers: r.tiers, points: r.points, inseason_models: r.inseason_models && { ...r.inseason_models, seasons: 1, used_seasons: r.inseason_models.used ? 1 : 0 } };
  parts.push(...insightCards(one));
  if (r.strength) parts.push(strengthCard(r.strength, `Forecast ${r.year} rating vs. the rating each team actually earned (teams with 8+ matches; rating = sd above the season average). Lower error is better.`));
  if (r.matches) parts.push(matchCard(r.matches));
  const adv = r.advancement || {};
  if (r.events) parts.push(probCard("Event winners", r.events.win, `${r.events.events} events with a decided final${r.events.skipped_format ? ` (${r.events.skipped_format} more left out: a different bracket shape)` : ""}. Each team's chance of being on the winning alliance.`), probCard("Event finalists", r.events.finalist, "Each team's chance of reaching the finals."));
  else parts.push(h("div", { class: "card" }, h2("Event winners and finalists"), h("p", { class: "muted" }, `Not scored: ${ns.events || "no data"}.`)));
  if (r.advancement) {
    const note = "No Championship / district championship rosters were found for this season, so this can't be scored.";
    parts.push(probCard("Making the District Championship", adv.dcmp, null, note), probCard("Making Worlds (district teams)", adv.cmp_district, null, note), probCard("Making Worlds (regional teams)", adv.cmp_regional, null, note));
  } else parts.push(h("div", { class: "card" }, h2("District Championship and Worlds odds"), h("p", { class: "muted" }, `Not scored: ${ns.advancement || "no data"}.`)));
  return parts;
}

const skill = (pm) => (pm && pm.skill != null ? (pm.skill * 100).toFixed(1) + "%" : "–");

function yearTable(replays) {
  const rows = [...replays].sort((a, b) => b.year - a.year);
  return table([
    { label: "Season", left: true, render: (r) => r.year },
    { label: "History", tip: "Earlier played seasons the model learned from", render: (r) => r.history_seasons ?? "–" },
    { label: "Strength error", tip: "Forecast RMSE vs. 'same as last year' RMSE (lower is better)", render: (r) => (r.strength ? `${r.strength.rmse_forecast.toFixed(3)} vs ${r.strength.rmse_persistence.toFixed(3)}` : "–") },
    ...["trend", "trend2", "trend3", "trend4", "trend4k"].map((key) => ({ label: { trend: "Trend err.", trend2: "v2 err. (NEW)", trend3: "v3 err. (NEW)", trend4: "v4 err. (NEW)", trend4k: "v4+K err. (NEW)" }[key], tip: "Strength forecast RMSE for this model (lower is better)",
      render: (r) => { const x = (r.forecasters || []).find((f) => f.key === key); return x ? x.rmse.toFixed(3) : "–"; } })),
    { label: "Match acc.", tip: "Qualification matches called correctly from preseason strengths", render: (r) => (r.matches ? pct(r.matches.accuracy) : "–") },
    { label: "Log loss", tip: "Match log loss: lower is better; a coin flip scores 0.693", render: (r) => (r.matches ? r.matches.logloss.toFixed(4) : "–") },
    { label: "Event win", tip: "Brier skill vs. guessing the base rate", render: (r) => skill(r.events && r.events.win) },
    { label: "Finalist", tip: "Brier skill vs. guessing the base rate", render: (r) => skill(r.events && r.events.finalist) },
    { label: "DCMP", tip: "Brier skill: making the District Championship", render: (r) => skill(r.advancement && r.advancement.dcmp) },
    { label: "Worlds", tip: "Brier skill: district teams making Worlds", render: (r) => skill(r.advancement && r.advancement.cmp_district) },
    { label: "Tuning", tip: "Whether this season influenced any tuned setting", render: (r) => h("span", { title: (TUNING[r.tuning] || [])[1] || "" }, (TUNING[r.tuning] || ["–"])[0]) },
  ], rows);
}

function forecasterCard(rows) {
  return chartCard("Forecast models compared", "Error in predicting each team's strength for the season, pooled over replayed seasons. Shorter bar = more accurate. NEW marks added models.",
    barChart(rows.map((r) => ({ label: h("span", {}, r.new ? h("span", { class: "badge" }, "NEW") : null, r.label), value: r.rmse })), (v) => v.toFixed(3)),
    table([{ label: "Model", left: true, render: (r) => h("span", {}, r.new ? h("span", { class: "badge" }, "NEW") : null, r.label) }, { label: "RMSE", render: (r) => r.rmse.toFixed(4) },
      { label: "Seasons scored", render: (r) => r.seasons }, { label: "Seasons it drove the forecast", render: (r) => (r.key === "persist" ? "–" : r.used_seasons) }], rows));
}

function tierCard(rows) {
  return chartCard("Team levels: what happened next", "Levels (NEW) are set from the preseason forecast. Each row shows what teams given that level went on to do.",
    table([{ label: "Level", left: true, render: (r) => tierBadge(r.key) }, { label: "Team-seasons", render: (r) => r.n.toLocaleString() },
      { label: "Finished in top 20%", render: (r) => bar(r.top20) }, { label: "Finished above average", render: (r) => pct(r.above_avg, 0) }, { label: "Won an event", render: (r) => pct(r.won_event, 0) }], rows));
}

function pointsCard(p) {
  return chartCard("Expected points per match (NEW)", "Typical miss when predicting an alliance's score before the season, as a share of the season's average score (because every game scores differently).",
    h("div", { class: "grid" }, stat("Using expected points", pct(p.mae, 1), `${p.n.toLocaleString()} alliance scores`), stat("Guessing the average every time", pct(p.mae_average, 1), "baseline; lower is better")));
}

function inseasonCard(x) {
  const rows = [["Current rating blend", false, x.current], ["Season-stage blend", true, x.stage]];
  if (x.as_used) rows.push(["What the site would have used (new blend only when it passed its test)", false, x.as_used]);
  return chartCard("Match predictions during the season", `How the two ways of setting in-season match odds compare on ${x.n.toLocaleString()} matches. Log loss measures how good the percentages are (lower is better); accuracy is how often the favourite won.`,
    table([{ label: "Method", left: true, render: (r) => h("span", {}, r[1] ? h("span", { class: "badge" }, "NEW") : null, r[0]) }, { label: "Log loss", render: (r) => r[2].logloss.toFixed(4) },
      { label: "Brier", render: (r) => r[2].brier.toFixed(4) }, { label: "Accuracy", render: (r) => pct(r[2].acc) }], rows),
    h("p", { class: "muted small" }, x.seasons > 1 ? `The new blend passed the test to be used in ${x.used_seasons} of ${x.seasons} replayed seasons.` : x.used_seasons ? "The new blend was in use for this season." : "The new blend was not in use for this season."));
}

const insightCards = (x) => [x.inseason_models ? inseasonCard(x.inseason_models) : null, x.forecasters ? forecasterCard(x.forecasters) : null, x.tiers ? tierCard(x.tiers) : null, x.points ? pointsCard(x.points) : null].filter(Boolean);

function inseasonWalkCard(x, title) {
  const rows = x.models.slice().sort((a, b) => x.pooled[a.key].logloss - x.pooled[b.key].logloss);
  const name = (m) => h("span", {}, m.new ? h("span", { class: "badge" }, "NEW") : null, m.label);
  const years = x.seasons.map((s) => s.year);
  return chartCard(title, `Ways of setting match odds during a season, each trained only on the ${x.train_seasons} seasons before the one it predicts. ${x.n.toLocaleString()} matches in ${yrs(years)}. Shorter bar = better percentages (log loss).`,
    barChart(rows.map((m) => ({ label: name(m), value: x.pooled[m.key].logloss })), (v) => v.toFixed(4)),
    table([{ label: "Model", left: true, render: name }, { label: "Log loss", render: (m) => x.pooled[m.key].logloss.toFixed(4) },
      { label: "Brier", render: (m) => x.pooled[m.key].brier.toFixed(4) }, { label: "Accuracy", render: (m) => pct(x.pooled[m.key].acc, 2) },
      { label: "Seasons it was best", render: (m) => x.seasons.filter((s) => x.models.every((o) => s.models[m.key].logloss <= s.models[o.key].logloss)).length }], rows),
    h("p", { class: "muted small" }, "Going into next season, the backtest would trust: ", h("b", {}, (x.models.find((m) => m.key === x.chosen_next) || {}).label || x.chosen_next), ". These only set match odds; team strengths and preseason forecasts do not use them."));
}

function pooledView(p) {
  const out = [h("h2", {}, `All replayed seasons combined (${yrs(p.seasons)})`),
    h("p", { class: "muted" }, "Every season below, pooled into one score. Seasons are weighted by how many matches / teams / events they contain.")];
  out.push(...insightCards(p));
  if (p.strength) out.push(strengthCard(p.strength, "Each season's forecast rating vs. the rating each team actually earned that season (teams with 8+ matches). Lower error is better."));
  if (p.matches) out.push(matchCard(p.matches, "Preseason strengths only; no results from the season being predicted."));
  if (p.events) out.push(probCard("Event winners", p.events.win, `${p.events.events} events across ${yrs(p.events.seasons)}. Each team's chance of being on the winning alliance.`),
    probCard("Event finalists", p.events.finalist, "Each team's chance of reaching the finals."));
  if (p.advancement) {
    const b = `Seasons scored: ${yrs(p.advancement.seasons)}.`;
    out.push(probCard("Making the District Championship", p.advancement.dcmp, b), probCard("Making Worlds (district teams)", p.advancement.cmp_district, b), probCard("Making Worlds (regional teams)", p.advancement.cmp_regional, b));
  }
  return out;
}

async function viewScorecard() {
  app.replaceChildren(h("h1", {}, "Scorecard"), h("p", { class: "muted" }, "Loading…"));
  let sc;
  try { sc = await fetch("data/scorecard.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }); } catch (e) { return app.replaceChildren(h("h1", {}, "Scorecard"), h("p", { class: "muted" }, "No scorecard data yet.")); }
  const n = sc.notes || {}, replays = sc.replays || [];
  const parts = [h("h1", {}, "Scorecard: how accurate are the predictions?"),
    h("p", { class: "muted" }, "Predictions are only useful if they hold up. This page replays every past season that has enough history as if it were still to come, trains only on the seasons before it, and scores the forecasts against what really happened. Once the new season starts, it also scores the live forecast as events finish.")];
  if (sc.live) {
    const l = sc.live;
    parts.push(h("h2", {}, `Live: ${l.year} season so far`), l.matches ? h("div", { class: "card" }, h("div", { class: "grid" }, stat("Match accuracy", pct(l.matches.accuracy), `${l.matches.n.toLocaleString()} matches`), stat("Log loss", l.matches.logloss.toFixed(4), `coin flip: ${l.matches.logloss_coinflip.toFixed(4)}`))) : null,
      l.events && l.events.events ? probCard("Event winners so far", l.events.win, `${l.events.events} completed events.`) : null);
  }
  if (!replays.length) parts.push(h("p", { class: "muted" }, `No replay available (a season needs at least ${n.min_seasons ?? 4} earlier seasons of data to be replayed).`));
  else {
    if (sc.inseason_walk) parts.push(inseasonWalkCard(sc.inseason_walk, "In-season models, newest comparison"));
    if (sc.pooled) parts.push(...pooledView(sc.pooled));
    parts.push(h("h2", {}, "Year by year"), h("p", { class: "muted small" }, "Strength error is forecast vs. 'same as last year' (lower is better). Event win, Finalist, DCMP and Worlds are skill vs. guessing the base rate (higher is better; '–' means not scored, see the notes below). Hover a heading for details."), h("div", { class: "card" }, yearTable(replays)));
    [...replays].sort((a, b) => b.year - a.year).forEach((r) => parts.push(h("details", { class: "card" }, h("summary", {}, `${r.year}: full detail`), ...replayView(r))));
    const notes = [
      h("li", {}, `A season is replayed only if at least ${n.min_seasons ?? 4} earlier seasons exist to learn from.` + ((sc.skipped || []).length ? " Not replayed: " + whyGroups(sc.skipped) + "." : "")),
      n.tuned_through != null ? h("li", {}, `Rating settings were tuned using seasons through ${n.tuned_through}, so earlier rows are partly in-sample and flatter the model. The match-sharpness and playoff factors were chosen by looking at ${yrs(n.scale_factors_chosen_with)}. The "Tuning" column marks which rows are clean.`) : null,
      n.double_elim_from != null ? h("li", {}, `Event winners / finalists are scored for every season, using the playoff format that season really used (best-of-3 single elimination before ${n.double_elim_from}, double elimination from then on). An event is scored only if its recorded bracket has that shape; events with a different bracket are left out, and each season's detail says how many.`) : null,
      n.advancement_years ? h("li", {}, `District Championship / Worlds odds are scored only for seasons whose advancement rules are in config/rules.json (${yrs(n.advancement_years)}); replaying a season under another year's rules would measure the rules mismatch, not the model. Attendance stands in for qualification, so declines and waitlist moves are ignored.`) : null,
      h("li", {}, "Seasons with six or fewer earlier seasons can't backtest how much weight the analog-team model deserves, so they use a default blend weight of 0.4 (shown in each season's detail)."),
      h("li", {}, "Replays use each season's real event rosters, which are only approximately known in a real preseason.")];
    parts.push(h("div", { class: "card" }, h2("Read this before quoting the numbers"), h("ul", {}, notes)));
  }
  app.replaceChildren(...parts.filter(Boolean));
}


async function viewComparison() {
  app.replaceChildren(h("h1", {}, "Model comparison"), h("p", { class: "muted" }, "Loading the paired match-by-match benchmark…"));
  let data;
  try {
    const response = await fetch("data/comparison.json");
    if (!response.ok) throw new Error("comparison.json " + response.status);
    data = await response.json();
  } catch (err) {
    app.replaceChildren(h("h1", {}, "Model comparison"),
      h("div", { class: "card" }, h("p", { class: "muted" }, "The comparison has not been generated yet. It is built by the GitHub Actions refresh workflow.")));
    return;
  }

  const models = data.models || {};
  const names = {
    frc_current: "Rating blend", frc_stage: "Season-stage blend", frc_kalman: "Kalman filter (NEW)",
    frc_state: "Blend + Kalman state (NEW)", frc_gbm: "Boosted-tree stacker (NEW)", frc_mlp: "Plain neural stacker (NEW)",
    frc_deep: "Six-robot neural net (NEW)", frc_phase: "Neural net + match phases (NEW)", statbotics_epa: "Statbotics · EPA",
  };
  const keys = Object.keys(models);
  const ours = keys.filter((k) => k !== "statbotics_epa");
  // headline model: our lowest log loss on the shared matches (stated as such on the page)
  const best = ours.slice().sort((a, b) => models[a].logloss - models[b].logloss)[0] || "frc_stage";
  const fmt = (m, key, digits = 4) => m && m[key] != null ? (key === "accuracy" || key === "ece" ? pct(m[key], 2) : m[key].toFixed(digits)) : "–";
  const overallTable = table([
    { label: "Model", left: true, render: (k) => h("span", {}, (k === "statbotics_epa" ? "" : "FRC Forecast · ") + (names[k] || k), k === best ? h("span", { class: "pill up" }, "lowest log loss here") : null) },
    { label: "Accuracy", render: (k) => fmt(models[k], "accuracy") },
    { label: "Brier", render: (k) => fmt(models[k], "brier") },
    { label: "Log loss", render: (k) => fmt(models[k], "logloss") },
    { label: "ECE", tip: "Expected calibration error (lower is better)", render: (k) => fmt(models[k], "ece") },
  ], keys.slice().sort((a, b) => models[a].logloss - models[b].logloss));

  const pairedRows = Object.entries(data.paired || {}).map(([key, metrics]) => ({
    comparison: (names[key.replace("_vs_statbotics", "")] || key) + " vs. Statbotics",
    accuracy: metrics.accuracy,
    brier: metrics.brier,
    logloss: metrics.logloss,
  }));
  const differenceText = (v, metric) => {
    if (!v) return "–";
    const scale = metric === "accuracy" ? 100 : 1;
    const unit = metric === "accuracy" ? " pp" : "";
    return `${(v.delta * scale > 0 ? "+" : "")}${(v.delta * scale).toFixed(metric === "accuracy" ? 2 : 4)}${unit} [${(v.ci_low * scale).toFixed(metric === "accuracy" ? 2 : 4)}, ${(v.ci_high * scale).toFixed(metric === "accuracy" ? 2 : 4)}]`;
  };
  const pairedTable = table([
    { label: "Paired comparison", left: true, render: (r) => r.comparison },
    { label: "Accuracy Δ", tip: "FRC Forecast minus Statbotics; positive favours FRC", render: (r) => differenceText(r.accuracy, "accuracy") },
    { label: "Brier Δ", tip: "FRC Forecast minus Statbotics; negative favours FRC", render: (r) => differenceText(r.brier, "brier") },
    { label: "Log loss Δ", tip: "FRC Forecast minus Statbotics; negative favours FRC", render: (r) => differenceText(r.logloss, "logloss") },
  ], pairedRows);

  // other sources are scored only on the matches they also predicted
  const sourceNames = { tba: "The Blue Alliance", match13: "match13 · xP" };
  const headToHead = (data.head_to_head || []).flatMap((x) => {
    const names2 = { ...names, ...sourceNames };
    const d = x.best_vs_source;
    return [
      h("h2", {}, "Head-to-head: " + (sourceNames[x.key] || x.label)),
      h("p", { class: "muted small" }, `${x.n.toLocaleString()} shared matches at ${x.events.toLocaleString()} events (${pct(x.coverage, 1)} of the matches above).` +
        (d ? ` ${names[x.best]} minus ${sourceNames[x.key]}: log loss ${differenceText(d.logloss, "logloss")}, accuracy ${differenceText(d.accuracy, "accuracy")} (95% interval).` : "")),
      table([
        { label: "Model", left: true, render: (k) => names2[k] || k },
        { label: "Accuracy", render: (k) => fmt(x.models[k], "accuracy") },
        { label: "Brier", render: (k) => fmt(x.models[k], "brier") },
        { label: "Log loss", render: (k) => fmt(x.models[k], "logloss") },
      ], Object.keys(x.models).sort((a, b) => x.models[a].logloss - x.models[b].logloss)),
    ];
  });

  const yearRows = (data.by_year || []).map((row) => ({
    year: row.year, n: row.metrics[best]?.n || row.metrics.statbotics_epa?.n || 0,
    frcAcc: row.metrics[best]?.accuracy, sbAcc: row.metrics.statbotics_epa?.accuracy,
    frcBrier: row.metrics[best]?.brier, sbBrier: row.metrics.statbotics_epa?.brier,
    frcLoss: row.metrics[best]?.logloss, sbLoss: row.metrics.statbotics_epa?.logloss,
  }));
  const yearTable = table([
    { label: "Season", left: true, render: (r) => r.year },
    { label: "Matches", render: (r) => r.n.toLocaleString() },
    { label: "FRC accuracy", render: (r) => pct(r.frcAcc, 2) },
    { label: "EPA accuracy", render: (r) => pct(r.sbAcc, 2) },
    { label: "FRC Brier", render: (r) => r.frcBrier == null ? "–" : r.frcBrier.toFixed(4) },
    { label: "EPA Brier", render: (r) => r.sbBrier == null ? "–" : r.sbBrier.toFixed(4) },
    { label: "FRC log loss", render: (r) => r.frcLoss == null ? "–" : r.frcLoss.toFixed(4) },
    { label: "EPA log loss", render: (r) => r.sbLoss == null ? "–" : r.sbLoss.toFixed(4) },
  ], yearRows);

  const splitLabels = {
    qualification: "Qualification",
    playoffs: "Playoffs",
    early_event: "Early event (avg. team < 2 matches)",
    mid_event: "Mid event (2–5 matches)",
    late_event: "Late event (5+ matches)",
  };
  const splitRows = Object.entries(data.slices || {}).map(([key, item]) => ({
    label: splitLabels[key] || key, n: item.n,
    frcAcc: item.metrics?.[best]?.accuracy, sbAcc: item.metrics?.statbotics_epa?.accuracy,
    frcLoss: item.metrics?.[best]?.logloss, sbLoss: item.metrics?.statbotics_epa?.logloss,
    frcBrier: item.metrics?.[best]?.brier, sbBrier: item.metrics?.statbotics_epa?.brier,
  }));
  const splitTable = table([
    { label: "Match subset", left: true, render: (r) => r.label },
    { label: "Matches", render: (r) => (r.n || 0).toLocaleString() },
    { label: "FRC accuracy", render: (r) => pct(r.frcAcc, 2) },
    { label: "EPA accuracy", render: (r) => pct(r.sbAcc, 2) },
    { label: "FRC Brier", render: (r) => r.frcBrier == null ? "–" : r.frcBrier.toFixed(4) },
    { label: "EPA Brier", render: (r) => r.sbBrier == null ? "–" : r.sbBrier.toFixed(4) },
    { label: "FRC log loss", render: (r) => r.frcLoss == null ? "–" : r.frcLoss.toFixed(4) },
    { label: "EPA log loss", render: (r) => r.sbLoss == null ? "–" : r.sbLoss.toFixed(4) },
  ], splitRows);

  const calStage = data.calibration?.[best] || [];
  const calStat = data.calibration?.statbotics_epa || [];
  const calRows = calStage.map((bin, i) => ({
    range: bin.range, n: bin.n,
    frcPred: bin.predicted, frcActual: bin.actual,
    sbPred: calStat[i]?.predicted, sbActual: calStat[i]?.actual,
  }));
  const calTable = table([
    { label: "Predicted range", left: true, render: (r) => r.range },
    { label: "FRC cases", render: (r) => r.n },
    { label: "FRC predicted", render: (r) => r.frcPred == null ? "–" : pct(r.frcPred, 1) },
    { label: "FRC actual", render: (r) => r.frcActual == null ? "–" : pct(r.frcActual, 1) },
    { label: "EPA predicted", render: (r) => r.sbPred == null ? "–" : pct(r.sbPred, 1) },
    { label: "EPA actual", render: (r) => r.sbActual == null ? "–" : pct(r.sbActual, 1) },
  ], calRows.filter((r) => r.n || calStat.some((b) => b.n)));

  const scope = data.scope || {};
  const statusLabel = data.status === "complete" ? "Complete" : data.status === "partial" ? "Partial data" : "Unavailable";
  const notes = [
    "The comparison joins exact TBA match keys and uses the same official matches, alliance colours, and results for every model.",
    "All probabilities are pre-match. Qualification and elimination matches are shown separately; ties, offseason matches, missing probabilities, alliance mismatches and score mismatches are excluded.",
    "Confidence intervals resample whole events, stratified by season. Each paired difference is FRC Forecast minus Statbotics on the same matches.",
    "For accuracy, a positive difference favours FRC Forecast. For Brier and log loss, a negative difference favours FRC Forecast. An interval spanning zero does not establish a clear winner.",
    "Every FRC Forecast model is fitted using only seasons before the one it predicts. The models marked NEW after the Kalman filter are trained on the eight seasons before it. Statbotics uses its stored EPA match prediction.",
    "The headline model was picked on these same matches, so its lead is a little optimistic. The Scorecard shows the choice the backtest would have made in advance.",
  ];
  const failed = (data.failed_years || []).map((x) => `${x.year || "API"}: ${x.error}`).join(" · ");
  app.replaceChildren(...[
    h("h1", {}, "Model comparison"),
    h("p", { class: "muted" }, `Walk-forward, pre-match probabilities · ${(data.years || []).join(", ")} · refreshed ${data.generated ? new Date(data.generated).toLocaleString() : "–"}`),
    h("div", { class: "row" }, h("span", { class: "pill " + (data.status === "complete" ? "up" : "") }, statusLabel),
      h("span", { class: "muted small" }, `${(scope.joined_matches || 0).toLocaleString()} shared matches · ${(scope.events || 0).toLocaleString()} events · ${(scope.coverage_pct * 100 || 0).toFixed(1)}% joined-match coverage`),
      h("a", { href: "data/comparison_matches.csv", download: "frc-forecast-statbotics-matches.csv" }, "Download matched predictions")),
    data.message ? h("div", { class: "card" }, h("p", { class: "muted" }, data.message)) : null,
    h("h2", {}, "Overall results"),
    h("p", { class: "muted small" }, "Every model is scored on the same joined matches. Higher accuracy is better; lower Brier, log loss and ECE are better."),
    overallTable,
    h("h2", {}, "Paired differences with 95% confidence intervals"),
    h("p", { class: "muted small" }, "Event-cluster bootstrap, stratified by season. Deltas are FRC Forecast minus Statbotics. The interval is more useful than a tiny difference in headline accuracy."),
    pairedTable,
    ...headToHead,
    (data.left_out || []).length ? h("p", { class: "muted small" }, data.left_out.join(" · ")) : null,
    h("h2", {}, "Year-by-year"),
    h("p", { class: "muted small" }, `"FRC" in the tables below is the ${names[best] || best}.`),
    yearTable,
    h("h2", {}, "Qualification, playoffs and match stage"),
    splitTable,
    h("h2", {}, "Probability calibration"),
    h("p", { class: "muted small" }, "For example, predictions around 70% should win close to 70% of the time. ECE is the weighted average calibration error."),
    calTable,
    h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, "Method and exclusions"),
      h("ul", {}, notes.map((note) => h("li", {}, note))),
      h("p", { class: "muted small" }, `Exact key matches: ${(scope.exact_key_matches || 0).toLocaleString()}; missing Statbotics key: ${(scope.missing_statbotics_key || 0).toLocaleString()}; missing probability: ${(scope.missing_statbotics_probability || 0).toLocaleString()}; alliance mismatches: ${(scope.alliance_mismatches || 0).toLocaleString()}; score mismatches: ${(scope.score_mismatches || 0).toLocaleString()}.`),
      failed ? h("p", { class: "neg small" }, "Source issues: " + failed) : null,
      h("p", { class: "muted small" }, "Sources: ", link("https://statbotics.popcornpenguins.com/", "Statbotics"), " · ", link("https://www.thebluealliance.com/", "The Blue Alliance"), " · ", link("https://www.match13.com/", "match13"), "." ))
  ].filter(Boolean));
}

// ---------- router
function route() {
  const [path] = location.hash.slice(1).split("?");
  const seg = path.split("/").filter(Boolean);
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("on", a.dataset.nav === (seg[0] === "team" || !seg[0] ? "rankings" : seg[0] === "event" ? "events" : seg[0])));
  window.scrollTo(0, 0);
  try {
    if (!seg[0]) viewRankings();
    else if (seg[0] === "team") viewTeam(+seg[1]);
    else if (seg[0] === "events") viewEvents();
    else if (seg[0] === "event") viewEvent(seg[1]);
    else if (seg[0] === "advancement") viewAdvancement();
    else if (seg[0] === "predict") viewPredict();
    else if (seg[0] === "simulate") viewSimulate(seg[1]);
    else if (seg[0] === "model") viewModel();
    else if (seg[0] === "scorecard") viewScorecard();
    else if (seg[0] === "comparison") viewComparison();
    else viewRankings();
  } catch (err) { app.replaceChildren(h("p", { class: "neg" }, "Something went wrong: " + err.message)); console.error(err); }
}
document.getElementById("search").addEventListener("input", (e) => {
  const v = e.target.value.trim();
  if (/^\d+$/.test(v) && S.byNum[+v]) location.hash = `#/team/${v}`; else location.hash = `#/?q=${encodeURIComponent(v)}`;
});
window.addEventListener("hashchange", route);
load().then(route).catch((e) => app.replaceChildren(h("p", { class: "neg" }, "Could not load data. Run backend/run.py first. " + e.message)));
