// Used by test_sim_js.py: reads {field, beta, doubleElim, nsims} on stdin, prints the browser simulator's results.
const Sim = require("../site/sim.js");
const a = JSON.parse(require("fs").readFileSync(0, "utf8"));
const n = a.field.length;
const out = {
  rows: Sim.monteCarlo(a.field, a),
  qual_points: [...Array(n)].map((_, i) => Sim.qualPoints(i + 1, n)),
  checks: [],
};
for (const doubleElim of [true, false]) {                       // step through brackets the way the page does
  const SA = [8, 7, 6, 5, 4, 3, 2, 1], winners = [];
  let state = Sim.playoffs(doubleElim, SA, winners);
  while (state.next) { winners.push(state.next.a); state = Sim.playoffs(doubleElim, SA, winners); }
  out.checks.push({ matches: state.played.length, result: state.result });
}
const order = [...Array(30).keys()];
const invited = Sim.selection(order, [3]);                       // alliance 1 invites the 4th seed captain
out.captains_after_invite = invited.alliances.map((x) => x[0]);
out.second_turn_can_invite = invited.captains;
out.first_available = Sim.selection(order, []).available;
out.full = Sim.selection(order, Sim.autoSelect(order, order.map((i) => -i), order.map(() => 0), [3])).alliances;
console.log(JSON.stringify(out));
