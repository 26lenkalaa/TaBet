// /api/live/nba against a made-up injury report laid out like the NBA's PDF: columns found from the
// headings, reasons that wrap onto two lines, rows that carry the game and team down, pages that continue
// a team, teams that have not submitted, finding the newest report, caching, and upstream failures.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createApp } from "../src/app.js";
import { candidateTimes, createNbaLive, eastern, parseReport, reportUrl } from "../src/nba-live.js";

const X = { date: 24, time: 121, matchup: 201, team: 265, player: 426, status: 587, reason: 667 };
const piece = (key, y, str) => ({ x: X[key], y, str });
const header = (y) => [["date", "Game Date"], ["time", "Game Time"], ["matchup", "Matchup"], ["team", "Team"],
  ["player", "Player Name"], ["status", "Current Status"], ["reason", "Reason"]]
  .flatMap(([key, text]) => text.split(" ").map((word, i) => ({ x: X[key] + i * 30, y, str: word })));

const PAGE_1 = [
  { x: 289, y: 533, str: "Injury" }, { x: 356, y: 533, str: "Report:" }, { x: 438, y: 533, str: "12/03/26" },
  ...header(480),
  piece("date", 459, "12/03/2026"), piece("time", 459, "07:30 (ET)"), piece("matchup", 459, "WAS@MIA"),
  piece("team", 459, "Washington Wizards"), piece("player", 459, "Beekman, Reece"), piece("status", 459, "Out"),
  piece("reason", 459, "G League - Two- Way"),
  piece("reason", 371, "Injury/Illness - Left ACL Repair /"),         // wraps above and below its player
  piece("player", 364, "Watkins, Jamir"), piece("status", 364, "Out"),
  piece("reason", 357, "Surgery"),
  piece("team", 327, "Miami Heat"), piece("player", 327, "Udeh Jr., Ernest"), piece("status", 327, "Questionable"),
  piece("reason", 327, "Injury/Illness - Illness"),
  { x: 399, y: 50, str: "Page" }, { x: 420, y: 50, str: "1" },
];
const PAGE_2 = [
  ...header(480),
  piece("player", 459, "Miller, Leonard"), piece("status", 459, "Available"), piece("reason", 459, "-"),   // still Miami
  piece("time", 437, "08:00 (ET)"), piece("matchup", 437, "CLE@CHI"), piece("team", 437, "Cleveland Cavaliers"),
  piece("reason", 437, "NOT YET SUBMITTED"),
  piece("team", 415, "Chicago Bulls"), piece("player", 415, "Powell, Norman"), piece("status", 415, "Out"),
  piece("reason", 415, "Injury/Illness - Right Hamstring Strain"),
];

test("the report's table becomes games, teams and players", () => {
  const games = parseReport([PAGE_1, PAGE_2]);
  assert.deepEqual(games.map((g) => [g.date, g.time_et, g.away, g.home]), [["2026-12-03", "07:30", "WAS", "MIA"], ["2026-12-03", "08:00", "CLE", "CHI"]]);
  const [was, cle] = games;
  assert.deepEqual(was.teams.WAS.players, [
    { player: "Reece Beekman", status: "Out", reason: "G League - Two-Way" },
    { player: "Jamir Watkins", status: "Out", reason: "Left ACL Repair / Surgery" },
  ]);
  assert.deepEqual(was.teams.MIA.players.map((p) => [p.player, p.status, p.reason]),
    [["Ernest Udeh Jr.", "Questionable", "Illness"], ["Leonard Miller", "Available", null]]);
  assert.equal(cle.teams.CLE.submitted, false);
  assert.deepEqual(cle.teams.CLE.players, []);
  assert.equal(cle.teams.CHI.players[0].reason, "Right Hamstring Strain");
});

test("report URLs and the times to try use US Eastern time", () => {
  assert.equal(reportUrl({ date: "2026-12-03", hour: 18, minute: 30 }), "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-03_06_30PM.pdf");
  assert.equal(reportUrl({ date: "2026-12-03", hour: 0, minute: 0 }).slice(-14), "03_12_00AM.pdf");
  assert.equal(reportUrl({ date: "2026-12-03", hour: 12, minute: 15 }).slice(-14), "03_12_15PM.pdf");
  assert.deepEqual(eastern(Date.parse("2026-12-03T23:44:00Z")), { date: "2026-12-03", hour: 18, minute: 44 });
  const times = candidateTimes(Date.parse("2026-12-03T23:44:00Z"));
  assert.deepEqual(times.slice(0, 2), [{ date: "2026-12-03", hour: 18, minute: 30 }, { date: "2026-12-03", hour: 18, minute: 15 }]);
  assert.equal(new Set(times.map(reportUrl)).size, times.length);
});

function fakeLeague(published, calls = []) {
  return async (url) => {
    calls.push(url);
    if (!published.some((p) => url.endsWith(p))) return { ok: false, status: 403 };
    return { ok: true, status: 200, arrayBuffer: async () => new ArrayBuffer(8) };
  };
}

test("/api/live/nba serves the newest published report and caches it", async () => {
  const calls = [];
  let t = Date.parse("2026-12-03T23:44:00Z");   // 6:44 pm ET; the 6:30 report is not out yet, 6:15 is
  const nbaLive = createNbaLive({ fetchImpl: fakeLeague(["_06_15PM.pdf"], calls), now: () => t, readPdf: async () => [PAGE_1, PAGE_2] });
  const app = createApp({ repo: {}, nbaLive, log: { error() {} } });
  const server = app.listen(0);
  await new Promise((r) => server.once("listening", r));
  const base = `http://127.0.0.1:${server.address().port}/api`;
  try {
    const r = await fetch(`${base}/live/nba`);
    assert.equal(r.status, 200);
    assert.match(r.headers.get("cache-control"), /s-maxage=300/);
    const d = await r.json();
    assert.equal(d.published_et, "2026-12-03 18:15");
    assert.equal(d.games.length, 2);
    assert.equal(calls.length, 2);
    t += 60 * 1000;
    await fetch(`${base}/live/nba`);
    assert.equal(calls.length, 2, "a report is reused for 5 minutes");
    assert.ok((await (await fetch(`${base}/`)).json()).endpoints.includes("GET /api/live/nba"));
  } finally {
    server.close();
  }
});

test("with no report in the last day the games list is empty", async () => {
  const nbaLive = createNbaLive({ fetchImpl: fakeLeague([]), now: () => Date.parse("2026-07-15T15:00:00Z"), readPdf: async () => [] });
  const d = await nbaLive();
  assert.equal(d.report_url, null);
  assert.deepEqual(d.games, []);
});

test("the league's server failing is a 502 with a readable message", async () => {
  const nbaLive = createNbaLive({ fetchImpl: async () => ({ ok: false, status: 500 }) });
  const app = createApp({ repo: {}, nbaLive, log: { error() {} } });
  const server = app.listen(0);
  await new Promise((r) => server.once("listening", r));
  try {
    const r = await fetch(`http://127.0.0.1:${server.address().port}/api/live/nba`);
    assert.equal(r.status, 502);
    assert.match((await r.json()).error.message, /injury report is unavailable right now/);
    assert.equal(r.headers.get("cache-control"), "no-store");
  } finally {
    server.close();
  }
});

test("without the NBA source the route says it is not configured", async () => {
  const app = createApp({ repo: {}, log: { error() {} } });
  const server = app.listen(0);
  await new Promise((r) => server.once("listening", r));
  try {
    assert.equal((await fetch(`http://127.0.0.1:${server.address().port}/api/live/nba`)).status, 503);
  } finally {
    server.close();
  }
});
