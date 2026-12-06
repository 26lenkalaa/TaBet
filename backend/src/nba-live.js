// The NBA's official injury report, for the basketball page's game panel: who is out, doubtful,
// questionable, probable or available for each game, and why. The league publishes it as a PDF every
// 15 minutes on game days (ak-static.cms.nba.com/referee/injury/Injury-Report_<date>_<hh>_<mm><AM|PM>.pdf,
// times in US Eastern). /api/live/nba finds the newest one, reads its table and serves it as JSON; Vercel's
// edge caches the reply for 5 minutes, so the league sees a handful of requests an hour at most.
// Display only: no model reads it.

import { getDocumentProxy } from "unpdf";

const REPORTS = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_";
const TIMEOUT_MS = 8000;
const STEP_MIN = 15;              // the league publishes every 15 minutes...
const LOOK_BACK_STEPS = 12;       // ...so look back 3 hours in 15-minute steps,
const LOOK_BACK_HOURS = 24;       // then a day in hourly steps (mornings and days without games)
const REPORT_TTL_MS = 5 * 60 * 1000;
export const CACHE_SECONDS = 300;

// Team names as the report writes them -> the codes the site uses (site/us-teams.js).
export const TEAM_CODES = {
  "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA",
  "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
  "Detroit Pistons": "DET", "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
  "LA Clippers": "LAC", "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
  "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP",
  "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
  "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
  "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS",
};

// The report's column headings; a cell belongs to the last heading that starts at or left of it.
const HEADINGS = [["date", "Game Date"], ["time", "Game Time"], ["matchup", "Matchup"], ["team", "Team"],
  ["player", "Player Name"], ["status", "Current Status"], ["reason", "Reason"]];
const DEFAULT_X = { date: 0, time: 110, matchup: 190, team: 255, player: 415, status: 575, reason: 655 };
const NOT_SUBMITTED = /NOT YET SUBMITTED/i;

export class NbaLiveError extends Error {}

// The report's URL for a time in US Eastern: { date: "2026-12-03", hour: 18, minute: 30 }.
export function reportUrl({ date, hour, minute }) {
  const h12 = hour % 12 === 0 ? 12 : hour % 12;
  return `${REPORTS}${date}_${String(h12).padStart(2, "0")}_${String(minute).padStart(2, "0")}${hour < 12 ? "AM" : "PM"}.pdf`;
}

// US Eastern wall-clock parts of a UTC time.
export function eastern(ms) {
  const parts = Object.fromEntries(new Intl.DateTimeFormat("en-US", {
    timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  }).formatToParts(new Date(ms)).map((p) => [p.type, p.value]));
  return { date: `${parts.year}-${parts.month}-${parts.day}`, hour: Number(parts.hour), minute: Number(parts.minute) };
}

// The report times to try, newest first: every 15 minutes back 3 hours, then every hour back a day.
export function candidateTimes(now) {
  const floor = now - (now % (STEP_MIN * 60 * 1000));
  const times = [];
  for (let i = 0; i < LOOK_BACK_STEPS; i++) times.push(eastern(floor - i * STEP_MIN * 60 * 1000));
  const hour = now - (now % (3600 * 1000)) - LOOK_BACK_STEPS * STEP_MIN * 60 * 1000;
  for (let i = 0; i < LOOK_BACK_HOURS; i++) times.push(eastern(hour - i * 3600 * 1000));
  const seen = new Set();
  return times.filter((t) => { const k = reportUrl(t); if (seen.has(k)) return false; seen.add(k); return true; });
}

// Text pieces of one page -> lines (pieces within 2 points of the same height), top of the page first,
// each a map of column -> text.
function pageLines(items) {
  const lines = [];
  for (const it of items) {
    if (!it.str.trim()) continue;
    let line = lines.find((l) => Math.abs(l.y - it.y) <= 2);
    if (!line) lines.push((line = { y: it.y, pieces: [] }));
    line.pieces.push(it);
  }
  const header = lines.find((l) => l.pieces.some((p) => p.str === "Matchup"));
  const x = { ...DEFAULT_X };
  if (header) {
    const text = header.pieces.slice().sort((a, b) => a.x - b.x);
    for (const [key, heading] of HEADINGS) {
      const first = text.find((p) => p.str === heading.split(" ")[0] && (heading.split(" ").length === 1 ||
        text.some((q) => q.str === heading.split(" ")[1] && q.x > p.x && q.x - p.x < 60)));
      if (first) x[key] = first.x - 5;
    }
  }
  const order = HEADINGS.map(([key]) => key);
  const column = (px) => order.reduce((c, key) => (px >= x[key] ? key : c), "date");
  return lines
    .filter((l) => l !== header)
    .sort((a, b) => b.y - a.y)
    .map((l) => {
      const cells = { y: l.y };
      for (const p of l.pieces.sort((a, b) => a.x - b.x)) {
        const c = column(p.x);
        cells[c] = cells[c] ? `${cells[c]} ${p.str}` : p.str;
      }
      return cells;
    });
}

function playerName(text) {
  const [last, first] = text.split(",").map((s) => s.trim());
  return first ? `${first} ${last}` : last;
}

// The report's table, from the text pieces of each page ([{ x, y, str }] per page), as games:
// [{ date, time_et, away, home, teams: { CODE: { submitted, players: [{ player, status, reason }] } } }].
// A long reason wraps onto lines just above and below its player's line; those join the nearest player.
export function parseReport(pages) {
  const rows = [];
  let carry = {};
  for (const items of pages) {
    const lines = pageLines(items).filter((l) => !/^Page\b/.test(l.team ?? "") && !/Injury Report:/.test(l.team ?? ""));
    const anchors = lines.filter((l) => l.player || l.status || NOT_SUBMITTED.test(l.reason ?? ""));
    for (const line of lines) {
      if (anchors.includes(line) || !anchors.length) continue;
      const near = anchors.reduce((a, b) => (Math.abs(b.y - line.y) < Math.abs(a.y - line.y) ? b : a));
      for (const key of ["reason", "team"]) {
        if (!line[key]) continue;
        near.extra = near.extra ?? { reason: [], team: [] };
        near.extra[key].push([line.y, line[key]]);
      }
    }
    for (const a of anchors) {
      for (const key of ["date", "time", "matchup", "team"]) if (a[key]) carry = { ...carry, [key]: a[key] };
      const joined = (key) => [[a.y, a[key]], ...(a.extra?.[key] ?? [])].filter(([, t]) => t)
        .sort((p, q) => q[0] - p[0]).map(([, t]) => t).join(" ").replace(/(\w)- (\w)/g, "$1-$2");   // "Two- Way" -> "Two-Way"
      if (a.team) carry.teamName = joined("team");
      rows.push({ ...carry, player: a.player ?? null, status: a.status ?? null, reason: joined("reason").replace(/^-$/, "") || null });
    }
  }

  const games = new Map();
  for (const r of rows) {
    if (!r.matchup || !r.date) continue;
    const [away, home] = r.matchup.split("@");
    const [m, d, y] = r.date.split("/");
    const key = `${y}-${m}-${d} ${r.matchup}`;
    if (!games.has(key)) games.set(key, { date: `${y}-${m}-${d}`, time_et: r.time?.replace(/\s*\(ET\)/, "") ?? null, away, home, teams: {} });
    const code = TEAM_CODES[r.teamName] ?? null;
    if (!code) continue;
    const team = (games.get(key).teams[code] ??= { submitted: true, players: [] });
    if (NOT_SUBMITTED.test(r.reason ?? "") && !r.player) team.submitted = false;
    else if (r.player) team.players.push({ player: playerName(r.player), status: r.status, reason: r.reason?.replace(/^Injury\/Illness - /, "") ?? null });
  }
  return [...games.values()];
}

async function pdfPages(bytes) {
  const pdf = await getDocumentProxy(new Uint8Array(bytes));
  const pages = [];
  for (let p = 1; p <= pdf.numPages; p++) {
    const content = await (await pdf.getPage(p)).getTextContent();
    pages.push(content.items.map((it) => ({ x: it.transform[4], y: it.transform[5], str: it.str })));
  }
  return pages;
}

export function createNbaLive({ fetchImpl = fetch, now = () => Date.now(), readPdf = pdfPages } = {}) {
  let cache = null;   // { at, body }
  let lastUrl = null;

  async function download(url) {
    let res;
    try {
      res = await fetchImpl(url, {
        headers: { "User-Agent": "TaBet/1.0 (student research project)", Accept: "application/pdf" },
        signal: AbortSignal.timeout(TIMEOUT_MS),
      });
    } catch (e) {
      throw new NbaLiveError(`the NBA's injury reports are unreachable (${e.name})`);
    }
    if (res.status === 403 || res.status === 404) return null;   // not published (S3 answers 403 for a missing file)
    if (!res.ok) throw new NbaLiveError(`the injury report returned ${res.status}`);
    return res.arrayBuffer();
  }

  return async function nba() {
    const t = now();
    if (cache && t - cache.at < REPORT_TTL_MS) return cache.body;
    for (const when of candidateTimes(t)) {
      const url = reportUrl(when);
      if (url === lastUrl && cache) { cache = { at: t, body: cache.body }; return cache.body; }   // nothing newer yet
      const bytes = await download(url);
      if (!bytes) continue;
      let games;
      try {
        games = parseReport(await readPdf(bytes));
      } catch (e) {
        throw new NbaLiveError(`the injury report could not be read (${e.message})`);
      }
      const body = { source: "NBA official injury report", report_url: url,
        published_et: `${when.date} ${String(when.hour).padStart(2, "0")}:${String(when.minute).padStart(2, "0")}`,
        updated_at: new Date(t).toISOString(), games };
      cache = { at: t, body };
      lastUrl = url;
      return body;
    }
    const body = { source: "NBA official injury report", report_url: null, published_et: null, updated_at: new Date(t).toISOString(), games: [] };
    cache = { at: t, body };
    return body;
  };
}
