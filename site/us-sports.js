/* NFL and NBA pages: the next game on its own playing surface in the two teams' colours, the
   model's track record against the market, and every game as a card (upcoming, or a past season).
   The page sets window.TABET_SPORT = "nfl" or "nba" before loading this file.
   NFL data: data/football.json (Elo, ties left out). NBA data: data/basketball.json (ratings with
   rest and travel, predicted score, and an over/under pick that replaces the margin on the cards; only the
   pick is in the data, never the sportsbook line). Market odds are a benchmark only.
   NBA only: clicking a game opens its detail panel (nba-game.js), and "Next up" is nba-next.js's rotating
   card for the next few days' games; both are loaded by basketball.html. */
(function () {
  "use strict";
  var SPORT = window.TABET_SPORT === "nba" ? "nba" : "nfl";
  var CFG = {
    nfl: { file: "data/football.json", team: window.TaBetUS.nfl, league: "NFL", kick: "Kick-off", noun: "game", accent: "#2B4C9B" },
    nba: { file: "data/basketball.json", team: window.TaBetUS.nba, league: "NBA", kick: "Tip-off", noun: "game", accent: "#C2531B" }
  }[SPORT];
  var PAGE = 36;
  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function r100(x) { return Math.round(x * 100); }
  function day(d) { return new Date(d + "T12:00:00Z").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }); }
  function dayShort(d) { return new Date(d + "T12:00:00Z").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", timeZone: "UTC" }); }
  /* NBA dates are US Eastern (NBA.com's): in UTC, tonight's games would turn into yesterday's at 7 pm ET */
  function today() { return SPORT === "nba" ? new Date().toLocaleDateString("en-CA", { timeZone: "America/New_York" }) : new Date().toISOString().slice(0, 10); }
  function badge(t, size) { return '<span class="badge' + (size ? " " + size : "") + '" style="background:' + t.bg + ";color:" + t.fg + ";--ring:" + t.ring + '">' + esc(t.code) + "</span>"; }

  /* one shape for both sports: {id, date, home, away, neutral, pH, margin, pred, rest, score, mkt, spread, type}
     NBA only: ou ("over" or "under") and ouHit (true, false, or null for a push or an ungraded game) */
  function norm(g, upcoming) {
    var pH = g.outcome_probabilities ? g.outcome_probabilities.home : g.p_home;
    var o = { id: g.game_id, date: g.game_date, home: g.home_team, away: g.away_team, neutral: !!g.neutral, pH: pH, type: g.game_type || null };
    if (g.history_through) o.history = g.history_through;
    if (g.margin != null) o.margin = g.margin;
    if (g.home_pts != null) o.pred = [g.home_pts, g.away_pts];
    if (g.home_rest_days !== undefined) o.rest = [g.home_rest_days, g.away_rest_days];
    if (!upcoming && g.home_score != null) o.score = [g.home_score, g.away_score];
    if (g.market_p_home != null && isFinite(g.market_p_home)) o.mkt = g.market_p_home;
    if (g.spread != null) o.spread = g.spread;
    if (SPORT === "nba" && g.ou) { o.ou = g.ou; o.ouHit = g.ou_hit == null ? null : g.ou_hit; }
    if (SPORT === "nba") { o.raw = g; if (g.tipoff) o.tip = g.tipoff; }   /* the detail panel reads the rest (why, box) from here */
    return o;
  }
  function ouLabel(g) { return g.ou === "over" ? "Over" : "Under"; }
  function rest(d) { return d == null ? "fresh" : d === 1 ? "back-to-back" : (d - 1) + (d === 2 ? " day off" : " days off"); }

  /* ---------- the next game on its surface ---------- */
  function gridiron(h, a) {
    var lines = "", nums = "", labels = ["10", "20", "30", "40", "50", "40", "30", "20", "10"];
    for (var i = 0; i <= 20; i++) lines += '<line x1="' + (100 + i * 50) + '" y1="0" x2="' + (100 + i * 50) + '" y2="533" stroke-opacity="' + (i % 2 ? 0.4 : 0.9) + '"/>';
    labels.forEach(function (t, k) { nums += '<text x="' + (200 + k * 100) + '" y="92">' + t + '</text><text x="' + (200 + k * 100) + '" y="470">' + t + "</text>"; });
    return '<svg class="lines" viewBox="0 0 1200 533" preserveAspectRatio="none" aria-hidden="true">' +
      '<rect x="0" y="0" width="100" height="533" fill="' + h.bg + '"/><rect x="1100" y="0" width="100" height="533" fill="' + a.bg + '"/>' +
      '<g fill="' + h.fg + '" font-family="&#39;Press Start 2P&#39;, monospace" font-size="22" text-anchor="middle"><text x="50" y="266" transform="rotate(-90 50 266)" dominant-baseline="middle">' + esc(h.short.toUpperCase()) + "</text></g>" +
      '<g fill="' + a.fg + '" font-family="&#39;Press Start 2P&#39;, monospace" font-size="22" text-anchor="middle"><text x="1150" y="266" transform="rotate(90 1150 266)" dominant-baseline="middle">' + esc(a.short.toUpperCase()) + "</text></g>" +
      '<g stroke="rgba(255,255,255,0.75)" stroke-width="3" vector-effect="non-scaling-stroke">' + lines + "</g>" +
      '<g fill="rgba(255,255,255,0.55)" font-family="system-ui, sans-serif" font-size="34" font-weight="700" text-anchor="middle">' + nums + "</g>" +
      '<circle cx="600" cy="266" r="58" fill="' + h.bg + '" stroke="' + h.ring + '" stroke-width="6"/><text x="600" y="268" fill="' + h.fg + '" font-family="&#39;Press Start 2P&#39;, monospace" font-size="28" text-anchor="middle" dominant-baseline="middle">' + esc(h.code) + "</text></svg>";
  }
  function court(h, a) {
    return '<svg class="lines" viewBox="0 0 940 500" preserveAspectRatio="none" aria-hidden="true">' +
      '<rect x="0" y="0" width="940" height="500" fill="none" stroke="' + h.bg + '" stroke-width="14"/>' +
      '<rect x="0" y="170" width="190" height="160" fill="' + h.bg + '" fill-opacity="0.88"/><rect x="750" y="170" width="190" height="160" fill="' + a.bg + '" fill-opacity="0.88"/>' +
      '<path d="M470 190 A60 60 0 0 0 470 310 Z" fill="' + h.bg + '" fill-opacity="0.88"/><path d="M470 190 A60 60 0 0 1 470 310 Z" fill="' + a.bg + '" fill-opacity="0.88"/>' +
      '<g font-family="&#39;Press Start 2P&#39;, monospace" font-size="20" text-anchor="middle" dominant-baseline="middle"><text x="95" y="250" fill="' + h.fg + '" transform="rotate(-90 95 250)">' + esc(h.code) + '</text><text x="845" y="250" fill="' + a.fg + '" transform="rotate(90 845 250)">' + esc(a.code) + "</text></g>" +
      '<g fill="none" stroke="rgba(255,255,255,0.8)" stroke-width="3" vector-effect="non-scaling-stroke"><rect x="7" y="7" width="926" height="486"/><line x1="470" y1="7" x2="470" y2="493"/>' +
      '<circle cx="470" cy="250" r="60"/><rect x="7" y="170" width="183" height="160"/><rect x="750" y="170" width="183" height="160"/><circle cx="190" cy="250" r="60"/><circle cx="750" cy="250" r="60"/>' +
      '<path d="M7 30 H140 A237.5 237.5 0 0 1 140 470 H7"/><path d="M933 30 H800 A237.5 237.5 0 0 0 800 470 H933"/><circle cx="52" cy="250" r="8"/><circle cx="888" cy="250" r="8"/></g></svg>';
  }
  var UP = [], pick = 0;
  function renderNext() {
    var el = $("next"), g = UP[pick];
    if (!g) { el.innerHTML = ""; return; }
    var h = CFG.team(g.home), a = CFG.team(g.away), cols = window.TaBetTeams.barColours(h, a, true), pA = 1 - g.pH, nav = UP.length > 1;
    var centre = g.pred ? '<span>Predicted score</span><span class="score">' + g.pred[0] + "–" + g.pred[1] + "</span><span>" + (g.margin != null ? esc((g.margin >= 0 ? h.short : a.short) + " by " + Math.abs(g.margin).toFixed(1)) : "") + "</span>" :
      '<span>' + (g.neutral ? "Neutral site" : "Home v away") + '</span><span class="score">VS</span><span>Ties left out</span>';
    var note = [];
    if (g.rest) note.push("Rest: " + h.short + " " + rest(g.rest[0]) + ", " + a.short + " " + rest(g.rest[1]) + ".");
    if (g.ou) note.push("Total points: we pick the " + ouLabel(g).toLowerCase() + ".");
    note.push(SPORT === "nfl" ? "Elo ratings from every result so far; win chances assume no tie." : "Ratings for offense, defense and pace, adjusted for rest, travel and injuries.");
    el.innerHTML = '<div class="kicker"><span class="dot" aria-hidden="true"></span><span class="px">' + (pick === 0 ? "NEXT UP" : "COMING UP") + '</span><span class="sub">' + CFG.league + (g.type ? ", " + esc(g.type.replace("_", "-")) : "") + "</span>" +
        (nav ? '<span class="count" aria-live="polite">Game ' + (pick + 1) + " of " + UP.length + "</span>" : "") + "</div>" +
      '<div class="surface ' + SPORT + (nav ? " nav" : "") + '">' + (SPORT === "nfl" ? gridiron(h, a) : court(h, a)) +
        (nav ? '<button class="navbtn prev" type="button" aria-label="Previous game"' + (pick === 0 ? " disabled" : "") + '>◀</button><button class="navbtn next" type="button" aria-label="Next game"' + (pick === UP.length - 1 ? " disabled" : "") + ">▶</button>" : "") +
        '<div class="feat"><div class="row1"><h2 id="next-title">' + esc(day(g.date)) + "</h2><span>" + (g.date === today() ? CFG.kick + ' <b class="px gold">TODAY</b>' : "") + "</span></div>" +
        '<div class="teams3"><div class="side">' + badge(h, "lg") + '<div class="nm"><span class="team">' + esc(h.short) + '</span><span class="pct">' + r100(g.pH) + "%</span></div></div>" +
          '<div class="mid">' + centre + "</div>" +
          '<div class="side away"><div class="nm"><span class="team">' + esc(a.short) + '</span><span class="pct">' + r100(pA) + "%</span></div>" + badge(a, "lg") + "</div></div>" +
        '<div class="pbar big" aria-hidden="true"><span style="width:' + g.pH * 100 + "%;background:" + cols[0] + '"></span><span style="width:' + pA * 100 + "%;background:" + cols[1] + '"></span></div>' +
        '<p class="foot">' + esc(note.join(" ")) + "</p>" + (PANEL ? '<button class="details" type="button">Game details ›</button>' : "") + "</div></div>";
    var db = el.querySelector(".feat .details");
    if (db) db.addEventListener("click", function () { PANEL.open(g); });
    var pb = el.querySelector(".navbtn.prev"), nb = el.querySelector(".navbtn.next");
    if (pb) pb.addEventListener("click", function () { go(pick - 1); });
    if (nb) nb.addEventListener("click", function () { go(pick + 1); });
  }
  function go(k) { if (k < 0 || k >= UP.length) return; pick = k; renderNext(); var b = $("next").querySelector(k > 0 ? ".navbtn.next" : ".navbtn.prev"); if (b && !b.disabled) b.focus(); else { var o = $("next").querySelector(".navbtn:not([disabled])"); if (o) o.focus(); } }

  /* ---------- track record: the latest season with market odds ---------- */
  function record(games) {
    var s = { n: 0, right: 0, model: 0, market: 0, closer: 0, withMkt: 0, ou: 0, ouHits: 0 };
    games.forEach(function (g) {
      if (g.ouHit != null) { s.ou++; s.ouHits += g.ouHit ? 1 : 0; }
      if (!g.score || g.score[0] === g.score[1]) return;
      var y = g.score[0] > g.score[1] ? 1 : 0;
      s.n++; s.right += (g.pH >= 0.5) === (y === 1);
      if (g.mkt != null) { s.withMkt++; s.model += Math.pow(g.pH - y, 2); s.market += Math.pow(g.mkt - y, 2); s.closer += Math.abs(g.pH - y) < Math.abs(g.mkt - y); }
    });
    return s;
  }
  function renderTiles(seasons) {
    var el = $("tiles"), best = null;
    for (var i = 0; i < seasons.length; i++) { var r = record(seasons[i].games); if (r.withMkt) { best = { season: seasons[i].season, r: r }; break; } }
    if (!best) { el.innerHTML = ""; if ($("evaluation")) $("evaluation").textContent = "No matched games with valid market odds in this season."; return; }
    var r2 = best.r;
    var evaluation = $("evaluation");
    if (evaluation) {
      var summary = seasons.find(function (s) { return s.season === best.season; }).summary;
      evaluation.textContent = summary.scored_games + " games with valid odds and a winner. Excluded: " +
        summary.ties + " ties, " + summary.missing_odds + " games without odds. " +
        "Winner accuracy on the matched games: TaBet " + r100(summary.elo_accuracy) +
        "%, market " + r100(summary.market_accuracy) + "%. Historical replay; not a profit test.";
    }
    el.innerHTML = '<div class="head"><div><span class="px kick">TRACK RECORD</span><h2>' + esc(String(best.season)) + " season, against the market</h2></div><span class=\"note\">Brier score: lower is better</span></div>" +
      '<div class="tiles"><div class="tile"><span class="k">Games forecast</span><span class="v">' + r2.n + '</span><span class="s">With a winner and a final score</span></div>' +
      '<div class="tile"><span class="k">We picked the winner</span><span class="v">' + r100(r2.right / r2.n) + '<small>%</small></span><span class="s">The side we gave over 50%</span></div>' +
      '<div class="tile"><span class="k">Closer than the market</span><span class="v">' + r2.closer + "<small> of " + r2.withMkt + '</small></span><span class="s">Games where our chance was nearer the result</span></div>' +
      '<div class="tile"><span class="k">Brier score</span><span class="v2">TaBet <span class="px">' + (r2.model / r2.withMkt).toFixed(3) + '</span>, market <span class="px">' + (r2.market / r2.withMkt).toFixed(3) + "</span></span>" +
        '<span class="s">' + (r2.model < r2.market ? "Lower probability error on these games; this does not measure betting profit." : "The market is still ahead, by " + ((r2.model - r2.market) / r2.withMkt).toFixed(3) + ".") + "</span></div>" +
      (r2.ou ? '<div class="tile"><span class="k">Over/under picks right</span><span class="v">' + (r2.ouHits / r2.ou * 100).toFixed(1) + '<small>%</small></span><span class="s">' + r2.ouHits + " of " + r2.ou + " (pushes left out). Betting needs about 52.4% to break even.</span></div>" : "") +
      "</div>";
  }

  /* ---------- every game, as cards ---------- */
  var DATA = null, shown = PAGE;
  var PANEL = (SPORT === "nba" ? window.TaBetNBAGame : window.TaBetNFLGame) || null, BY_ID = {};   /* NFL panel: football-game.js */
  var NEXT = SPORT === "nba" && window.TaBetNBANext ? window.TaBetNBANext : null;
  function card(g) {
    var h = CFG.team(g.home), a = CFG.team(g.away), cols = window.TaBetTeams.barColours(h, a, false), pA = 1 - g.pH, favH = g.pH >= 0.5;
    var top = '<span class="strip" aria-hidden="true"><span style="background:' + h.bg + '"></span><span style="background:' + a.bg + '"></span></span>';
    var tag = "";
    if (g.score) {
      var tie = g.score[0] === g.score[1], homeWon = g.score[0] > g.score[1];
      tag = tie ? '<span class="tag">Tie</span>' : (favH === homeWon ? '<span class="tag won">✓ Called it</span>' : '<span class="tag">Missed</span>');
    } else if (g.type && g.type !== "regular") tag = '<span class="tag">' + esc(g.type.replace("_", "-").toUpperCase()) + "</span>";
    var lines = g.score ? '<div class="res"><span class="t">' + badge(h, "sm") + esc(h.code) + '</span><span class="sc">' + g.score[0] + "–" + g.score[1] + '</span><span class="t away">' + esc(a.code) + badge(a, "sm") + "</span></div>" :
      '<div class="pair"><span class="t">' + badge(h) + (favH ? "<b>" : "<span>") + esc(h.short) + (favH ? "</b>" : "</span>") + '</span><span class="pct' + (favH ? " fav" : "") + '">' + r100(g.pH) + "%</span>" +
      '<span class="t">' + badge(a) + (favH ? "<span>" : "<b>") + esc(a.short) + (favH ? "</span>" : "</b>") + '</span><span class="pct' + (favH ? "" : " fav") + '">' + r100(pA) + "%</span></div>";
    var sub = [];
    if (g.history) sub.push("Results through " + esc(g.history));
    if (g.score) sub.push("We gave " + esc(h.code) + " <b>" + r100(g.pH) + "%</b>" + (g.mkt != null ? ", market " + r100(g.mkt) + "%" : ""));
    if (g.pred && !g.score) sub.push("Predicted <b>" + g.pred[0] + "–" + g.pred[1] + "</b>");
    if (g.ou) sub.push("Total <b>" + ouLabel(g) + "</b>" + (g.score ? (g.ouHit == null ? ", push" : g.ouHit ? " ✓" : " ✗") : ""));
    else if (g.margin != null) sub.push("Margin " + esc((g.margin >= 0 ? h.code : a.code) + " by " + Math.abs(g.margin).toFixed(1)));
    if (g.spread != null && g.score) sub.push("Spread " + (g.spread === 0 ? "pick’em" : esc((g.spread < 0 ? h.code : a.code) + " −" + Math.abs(g.spread).toFixed(1))));
    if (g.rest && !g.score) sub.push("Rest " + esc(h.code) + " " + rest(g.rest[0]) + ", " + esc(a.code) + " " + rest(g.rest[1]));
    if (PANEL) sub.push('<span class="more">Details ›</span>');
    var opening = PANEL ? '<div class="gcard click" data-id="' + esc(g.id) + '" role="button" tabindex="0" aria-label="' + esc(h.short + " v " + a.short + ", " + dayShort(g.date) + ": open game details") + '">' : '<div class="gcard">';
    return opening + top + '<div class="when"><span>' + esc(dayShort(g.date)) + (g.neutral ? " · neutral site" : "") + "</span>" + tag + "</div>" + lines +
      '<div><div class="pbar" aria-hidden="true"><span style="width:' + g.pH * 100 + "%;background:" + cols[0] + '"></span><span style="width:' + pA * 100 + "%;background:" + cols[1] + '"></span></div>' +
      '<div class="sub" style="margin-top:8px">' + sub.map(function (s) { return "<span>" + s + "</span>"; }).join("") + "</div></div></div>";
  }
  function list() {
    var v = $("view").value, rows;
    var season = DATA.seasons.find(function (s) { return String(s.season) === v; });
    rows = season ? season.games.slice().reverse() : DATA.upcoming;
    var teams = Array.from(new Set(rows.reduce(function (acc, g) { return acc.concat([g.home, g.away]); }, []))).sort();
    var sel = $("team").value;
    $("team").innerHTML = '<option value="">All teams</option>' + teams.map(function (c) { return '<option value="' + esc(c) + '">' + esc(c + " " + CFG.team(c).short) + "</option>"; }).join("");
    if (teams.indexOf(sel) >= 0) $("team").value = sel;
    var f = rows.filter(function (g) { return !$("team").value || g.home === $("team").value || g.away === $("team").value; });
    var vis = f.slice(0, shown);
    $("count").textContent = !f.length ? "No games in this view." : vis.length < f.length ? "Newest " + vis.length + " of " + f.length + " games" : f.length + " games";
    $("cards").innerHTML = vis.length ? vis.map(card).join("") : '<div class="empty">No games match this selection.</div>';
    $("more").hidden = vis.length >= f.length;
    $("more").textContent = "Show " + Math.min(PAGE, f.length - vis.length) + " more";
  }

  fetch(CFG.file, { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(function (d) {
    var t = today();
    DATA = { upcoming: (d.upcoming || []).map(function (g) { return norm(g, true); }).filter(function (g) { return g.date >= t; }).sort(function (x, y) { return x.date < y.date ? -1 : x.date > y.date ? 1 : 0; }),
             seasons: (d.reports || []).map(function (r) { return { season: r.summary.season, summary: r.summary, games: r.games.map(function (g) { return norm(g, false); }) }; }) };
    UP = DATA.upcoming.slice(0, 40);
    if (PANEL) {
      var all = DATA.upcoming.concat.apply(DATA.upcoming, DATA.seasons.map(function (s) { return s.games; }));
      all.forEach(function (g) { BY_ID[g.id] = g; });
      PANEL.init({ raw: d, games: all, team: CFG.team, badge: badge, rest: rest, day: day, dayShort: dayShort, today: today });
      var openCard = function (e) { var c = e.target.closest(".gcard.click"); if (c && BY_ID[c.getAttribute("data-id")]) PANEL.open(BY_ID[c.getAttribute("data-id")]); };
      $("cards").addEventListener("click", openCard);
      $("cards").addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { if (e.target.closest(".gcard.click")) { e.preventDefault(); openCard(e); } } });
    }
    if (NEXT) NEXT.init({ el: $("next"), games: DATA.upcoming, team: CFG.team, badge: badge, rest: rest, day: day, today: today, court: court, panel: PANEL });
    else renderNext();
    renderTiles(DATA.seasons);
    $("view").innerHTML = (DATA.upcoming.length ? '<option value="upcoming">Upcoming games</option>' : "") +
      DATA.seasons.map(function (s) { return '<option value="' + esc(s.season) + '">' + esc(s.season) + " results</option>"; }).join("");
    $("list").hidden = false;
    var reset = function () {
      shown = PAGE;
      list();
      var selected = DATA.seasons.find(function (s) { return String(s.season) === $("view").value; });
      renderTiles(selected ? [selected] : DATA.seasons);
    };
    $("view").addEventListener("change", reset); $("team").addEventListener("change", reset);
    $("more").addEventListener("click", function () { shown += PAGE; list(); });
    list();
    if (!NEXT && !UP.length) $("next").innerHTML = '<div class="empty">No upcoming ' + CFG.league + " games in this snapshot. Past seasons are below.</div>";
    $("built").textContent = "Snapshot " + d.as_of + (d.results_through ? ", results through " + d.results_through : "") + ". Market odds are a benchmark only." + (SPORT === "nfl" ? " Source: nflverse. Forecasts are snapshots, not live updates." : "");
  }).catch(function () {
    $("next").innerHTML = '<div class="empty">The ' + CFG.league + " forecasts didn’t load. Refresh the page; if it keeps happening, check that " + CFG.file + " is being served.</div>";
  });
})();
