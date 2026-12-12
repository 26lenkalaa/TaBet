/* NFL Matches page (football-matches.html): completed regular-season games, newest week first, with the
   final score, TaBet's pick and the market's pick. Data: data/football.json (built by Football/export_site.py).
   The week comes from the nflverse game id, e.g. 2026_13_KC_LA is week 13 of 2026. */
(function () {
  "use strict";
  var TEAM = window.TaBetUS.nfl, WEEKS_PER_PAGE = 3;
  var DATA = null, shownWeeks = WEEKS_PER_PAGE, PANEL = window.TaBetNFLGame || null, BY_ID = {};
  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function r100(x) { return Math.round(x * 100); }
  function dayShort(d) { return new Date(d + "T12:00:00Z").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", timeZone: "UTC" }); }
  function badge(t, size) { return '<span class="badge' + (size ? " " + size : "") + '" style="background:' + t.bg + ";color:" + t.fg + ";--ring:" + t.ring + '">' + esc(t.code) + "</span>"; }
  function weekOf(id) { var m = /^\d{4}_(\d{2})_/.exec(id); return m ? Number(m[1]) : null; }

  /* one completed game: who won, and whether each side's pick was right */
  function norm(g, season) {
    var o = { id: g.game_id, season: season, week: weekOf(g.game_id), date: g.game_date, home: g.home_team, away: g.away_team,
              neutral: !!g.neutral, pH: g.p_home, mkt: g.market_p_home != null && isFinite(g.market_p_home) ? g.market_p_home : null,
              score: [g.home_score, g.away_score] };
    o.tie = o.score[0] === o.score[1];
    o.qbChange = !!g.qb_not_usual;
    if (!o.tie) {
      o.homeWon = o.score[0] > o.score[1];
      o.ours = (o.pH >= 0.5) === o.homeWon;
      if (o.mkt != null) {
        o.theirs = (o.mkt >= 0.5) === o.homeWon;
        var y = o.homeWon ? 1 : 0;
        o.closer = Math.abs(o.pH - y) < Math.abs(o.mkt - y);
      }
    }
    return o;
  }

  function tally(games) {
    var s = { n: 0, ours: 0, mktN: 0, theirs: 0, closer: 0 };
    games.forEach(function (g) {
      if (g.tie) return;
      s.n++; s.ours += g.ours ? 1 : 0;
      if (g.mkt != null) { s.mktN++; s.theirs += g.theirs ? 1 : 0; s.closer += g.closer ? 1 : 0; }
    });
    return s;
  }
  function pct(a, b) { return b ? Math.round(a / b * 100) + "%" : "–"; }

  function pickLine(label, pHome, right, h, a, tie) {
    if (pHome == null) return '<span class="who">' + label + '</span><span class="p na">No odds</span><span></span>';
    var fav = pHome >= 0.5 ? h : a, p = pHome >= 0.5 ? pHome : 1 - pHome;
    var mark = tie ? '<span class="na">Tie</span>' : right ? '<span class="ok">✓ Right</span>' : '<span class="no">✗ Wrong</span>';
    return '<span class="who">' + label + '</span><span class="p">' + esc(fav.short) + " " + r100(p) + "%</span>" + mark;
  }

  function card(g) {
    var h = TEAM(g.home), a = TEAM(g.away), cols = window.TaBetTeams.barColours(h, a, false);
    var flags = [];
    if (!g.tie && !g.ours) flags.push('<span class="tag">Upset</span>');
    if (g.closer) flags.push('<span class="tag won">Closer than the market</span>');
    if (g.tie) flags.push('<span class="tag">Tie</span>');
    if (PANEL && PANEL.logged(g.id)) flags.push('<span class="tag logged">Saved before kickoff</span>');
    if (g.qbChange) flags.push('<span class="tag">Backup or new QB</span>');
    var hc = g.tie ? "" : g.homeWon ? " win" : " lose", ac = g.tie ? "" : g.homeWon ? " lose" : " win";
    var label = h.short + " " + g.score[0] + ", " + a.short + " " + g.score[1] + ", " + dayShort(g.date);
    return '<article class="gcard click" data-id="' + esc(g.id) + '" role="button" tabindex="0" aria-label="' + esc(label + ": open game details") + '"><span class="strip" aria-hidden="true"><span style="background:' + h.bg + '"></span><span style="background:' + a.bg + '"></span></span>' +
      '<div class="when"><span>' + esc(dayShort(g.date)) + (g.neutral ? " · neutral site" : "") + '</span><span class="flags">' + flags.join("") + "</span></div>" +
      '<div class="res"><span class="t' + hc + '">' + badge(h, "sm") + esc(h.short) + '</span><span class="sc">' + g.score[0] + "–" + g.score[1] + '</span><span class="t away' + ac + '">' + esc(a.short) + badge(a, "sm") + "</span></div>" +
      '<div><div class="pbar" aria-hidden="true" title="Our chance before kickoff"><span style="width:' + g.pH * 100 + "%;background:" + cols[0] + '"></span><span style="width:' + (1 - g.pH) * 100 + "%;background:" + cols[1] + '"></span></div>' +
      '<div class="picks" style="margin-top:10px">' + pickLine("TaBet", g.pH, g.ours, h, a, g.tie) + pickLine("Market", g.mkt, g.theirs, h, a, g.tie) + "</div>" +
      '<div class="sub" style="margin-top:10px"><span></span><span class="more">Why this forecast ›</span></div></div></article>';
  }

  function tiles(s, scope) {
    if (!s.n) { $("summary").innerHTML = ""; return; }
    $("summary").innerHTML =
      '<div class="tile"><span class="k">TaBet picked the winner</span><span class="v">' + pct(s.ours, s.n) + '</span><span class="s">' + s.ours + " of " + s.n + " " + esc(scope) + "</span></div>" +
      '<div class="tile"><span class="k">The market picked the winner</span><span class="v">' + pct(s.theirs, s.mktN) + '</span><span class="s">' + s.theirs + " of " + s.mktN + " with odds</span></div>" +
      '<div class="tile"><span class="k">Closer than the market</span><span class="v">' + s.closer + "<small> of " + s.mktN + '</small></span><span class="s">Games where our chance for the winner was higher</span></div>';
  }

  function fillSelect(el, options, keep) {
    var old = el.value;
    el.innerHTML = options.map(function (o) { return '<option value="' + esc(o[0]) + '">' + esc(o[1]) + "</option>"; }).join("");
    if (keep && options.some(function (o) { return String(o[0]) === old; })) el.value = old;
  }

  function seasonGames() { var s = DATA.find(function (x) { return String(x.season) === $("season").value; }); return s ? s.games : []; }

  function refreshFilters(keep) {
    var games = seasonGames();
    var weeks = Array.from(new Set(games.map(function (g) { return g.week; }))).filter(function (w) { return w != null; }).sort(function (x, y) { return y - x; });
    fillSelect($("week"), [["", "All weeks"]].concat(weeks.map(function (w) { return [String(w), "Week " + w]; })), keep);
    var teams = Array.from(new Set(games.reduce(function (acc, g) { return acc.concat([g.home, g.away]); }, []))).sort();
    fillSelect($("team"), [["", "All teams"]].concat(teams.map(function (c) { return [c, c + " " + TEAM(c).short]; })), keep);
  }

  function render() {
    var week = $("week").value, team = $("team").value;
    var games = seasonGames().filter(function (g) { return (!week || String(g.week) === week) && (!team || g.home === team || g.away === team); });
    var scope = week ? "in week " + week : team ? "games for the " + TEAM(team).short : "games this season";
    tiles(tally(games), scope);
    var byWeek = {};
    games.forEach(function (g) { (byWeek[g.week] = byWeek[g.week] || []).push(g); });
    var order = Object.keys(byWeek).map(Number).sort(function (x, y) { return y - x; });
    var vis = order.slice(0, shownWeeks);
    $("weeks").innerHTML = !order.length ? '<div class="empty">No completed games match this selection.</div>' : vis.map(function (w) {
      var list = byWeek[w].slice().sort(function (x, y) { return x.date < y.date ? -1 : x.date > y.date ? 1 : x.id < y.id ? -1 : 1; }), t = tally(list);
      return '<section class="week" aria-labelledby="wk-' + w + '"><div class="wkhead"><h3 id="wk-' + w + '">Week ' + w + "</h3><span>" + list.length + (list.length === 1 ? " game" : " games") +
        (t.n ? " · TaBet " + t.ours + " of " + t.n + " right" + (t.mktN ? ", market " + t.theirs + " of " + t.mktN : "") : "") + "</span></div>" +
        '<div class="grid">' + list.map(card).join("") + "</div></section>";
    }).join("");
    var left = order.length - vis.length;
    $("more").hidden = left <= 0;
    $("more").textContent = "Show earlier weeks (" + left + " more)";
  }

  fetch("data/football.json", { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(function (d) {
    DATA = (d.reports || []).map(function (rep) {
      var season = rep.summary.season;
      return { season: season, games: rep.games.map(function (g) { return norm(g, season); }) };
    }).filter(function (s) { return s.games.length; }).sort(function (x, y) { return y.season - x.season; });
    if (!DATA.length) { $("weeks").innerHTML = '<div class="empty">No completed NFL games in this snapshot yet.</div>'; return; }
    DATA.forEach(function (s) { s.games.forEach(function (g) { BY_ID[g.id] = g; }); });
    if (PANEL) {
      PANEL.init({ raw: d, team: TEAM });
      var openCard = function (e) { var c = e.target.closest(".gcard.click"); if (c && BY_ID[c.getAttribute("data-id")]) PANEL.open(BY_ID[c.getAttribute("data-id")]); };
      $("weeks").addEventListener("click", openCard);
      $("weeks").addEventListener("keydown", function (e) { if ((e.key === "Enter" || e.key === " ") && e.target.closest(".gcard.click")) { e.preventDefault(); openCard(e); } });
    }
    fillSelect($("season"), DATA.map(function (s) { return [String(s.season), s.season + " season"]; }), false);
    refreshFilters(false);
    var reset = function () { shownWeeks = WEEKS_PER_PAGE; render(); };
    $("season").addEventListener("change", function () { refreshFilters(true); reset(); });
    $("week").addEventListener("change", reset);
    $("team").addEventListener("change", reset);
    $("more").addEventListener("click", function () { shownWeeks += WEEKS_PER_PAGE; render(); });
    render();
    $("built").textContent = "Snapshot " + d.as_of + (d.results_through ? ", results through " + d.results_through : "") + ". Regular season only. Source: nflverse. Market odds are a benchmark only.";
  }).catch(function () {
    $("weeks").innerHTML = '<div class="empty">The NFL results couldn’t load. Try refreshing the page.</div>';
  });
})();
