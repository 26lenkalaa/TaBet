/* NBA page only: the game panel that opens when a game card, or "Game details" on the featured game,
   is clicked. us-sports.js calls TaBetNBAGame.init() once the data has loaded, then open(game).
   Sections: the forecast (or the forecast against the result), why the model thinks so (the margin in
   three parts and both teams' ratings), recent form and meetings, the box score of a played game, and the
   NBA's official injury report for games still to come (from /api/live/nba, refreshed every 5 minutes
   while the panel is open). Everything except the injury report comes from data/basketball.json. */
(function () {
  "use strict";
  var LIVE = "/api/live/nba", REFRESH_MS = 5 * 60000, FORM_GAMES = 5;
  var STATUS_ORDER = { Out: 0, Doubtful: 1, Questionable: 2, Probable: 3, Available: 4 };
  var C = null, dlg = null, current = null, timer = null, report = null, reportState = "idle";

  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function r100(x) { return Math.round(x * 100); }
  function signed(x, digits) { var v = Number(x).toFixed(digits == null ? 1 : digits); return (x > 0 ? "+" : x < 0 ? "−" : "") + v.replace("-", ""); }
  function rank(status) { return status in STATUS_ORDER ? STATUS_ORDER[status] : 5; }
  function pct(m, a) { return a ? (100 * m / a).toFixed(1) + "%" : "–"; }
  function section(title, body, note) {
    return '<section class="nbag-sec"><div class="nbag-h"><h3>' + esc(title) + "</h3>" + (note ? '<span class="note">' + note + "</span>" : "") + "</div>" + body + "</section>";
  }

  /* ---------- header and forecast ---------- */
  function head(g, h, a) {
    var status = g.score ? "Final" : g.date === C.today() ? "Tip-off today" : "Upcoming";
    var mid = g.score ? '<span class="score">' + g.score[0] + "–" + g.score[1] + "</span>" :
      (g.pred ? '<span>Predicted</span><span class="score">' + g.pred[0] + "–" + g.pred[1] + "</span>" : '<span class="score">VS</span>');
    return '<header class="nbag-top"><div class="row1"><h2 id="nbag-title">' + esc(h.short) + " v " + esc(a.short) + '</h2><span>' + esc(C.day(g.date)) + " · " + status +
        '</span><button class="nbag-close" type="button" aria-label="Close">✕</button></div>' +
      '<div class="teams3"><div class="side">' + C.badge(h, "lg") + '<div class="nm"><span class="team">' + esc(h.short) + '</span><span class="pct">' + r100(g.pH) + "%</span></div></div>" +
        '<div class="mid">' + mid + "</div>" +
        '<div class="side away"><div class="nm"><span class="team">' + esc(a.short) + '</span><span class="pct">' + r100(1 - g.pH) + "%</span></div>" + C.badge(a, "lg") + "</div></div></header>";
  }

  function forecast(g, h, a) {
    var fav = g.pH >= 0.5 ? h : a, items = [];
    items.push(["Win chance", esc(fav.code) + " " + r100(Math.max(g.pH, 1 - g.pH)) + "%", g.mkt != null ? "Market " + esc(h.code) + " " + r100(g.mkt) + "%" : "Our chance, not the market’s"]);
    if (g.margin != null) items.push(["Predicted margin", esc((g.margin >= 0 ? h : a).code) + " by " + Math.abs(g.margin).toFixed(1),
      g.score ? "Real: " + esc((g.score[0] > g.score[1] ? h : a).code) + " by " + Math.abs(g.score[0] - g.score[1]) : "Points, home minus away"]);
    if (g.pred) items.push(["Predicted score", g.pred[0] + "–" + g.pred[1], "Total " + (g.pred[0] + g.pred[1])]);
    if (g.ou) items.push(["Total points", "We pick the " + (g.ou === "over" ? "Over" : "Under"),
      g.score ? (g.ouHit == null ? "Push: landed on the line" : g.ouHit ? "✓ Right: " + (g.score[0] + g.score[1]) + " points" : "✗ Wrong: " + (g.score[0] + g.score[1]) + " points") : "Against the sportsbooks’ total"]);
    var verdict = "";
    if (g.score) {
      var homeWon = g.score[0] > g.score[1], called = (g.pH >= 0.5) === homeWon;
      verdict = '<p class="nbag-verdict ' + (called ? "won" : "") + '">' + (called ? "✓ We called it: " : "Missed: ") + "we gave " + esc(h.code) + " " + r100(g.pH) + "%, and " + esc((homeWon ? h : a).short) + " won.</p>";
    }
    return section(g.score ? "Our forecast against the result" : "Our forecast",
      verdict + '<div class="nbag-tiles">' + items.map(function (it) { return '<div class="nbag-tile"><span class="k">' + it[0] + '</span><span class="v">' + it[1] + '</span><span class="s">' + it[2] + "</span></div>"; }).join("") + "</div>");
  }

  /* ---------- why: the margin in three parts, and the teams' ratings ---------- */
  function why(g, h, a) {
    var raw = g.raw || {}, parts = raw.why, teams = C.raw.teams || {}, th = teams[g.home], ta = teams[g.away], body = "";
    if (parts) {
      var restNote = g.rest ? esc(h.code) + " " + C.rest(g.rest[0]) + ", " + esc(a.code) + " " + C.rest(g.rest[1]) : "Back-to-backs, long rests and travel";
      var rows = [["Team ratings", "Who is better on a neutral court", parts.ratings], ["Home court", "What playing at home is worth", parts.home_court], ["Rest and travel", restNote, parts.rest_travel]];
      if (parts.injuries != null) rows.push(["Injuries", outNote(g, h, a), parts.injuries]);
      var scale = Math.max(4, Math.abs(g.margin || 0), Math.abs(parts.ratings), Math.abs(parts.home_court), Math.abs(parts.rest_travel));
      body += '<div class="nbag-why">' + rows.map(function (r) {
        var v = r[2] || 0, w = Math.min(50, 50 * Math.abs(v) / scale), side = v >= 0 ? h : a;
        return '<div class="row"><div class="lbl"><b>' + r[0] + "</b><span>" + r[1] + '</span></div><div class="bar" aria-hidden="true"><span style="' + (v >= 0 ? "left:50%" : "right:50%") + ";width:" + w + "%;background:" + side.bg + '"></span></div>' +
          '<span class="val">' + (Math.abs(v) < 0.05 ? "even" : esc(side.code) + " +" + Math.abs(v).toFixed(1)) + "</span></div>";
      }).join("") +
        '<div class="row total"><div class="lbl"><b>Predicted margin</b><span>The ' + (rows.length === 4 ? "four" : "three") + ' added up</span></div><div></div><span class="val">' + esc((g.margin >= 0 ? h : a).code) + " +" + Math.abs(g.margin).toFixed(1) + "</span></div></div>";
    }
    if (th && ta) {
      var stats = [["Offense", "off", "Points per 100 possessions above an average offense"], ["Defense", "def", "Points per 100 fewer than an average defense allows"],
        ["Pace", "pace", "Possessions per game above average (rank 1 = fastest)"], ["Net rating", "net", "Offense plus defense"]];
      body += '<table class="nbag-table"><caption>' + (g.score ? "Ratings today, after every game played so far" : "Ratings going into the game") + '</caption><thead><tr><th scope="col"></th><th scope="col">' + C.badge(h, "sm") + esc(h.code) + '</th><th scope="col">' + C.badge(a, "sm") + esc(a.code) + "</th></tr></thead><tbody>" +
        stats.map(function (s) {
          var hv = th[s[1]], av = ta[s[1]], better = s[1] === "pace" ? null : hv > av ? 0 : av > hv ? 1 : null;
          return '<tr><th scope="row">' + s[0] + '<span>' + s[2] + "</span></th>" + [hv, av].map(function (v, i) {
            return "<td" + (better === i ? ' class="best"' : "") + ">" + signed(v) + ' <small>#' + (i ? ta : th)[s[1] + "_rank"] + "</small></td>";
          }).join("") + "</tr>";
        }).join("") + "</tbody></table>";
    }
    var sat = g.score && g.raw && g.raw.missing;
    if (sat) body += '<p class="note">Didn’t play: ' + [[h, sat[0]], [a, sat[1]]].filter(function (x) { return x[1].length; })
      .map(function (x) { return "<b>" + esc(x[0].code) + "</b> " + x[1].map(esc).join(", "); }).join("; ") + ". The forecast above counts them as missing: past games are replayed with who actually sat out.</p>";
    if (!body) return "";
    return section("Why we think this", body, parts ? "Points of margin" : "");
  }

  function outNote(g, h, a) {
    var out = g.raw && g.raw.out, parts = [];
    if (out) [[h, out.home], [a, out.away]].forEach(function (x) {
      if (x[1] && x[1].length) parts.push(esc(x[0].code) + ": " + x[1].map(function (p) { return esc(p.name) + " (" + esc(String(p.status).toLowerCase()) + ")"; }).join(", "));
    });
    return parts.length ? parts.join("; ") : "Nobody in either rotation is listed as out";
  }

  /* ---------- form: each team's last games, and the meetings this past year ---------- */
  function played(code, before) {
    return C.games.filter(function (x) { return x.score && x.date < before && (x.home === code || x.away === code); })
      .sort(function (x, y) { return x.date < y.date ? 1 : x.date > y.date ? -1 : 0; });
  }
  function result(x, code) {
    var home = x.home === code, us = home ? x.score[0] : x.score[1], them = home ? x.score[1] : x.score[0];
    return { won: us > them, text: us + "–" + them, opp: home ? x.away : x.home, at: home ? "v" : "@" };
  }
  function form(g, h, a) {
    var cols = [h, a].map(function (t) {
      var list = played(t.code, g.date).slice(0, FORM_GAMES);
      if (!list.length) return '<div class="nbag-form"><b>' + C.badge(t, "sm") + esc(t.short) + "</b><p class=\"note\">No games yet.</p></div>";
      var wins = list.filter(function (x) { return result(x, t.code).won; }).length;
      return '<div class="nbag-form"><b>' + C.badge(t, "sm") + esc(t.short) + ' <span class="note">' + wins + "–" + (list.length - wins) + " in the last " + list.length + "</span></b><ol>" +
        list.map(function (x) {
          var r = result(x, t.code);
          return '<li><span class="wl ' + (r.won ? "w" : "l") + '">' + (r.won ? "W" : "L") + "</span><span>" + r.at + " " + esc(r.opp) + '</span><span class="sc">' + r.text + '</span><span class="note">' + esc(C.dayShort(x.date)) + "</span></li>";
        }).join("") + "</ol></div>";
    });
    var yearAgo = new Date(Date.parse(g.date + "T12:00:00Z") - 365 * 864e5).toISOString().slice(0, 10);
    var meet = played(h.code, g.date).filter(function (x) { return x.date >= yearAgo && (x.home === a.code || x.away === a.code); });
    var h2h = meet.length ? '<ul class="nbag-h2h">' + meet.map(function (x) {
      var winner = x.score[0] > x.score[1] ? x.home : x.away;
      return "<li><span>" + esc(C.dayShort(x.date)) + "</span><span>" + esc(x.away) + " @ " + esc(x.home) + '</span><span class="sc">' + x.score[1] + "–" + x.score[0] + "</span><b>" + esc(winner) + " won</b></li>";
    }).join("") + "</ul>" : '<p class="note">They haven’t met in the past year.</p>';
    return section("Form", '<div class="nbag-forms">' + cols.join("") + "</div><h4>Meetings in the past year</h4>" + h2h, "Newest first");
  }

  /* ---------- box score of a played game ---------- */
  function box(g, h, a) {
    var b = g.raw && g.raw.box, cols = C.raw.box_columns;
    if (!b || !cols) return "";
    function v(i, name) { return b[i][cols.indexOf(name)]; }
    var rows = [
      ["Field goals", function (i) { return v(i, "fgm") + "/" + v(i, "fga"); }, function (i) { return v(i, "fgm") / v(i, "fga"); }, function (i) { return pct(v(i, "fgm"), v(i, "fga")); }],
      ["3-pointers", function (i) { return v(i, "fg3m") + "/" + v(i, "fg3a"); }, function (i) { return v(i, "fg3m") / v(i, "fg3a"); }, function (i) { return pct(v(i, "fg3m"), v(i, "fg3a")); }],
      ["Free throws", function (i) { return v(i, "ftm") + "/" + v(i, "fta"); }, function (i) { return v(i, "ftm") / v(i, "fta"); }, function (i) { return pct(v(i, "ftm"), v(i, "fta")); }],
      ["Rebounds", function (i) { return v(i, "reb"); }, function (i) { return v(i, "reb"); }],
      ["Assists", function (i) { return v(i, "ast"); }, function (i) { return v(i, "ast"); }],
      ["Turnovers", function (i) { return v(i, "tov"); }, function (i) { return -v(i, "tov"); }],
    ];
    return section("Box score", '<table class="nbag-table"><thead><tr><th scope="col"></th><th scope="col">' + C.badge(h, "sm") + esc(h.code) + '</th><th scope="col">' + C.badge(a, "sm") + esc(a.code) + "</th></tr></thead><tbody>" +
      rows.map(function (r) {
        var s0 = r[2](0), s1 = r[2](1), better = s0 > s1 ? 0 : s1 > s0 ? 1 : null;
        return '<tr><th scope="row">' + r[0] + "</th>" + [0, 1].map(function (i) { return "<td" + (better === i ? ' class="best"' : "") + ">" + r[1](i) + (r[3] ? " <small>" + r[3](i) + "</small>" : "") + "</td>"; }).join("") + "</tr>";
      }).join("") + "</tbody></table>", "Team totals");
  }

  /* ---------- the NBA's injury report, for games still to come ---------- */
  function loadReport() {
    if (reportState === "loading") return;
    reportState = "loading";
    fetch(LIVE, { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(function (d) { report = d; reportState = "ok"; }, function () { reportState = report ? "ok" : "error"; })
      .then(function () { if (current) refreshInjuries(); });
  }
  function injuries(g, h, a) {
    var body;
    if (reportState === "error") body = '<p class="note">The injury report didn’t load. It’s fetched from the NBA when you open a game; try again in a minute.</p>';
    else if (!report) body = '<p class="note">Loading the NBA’s injury report…</p>';
    else {
      var game = (report.games || []).find(function (x) { return x.date === g.date && x.home === g.home && x.away === g.away; });
      if (!game) body = '<p class="note">' + (report.published_et ? "The latest report (" + esc(report.published_et) + " ET) doesn’t list this game yet. " : "") +
        "The NBA publishes it on game days and the day before; check back closer to tip-off.</p>";
      else body = '<div class="nbag-forms">' + [h, a].map(function (t) {
        var team = game.teams[t.code];
        var list = team ? team.players.slice().sort(function (x, y) { return rank(x.status) - rank(y.status); }) : [];
        var inner = !team ? '<p class="note">Nobody listed.</p>' : !team.submitted ? '<p class="note">Not submitted yet.</p>' : !list.length ? '<p class="note">Nobody listed.</p>' :
          '<ul class="nbag-inj">' + list.map(function (p) {
            return '<li><span class="st ' + esc(String(p.status || "").toLowerCase()) + '">' + esc(p.status || "–") + "</span><b>" + esc(p.player) + "</b>" + (p.reason ? '<span class="note">' + esc(p.reason) + "</span>" : "") + "</li>";
          }).join("") + "</ul>";
        return '<div class="nbag-form"><b>' + C.badge(t, "sm") + esc(t.short) + "</b>" + inner + "</div>";
      }).join("") + "</div>";
    }
    var note = report && report.published_et ? 'NBA official report, <a href="' + esc(report.report_url) + '" target="_blank" rel="noopener">' + esc(report.published_et) + " ET</a>" : "NBA official report";
    return '<div id="nbag-inj">' + section("Injury report", body + '<p class="note">Starting line-ups are announced about 30 minutes before tip-off. Rotation players listed here lower their team’s forecast (Out fully, Doubtful 75%, Questionable 50%, Probable 10%); see “Why we think this”. The forecast was made with the report from the last data update, so a newer report can differ.</p>', note) + "</div>";
  }
  function refreshInjuries() {
    var el = dlg.querySelector("#nbag-inj");
    if (!el || !current) return;
    var h = C.team(current.home), a = C.team(current.away);
    el.outerHTML = injuries(current, h, a);
  }

  /* ---------- the dialog ---------- */
  function render() {
    var g = current, h = C.team(g.home), a = C.team(g.away);
    dlg.innerHTML = '<div class="nbag-in" style="--hc:' + h.bg + ";--ac:" + a.bg + '">' + head(g, h, a) + '<div class="nbag-body">' +
      forecast(g, h, a) + (g.score ? "" : injuries(g, h, a)) + why(g, h, a) + box(g, h, a) + form(g, h, a) + "</div></div>";
  }
  function close() { if (dlg.open) dlg.close(); }
  function open(g) {
    if (!C || !g) return;
    current = g;
    clearInterval(timer);
    if (!g.score) { loadReport(); timer = setInterval(function () { if (!document.hidden) loadReport(); }, REFRESH_MS); }
    render();
    if (!dlg.open) dlg.showModal();
    dlg.scrollTop = 0;
    var btn = dlg.querySelector(".nbag-close"); if (btn) btn.focus();
  }
  function init(ctx) {
    C = ctx;
    dlg = document.createElement("dialog");
    dlg.className = "nbag";
    dlg.setAttribute("aria-labelledby", "nbag-title");
    document.body.appendChild(dlg);
    dlg.addEventListener("click", function (e) { if (e.target === dlg || e.target.closest(".nbag-close")) close(); });
    dlg.addEventListener("close", function () { clearInterval(timer); current = null; if (C.onClose) C.onClose(); });
  }
  window.TaBetNBAGame = { init: init, open: open };
})();
