/* NFL game panel: opens from a game card (football.html via us-sports.js, and football-matches.html).
   Shows why the model gave its chance as the exact sum it used, the baseline model and the market for the
   same game, the forecast saved before kickoff (if any), quarterbacks, and which inputs were available.
   Everything comes from data/football.json (Football/export_site.py). */
(function () {
  "use strict";
  var C = null, dlg = null, RAW = {}, LOGGED = {};
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function r100(x) { return Math.round(x * 100); }
  function p1(x) { return (x * 100).toFixed(1) + "%"; }
  function signed(x) { var v = Math.round(x * 10) / 10; return (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1).replace(/\.0$/, ""); }
  function badge(t, size) { return '<span class="badge' + (size ? " " + size : "") + '" style="background:' + t.bg + ";color:" + t.fg + ";--ring:" + t.ring + '">' + esc(t.code) + "</span>"; }
  function day(d) { return new Date(d + "T12:00:00Z").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }); }
  function when(iso) {
    var d = new Date(iso);
    return d.toLocaleString("en-US", { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone: "America/New_York" }) + " ET";
  }
  function section(title, body, note) {
    return '<section class="nflg-sec"><div class="nflg-h"><h3>' + esc(title) + "</h3>" + (note ? '<span class="note">' + note + "</span>" : "") + "</div>" + body + "</section>";
  }
  function restWord(d) { return d == null ? "unknown" : d + (d === 1 ? " day" : " days"); }

  /* the exact sum behind the chance */
  function why(raw, h, a, pH) {
    var x = raw.explain;
    if (!x) return section("Why this forecast", '<p class="note">The breakdown isn’t in this snapshot.</p>');
    var rows = [
      [esc(h.short) + " rating", "", Math.round(x.home_rating)],
      [esc(a.short) + " rating", "", Math.round(x.away_rating)],
      ["Rating difference", esc(h.code) + " − " + esc(a.code) + ": who is better on a neutral field", signed(x.home_rating - x.away_rating)],
      ["Home field", x.home_field ? esc(h.short) + " at home" : "Neutral site", signed(x.home_field)]
    ];
    if ("rest" in x && x.home_rest !== undefined) rows.push(["Rest", x.rest_missing ? "Rest days not listed, so no adjustment" : esc(h.code) + " " + restWord(x.home_rest) + ", " + esc(a.code) + " " + restWord(x.away_rest), signed(x.rest)]);
    var fav = x.gap >= 0 ? h : a;
    return section("Why this forecast",
      '<table class="nflg-sum"><tbody>' + rows.map(function (r, i) {
        return "<tr" + (i === 2 ? ' class="sub"' : "") + "><th>" + r[0] + (r[1] ? '<span class="note">' + r[1] + "</span>" : "") + '</th><td class="num">' + r[2] + "</td></tr>";
      }).join("") + '<tr class="total"><th>Effective difference</th><td class="num">' + signed(x.gap) + "</td></tr></tbody></table>" +
      '<p class="nflg-result">That gap gives the <b>' + esc(h.short) + " " + p1(pH) + "</b> and the <b>" + esc(a.short) + " " + p1(1 - pH) + "</b>." +
        (Math.abs(x.gap) > 0.5 ? " " + esc(fav.short) + " are favoured by " + Math.abs(Math.round(x.gap)) + " points." : "") + "</p>" +
      '<p class="note">Chance = 1 ÷ (1 + 10<sup>−gap/400</sup>). Ratings use every regular-season result before ' + esc(day(raw.game_date)) + '. <a href="football-how#chance">How it works</a></p>');
  }

  function models(raw, g, h, a) {
    var ms = C.raw.model_settings || {}, parts = ["home field"];
    if (ms.margin_multiplier) parts.unshift("margin of victory");
    if (ms.rest_points_per_day) parts.push("rest");
    var rows = [["TaBet (current model)", "Ratings with " + parts.join(", ").replace(/, ([^,]*)$/, " and $1"), g.pH]];
    if (raw.baseline_p_home != null) rows.push(["Baseline Elo", "Win/loss only, home field", raw.baseline_p_home]);
    if (g.mkt != null) rows.push(["Betting market", "Moneyline, bookmaker margin removed", g.mkt]);
    var won = g.score && g.score[0] !== g.score[1] ? g.score[0] > g.score[1] : null;
    return section("Three forecasts for this game", '<table class="nflg-cmp"><thead><tr><th>Forecast</th><th class="num">' + esc(h.code) + '</th><th class="num">' + esc(a.code) + "</th>" + (won != null ? '<th class="num">Picked the winner</th>' : "") + "</tr></thead><tbody>" +
      rows.map(function (r) {
        var right = won != null ? ((r[2] >= 0.5) === won) : null;
        return "<tr><th>" + r[0] + '<span class="note">' + r[1] + '</span></th><td class="num">' + r100(r[2]) + '%</td><td class="num">' + r100(1 - r[2]) + "%</td>" +
          (right != null ? '<td class="num ' + (right ? "ok" : "no") + '">' + (right ? "✓ Yes" : "✗ No") + "</td>" : "") + "</tr>";
      }).join("") + "</tbody></table>", "Same game, same cutoff");
  }

  function logged(g, h) {
    var e = LOGGED[g.id];
    if (!e) {
      var body = g.score ? "This game was played before pregame logging started (7 Dec 2026), so its forecast is a replay: the model run on the results available before that day." :
        "Not saved yet. Each game’s forecast is saved once, in the 12 hours before kickoff, and never changed afterwards.";
      return section("Saved before kickoff", '<p class="note">' + body + "</p>");
    }
    var res = e.result ? "Final " + e.result.home_score + "–" + e.result.away_score + ((e.p_home >= 0.5) === (e.result.home_score > e.result.away_score) && e.result.home_score !== e.result.away_score ? " · ✓ called it" : e.result.home_score === e.result.away_score ? " · tie" : " · missed") : "Result not in yet";
    return section("Saved before kickoff", '<dl class="nflg-kv">' +
      "<dt>Saved at</dt><dd>" + esc(when(e.created_at)) + "</dd>" +
      "<dt>Kickoff</dt><dd>" + esc(when(e.kickoff_utc)) + "</dd>" +
      "<dt>Results used</dt><dd>Through " + esc(day(e.history_through)) + "</dd>" +
      "<dt>Saved chance</dt><dd>" + esc(h.code) + " " + p1(e.p_home) + "</dd>" +
      "<dt>Model</dt><dd>" + esc(e.model_version) + "</dd>" +
      "<dt>Outcome</dt><dd>" + esc(res) + "</dd></dl>" +
      '<p class="note">Saved to an append-only log in the repository; the line is never edited after kickoff.</p>', '<span class="nflg-pill">Logged</span>');
  }

  function qbs(raw, g, h, a) {
    var body;
    if (g.score) {
      if (!raw.home_qb && !raw.away_qb) return "";
      body = '<p>' + esc(h.short) + ": <b>" + esc(raw.home_qb || "–") + "</b> · " + esc(a.short) + ": <b>" + esc(raw.away_qb || "–") + "</b></p>" +
        (raw.qb_not_usual ? '<p class="nflg-flag">A team started someone other than its usual quarterback (the one with the most starts that season).</p>' : "");
    } else {
      var q = raw.qb || {}, odd = false;
      body = [["home", h], ["away", a]].map(function (s) {
        var x = q[s[0]] || {}, st = x.status || (!x.listed ? "unknown" : x.changed ? "not_usual" : "usual");
        if (st === "not_usual" || st === "usual_returns") odd = true;
        var status = st === "not_usual" ? '<span class="nflg-pill warn">Not the usual starter</span>' :
          st === "usual_returns" ? '<span class="nflg-pill ok">Usual starter back</span>' :
          st === "usual" ? '<span class="nflg-pill ok">Usual starter</span>' : '<span class="nflg-pill wait">Awaiting</span>';
        var usual = x.usual ? "Usual: " + esc(x.usual) + (x.usual_starts ? " (" + x.usual_starts + " of " + x.usual_games + " starts " + (x.usual_incl_last_season ? "since last season" : "this season") + ")" : "") : "";
        var lastGame = x.last ? "Last game: " + esc(x.last) + (x.new_season ? " (last season)" : "") : "No earlier start";
        var note = st === "usual" ? usual : [usual, lastGame].filter(Boolean).join(" · ");
        return '<div class="nflg-qb">' + badge(s[1], "sm") + "<div><b>" + esc(x.expected || "Not listed yet") + "</b>" +
          '<span class="note">' + (note || lastGame) + "</span></div>" + status + "</div>";
      }).join("") +
        (odd ? '<p class="nflg-flag">Team ratings don’t know who played quarterback. With a backup starting, the team is probably weaker than its rating; when the usual starter returns, the rating still carries the backup’s results, so the team may be underrated.</p>' : "");
    }
    return section("Quarterbacks", body + '<p class="note">For information only: quarterbacks don’t change the forecast yet. Expected starters come from nflverse about a week before kickoff.</p>');
  }

  function inputs(raw, g) {
    var x = raw.explain || {}, items = [];
    items.push(["Team ratings", true, "Built from every result before the game"]);
    items.push(["Rest days", x.home_rest !== undefined && !x.rest_missing, x.rest_missing ? "Missing: counted as no difference" : "From the schedule"]);
    if (!g.score) {
      var q = raw.qb || {}, listed = q.home && q.home.listed && q.away && q.away.listed;
      items.push(["Expected quarterbacks", listed ? true : null, listed ? "Listed by nflverse" : "Awaiting: listed about a week before"]);
      items.push(["Kickoff time", !!raw.kickoff_utc, raw.kickoff_utc ? esc(when(raw.kickoff_utc)) : "Not scheduled yet"]);
    }
    items.push(["Market odds", g.mkt != null ? true : g.score ? false : null, g.mkt != null ? "For comparison only" : g.score ? "None for this game" : "Not shown for upcoming games"]);
    return section("Inputs", '<ul class="nflg-inputs">' + items.map(function (i) {
      var cls = i[1] === true ? "ok" : i[1] === false ? "no" : "wait", mark = i[1] === true ? "✓" : i[1] === false ? "✗" : "…";
      return '<li><span class="m ' + cls + '">' + mark + "</span><b>" + i[0] + '</b><span class="note">' + i[2] + "</span></li>";
    }).join("") + "</ul>" + '<p class="note">Snapshot ' + esc(C.raw.as_of) + ", results through " + esc(C.raw.results_through) + ".</p>");
  }

  function render(g) {
    var raw = RAW[g.id] || {}, h = C.team(g.home), a = C.team(g.away), status = g.score ? "Final" : raw.kickoff_utc ? "Kickoff " + when(raw.kickoff_utc) : "Upcoming";
    var mid = g.score ? '<span class="score">' + g.score[0] + "–" + g.score[1] + "</span>" : '<span class="score">VS</span>';
    dlg.innerHTML = '<div class="nflg-in" style="--hc:' + h.bg + ";--ac:" + a.bg + '"><header class="nflg-top"><div class="row1"><h2 id="nflg-title">' + esc(a.short) + " at " + esc(h.short) + "</h2><span>" + esc(day(g.date)) + " · " + esc(status) +
      '</span><button class="nflg-close" type="button" aria-label="Close">✕</button></div>' +
      '<div class="teams3"><div class="side">' + badge(h, "lg") + '<div class="nm"><span class="team">' + esc(h.short) + '</span><span class="pct">' + r100(g.pH) + "%</span></div></div>" +
      '<div class="mid">' + mid + "</div>" +
      '<div class="side away"><div class="nm"><span class="team">' + esc(a.short) + '</span><span class="pct">' + r100(1 - g.pH) + "%</span></div>" + badge(a, "lg") + "</div></div></header>" +
      '<div class="nflg-body">' + why(raw, h, a, g.pH) + models(raw, g, h, a) + logged(g, h) + qbs(raw, g, h, a) + inputs(raw, g) + "</div></div>";
  }

  function open(g) {
    if (!C || !g) return;
    render(g);
    if (!dlg.open) dlg.showModal();
    dlg.scrollTop = 0;
    var b = dlg.querySelector(".nflg-close"); if (b) b.focus();
  }
  function init(ctx) {
    C = ctx;
    var d = ctx.raw || {};
    (d.upcoming || []).forEach(function (g) { RAW[g.game_id] = g; });
    (d.reports || []).forEach(function (r) { r.games.forEach(function (g) { RAW[g.game_id] = g; }); });
    ((d.prospective || {}).games || []).forEach(function (e) { LOGGED[e.game_id] = e; });
    dlg = document.createElement("dialog");
    dlg.className = "nflg";
    dlg.setAttribute("aria-labelledby", "nflg-title");
    document.body.appendChild(dlg);
    dlg.addEventListener("click", function (e) { if (e.target === dlg || e.target.closest(".nflg-close")) dlg.close(); });
  }
  window.TaBetNFLGame = { init: init, open: open, logged: function (id) { return LOGGED[id] || null; } };
})();
