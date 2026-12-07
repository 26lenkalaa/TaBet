/* NFL "How it works" page (football-how.html): fills in live numbers from data/football.json.
   The settings below must match Football/model.py. */
(function () {
  "use strict";
  var START = 1500, HOME = 55, K = 20;
  var TEAM = window.TaBetUS.nfl;
  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function chance(gap) { return 1 / (1 + Math.pow(10, -gap / 400)); }
  function pc(x) { return Math.round(x * 100) + "%"; }
  function pts(x) { return (Math.round(x * 10) / 10).toFixed(1); }
  function signed(x) { var r = Math.round(x); return (r > 0 ? "+" : r < 0 ? "−" : "") + Math.abs(r); }
  function badge(t, size) { return '<span class="badge' + (size ? " " + size : "") + '" style="background:' + t.bg + ";color:" + t.fg + ";--ring:" + t.ring + '">' + esc(t.code) + "</span>"; }
  function day(d) { return new Date(d + "T12:00:00Z").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }); }

  /* ---- static tables, computed from the formula so they can't drift from it ---- */
  $("home55").textContent = pc(chance(HOME));
  $("gaps").innerHTML = [
    [0, "A coin flip"], [HOME, "Two equal teams, home team favoured"], [100, "A clear favourite"],
    [200, "A big favourite"], [300, "A heavy favourite"], [400, "A huge mismatch"]
  ].map(function (r) { return "<tr><td>" + r[0] + ' points</td><td class="num">' + pc(chance(r[0])) + "</td><td>" + r[1] + "</td></tr>"; }).join("");
  $("moves").innerHTML = [[0.5, true, "Evenly matched"], [0.75, true, "75% favourite"], [0.75, false, "75% favourite"], [0.9, false, "90% favourite"]].map(function (r) {
    var gain = r[1] ? K * (1 - r[0]) : K * r[0];
    return "<tr><td>" + r[2] + "</td><td>" + (r[0] === 0.5 ? "Either team wins" : r[1] ? "The favourite wins" : "The underdog wins (an upset)") + '</td><td class="num">' + pts(gain) + " points</td></tr>";
  }).join("");

  function load(d) {
    var R = {}, ratings = d.ratings || [];
    ratings.forEach(function (r) { R[r.team] = r.rating; });
    $("f-through").textContent = d.results_through ? "Results through " + day(d.results_through) : "Snapshot " + d.as_of;

    if (ratings.length) {
      var top = ratings[0], low = ratings[ratings.length - 1];
      $("s1").textContent = "An average team is 1500. Right now the " + TEAM(top.team).short + " lead at " + Math.round(top.rating) + " and the " + TEAM(low.team).short + " are last at " + Math.round(low.rating) + ".";
      $("ratings-sub").textContent = "All " + ratings.length + " teams, best first, after results through " + (d.results_through ? day(d.results_through) : d.as_of) + ".";
      var span = Math.max.apply(null, ratings.map(function (r) { return Math.abs(r.rating - START); })) || 1;
      $("table").innerHTML = ratings.map(function (r, i) {
        var t = TEAM(r.team), off = r.rating - START, w = Math.abs(off) / span * 50;
        return '<tr><td class="num">' + (i + 1) + '</td><td><span class="tm">' + badge(t, "xs") + esc(t.short) + '</span></td><td class="num">' + Math.round(r.rating) + "</td>" +
          '<td><div class="dev" aria-label="' + signed(off) + ' points"><span style="' + (off >= 0 ? "left:50%" : "right:50%") + ";width:" + w + "%;background:" + (off >= 0 ? "#2EA062" : "#D9534F") + '"></span></div></td>' +
          '<td class="num">' + pc(chance(off)) + "</td></tr>";
      }).join("");
    } else {
      $("table").innerHTML = '<tr><td colspan="5" class="empty">Ratings aren’t in this snapshot yet.</td></tr>';
    }

    /* the worked example: the next upcoming game, rebuilt from the ratings */
    var next = (d.upcoming || []).filter(function (g) { return g.game_date >= new Date().toISOString().slice(0, 10) && R[g.home_team] != null && R[g.away_team] != null; })
      .sort(function (a, b) { return a.game_date < b.game_date ? -1 : 1; })[0];
    if (next) {
      var h = TEAM(next.home_team), a = TEAM(next.away_team), rh = R[next.home_team], ra = R[next.away_team], bonus = next.neutral ? 0 : HOME, gap = rh + bonus - ra, p = chance(gap);
      var fav = gap >= 0 ? h : a;
      $("example").innerHTML = "<p>Next up: the " + esc(a.short) + " at the " + esc(h.short) + " on " + esc(day(next.game_date)) + ".</p>" +
        '<div class="eq">' + esc(h.short) + " " + Math.round(rh) + (bonus ? " <b>+ " + HOME + "</b> home" : " (neutral site)") + " − " + esc(a.short) + " " + Math.round(ra) + " = a gap of <b>" + signed(gap) + "</b> points<br>" +
        "So the " + esc(fav.short) + " are <b>" + pc(gap >= 0 ? p : 1 - p) + "</b> to win, which is the chance shown on the forecasts page.</div>";
    } else {
      $("example").innerHTML = '<p class="empty">No upcoming games in this snapshot.</p>';
    }

    /* track record per season, and calibration across all of them */
    var bands = [[0.5, 0.6], [0.6, 0.7], [0.7, 0.8], [0.8, 1.01]].map(function (b) { return { lo: b[0], hi: b[1], n: 0, won: 0, sum: 0 }; });
    var rows = (d.reports || []).map(function (rep) {
      var s = rep.summary;
      rep.games.forEach(function (g) {
        if (g.status !== "scored" && g.status !== "missing_odds") return;
        var favP = Math.max(g.p_home, 1 - g.p_home), favWon = (g.p_home >= 0.5) === (g.home_score > g.away_score);
        bands.forEach(function (b) { if (favP >= b.lo && favP < b.hi) { b.n++; b.won += favWon ? 1 : 0; b.sum += favP; } });
      });
      if (!s.scored_games) return "";
      var better = s.elo_brier < s.market_brier;
      return "<tr><td>" + esc(s.season) + ((d.upcoming || []).some(function (g) { return g.season === s.season; }) ? '<span class="note">Season in progress</span>' : "") + '</td><td class="num">' + s.scored_games +
        '</td><td class="num">' + pc(s.elo_accuracy) + '</td><td class="num">' + pc(s.market_accuracy) +
        '</td><td class="num' + (better ? " best" : "") + '">' + s.elo_brier.toFixed(3) + '</td><td class="num' + (better ? "" : " best") + '">' + s.market_brier.toFixed(3) + "</td></tr>";
    });
    $("seasons").innerHTML = rows.join("") || '<tr><td colspan="6" class="empty">No completed seasons in this snapshot.</td></tr>';
    $("calib").innerHTML = bands.filter(function (b) { return b.n; }).map(function (b) {
      return "<tr><td>" + Math.round(b.lo * 100) + "–" + (b.hi > 1 ? "100" : Math.round(b.hi * 100)) + '%<span class="note">On average we said ' + pc(b.sum / b.n) + '</span></td><td class="num">' + b.n + '</td><td class="num">' + pc(b.won / b.n) + "</td></tr>";
    }).join("");
    var seasons = (d.reports || []).map(function (r) { return r.summary.season; }).sort();
    if (seasons.length) $("calib-note").textContent = "All regular-season games from " + seasons[0] + " to " + seasons[seasons.length - 1] + " in this snapshot, ties left out. If the forecasts are honest, the two percentages in each row should be close.";

    /* calculator */
    var codes = ratings.map(function (r) { return r.team; }).sort(function (x, y) { return TEAM(x).short < TEAM(y).short ? -1 : 1; });
    if (!codes.length) { $("c-out").innerHTML = '<p class="empty" style="color:var(--dark-muted)">Ratings aren’t in this snapshot yet.</p>'; return; }
    var opts = codes.map(function (c) { return '<option value="' + esc(c) + '">' + esc(TEAM(c).short + " (" + Math.round(R[c]) + ")") + "</option>"; }).join("");
    $("c-home").innerHTML = opts; $("c-away").innerHTML = opts;
    $("c-home").value = next ? next.home_team : ratings[0].team;
    $("c-away").value = next ? next.away_team : ratings[1].team;
    function calc() {
      var hc = $("c-home").value, ac = $("c-away").value, neutral = $("c-neutral").checked;
      if (hc === ac) { $("c-out").innerHTML = '<p style="margin:0;color:var(--dark-muted)">Pick two different teams.</p>'; return; }
      var h = TEAM(hc), a = TEAM(ac), cols = window.TaBetTeams.barColours(h, a, true), bonus = neutral ? 0 : HOME, gap = R[hc] + bonus - R[ac], p = chance(gap);
      $("c-out").innerHTML = '<div class="rowx"><div class="side">' + badge(h) + '<div><span class="nm">' + esc(h.short) + '</span><span class="pc">' + pc(p) + "</span></div></div>" +
        '<span class="vs">VS</span><div class="side away"><div><span class="nm">' + esc(a.short) + '</span><span class="pc">' + pc(1 - p) + "</span></div>" + badge(a) + "</div></div>" +
        '<div class="pbar" aria-hidden="true"><span style="width:' + p * 100 + "%;background:" + cols[0] + '"></span><span style="width:' + (1 - p) * 100 + "%;background:" + cols[1] + '"></span></div>' +
        "<ol><li>Ratings: " + esc(h.short) + " <b>" + Math.round(R[hc]) + "</b>, " + esc(a.short) + " <b>" + Math.round(R[ac]) + "</b>.</li>" +
        "<li>" + (neutral ? "Neutral site, so no home points." : esc(h.short) + " are at home: <b>+" + HOME + "</b>.") + " Gap: <b>" + signed(gap) + "</b> points.</li>" +
        "<li>That gap gives the " + esc(h.short) + " a <b>" + pc(p) + "</b> chance and the " + esc(a.short) + " <b>" + pc(1 - p) + "</b>.</li>" +
        "<li>If the " + esc(h.short) + " win, they take <b>" + pts(K * (1 - p)) + "</b> points from the " + esc(a.short) + ". If the " + esc(a.short) + " win, they take <b>" + pts(K * p) + "</b>.</li></ol>";
    }
    ["c-home", "c-away", "c-neutral"].forEach(function (id) { $(id).addEventListener("change", calc); });
    calc();
  }

  fetch("data/football.json", { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(load).catch(function () {
    ["example", "table", "seasons"].forEach(function (id) { var el = $(id); if (el) el.innerHTML = el.tagName === "TBODY" ? '<tr><td colspan="6" class="empty">The NFL data couldn’t load. Try refreshing.</td></tr>' : '<p class="empty">The NFL data couldn’t load. Try refreshing.</p>'; });
    $("f-through").textContent = "Unavailable";
  });
})();
