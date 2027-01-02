/* NFL "How it works" page (football-how.html): fills in live numbers from data/football.json.
   The settings below must match Football/model.py; the worked example uses the data's own breakdown. */
(function () {
  "use strict";
  var START = 1500, HOME = 55, K = 20, REST_DAY = 25 / 7, REST_CAP = 7;
  var TEAM = window.TaBetUS.nfl;
  var LABEL = { baseline: "Plain Elo (win/loss only)", margin: "+ margin of victory", rest: "+ rest", margin_rest: "+ margin and rest", market: "Betting market" };
  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function chance(gap) { return 1 / (1 + Math.pow(10, -gap / 400)); }
  function pc(x) { return Math.round(x * 100) + "%"; }
  function pts(x) { return (Math.round(x * 10) / 10).toFixed(1); }
  function signed(x) { var r = Math.round(x); return (r > 0 ? "+" : r < 0 ? "−" : "") + Math.abs(r); }
  function signed3(x) { return (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(4); }
  function badge(t, size) { return '<span class="badge' + (size ? " " + size : "") + '" style="background:' + t.bg + ";color:" + t.fg + ";--ring:" + t.ring + '">' + esc(t.code) + "</span>"; }
  function day(d) { return new Date(d + "T12:00:00Z").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }); }
  function restPts(h, a) { return Math.max(-REST_CAP, Math.min(REST_CAP, h - a)) * REST_DAY; }
  function marginFactor(margin, winnerGap) { return Math.log(Math.max(margin, 1) + 1) * 2.2 / (0.001 * winnerGap + 2.2); }

  /* ---- tables computed from the formula, so they can't drift from it ---- */
  $("home55").textContent = pc(chance(HOME));
  $("rest-day").textContent = REST_DAY.toFixed(1);
  $("gaps").innerHTML = [
    [0, "A coin flip"], [HOME, "Two equal teams, home team favoured"], [100, "A clear favourite"],
    [200, "A big favourite"], [300, "A heavy favourite"], [400, "A huge mismatch"]
  ].map(function (r) { return "<tr><td>" + r[0] + ' points</td><td class="num">' + pc(chance(r[0])) + "</td><td>" + r[1] + "</td></tr>"; }).join("");
  $("moves").innerHTML = [3, 7, 14, 28].map(function (m) {
    var f = marginFactor(m, 0);
    return "<tr><td>" + m + ' points</td><td class="num">' + f.toFixed(2) + '</td><td class="num">' + pts(K * f * 0.5) + " points</td></tr>";
  }).join("");

  function upgrades(cmp) {
    if (!cmp || !cmp.periods || !cmp.decision) { $("upg").innerHTML = '<tr><td colspan="5" class="empty">The comparison isn’t in this snapshot.</td></tr>'; $("upg-verdict").hidden = true; return; }
    var P = cmp.periods, keys = ["baseline", "margin", "rest", "margin_rest", "market"], hold = P.holdout;
    $("upg").innerHTML = keys.map(function (k) {
      var cells = ["development", "holdout", "live"].map(function (p) { var s = P[p] && P[p].scores[k]; return '<td class="num">' + (s ? s.log_loss.toFixed(4) : "–") + "</td>"; }).join("");
      var verdict = "";
      if (k === "baseline") verdict = '<td class="noo">The starting point</td>';
      else if (k === "market") verdict = '<td class="noo">Not a model: for comparison</td>';
      else {
        var ci = hold.vs_baseline_log_loss_95[k], better = hold.scores[k].log_loss < hold.scores.baseline.log_loss, sure = ci[1] < 0;
        verdict = '<td class="' + (sure ? "yes" : "noo") + '">' + (sure ? "Yes, clearly" : better ? "Slightly, but within noise" : "No") +
          '<span class="note">Difference ' + signed3(hold.scores[k].log_loss - hold.scores.baseline.log_loss) + ", 95% range " + signed3(ci[0]) + " to " + signed3(ci[1]) + "</span></td>";
      }
      var chosen = cmp.decision.site_variant === k;
      return "<tr><td><b>" + esc(LABEL[k] || k) + "</b>" + (chosen ? ' <span class="tag won">On the site</span>' : "") + "</td>" + cells + verdict + "</tr>";
    }).join("");
    var d = cmp.decision, s = hold.scores;
    $("upg-note").innerHTML = "Each number is the <b>log loss</b> on " + P.development.games + " development, " + hold.games + " holdout and " + (P.live ? P.live.games : 0) +
      " games this season: the average penalty for the chance given to what actually happened. Lower is better, and confident misses cost the most. The 95% range comes from re-drawing whole weeks of games 2,000 times; if it is entirely below zero, the upgrade beat the plain model by more than luck.";
    $("upg-verdict").innerHTML = "<p><b>Result.</b> " + esc(LABEL[d.candidate]) + " was best on the development seasons, and " +
      (d.holdout_passes ? "it also beat the plain model on the holdout (log loss " + s[d.candidate].log_loss.toFixed(4) + " against " + s.baseline.log_loss.toFixed(4) + "; Brier " + s[d.candidate].brier.toFixed(4) + " against " + s.baseline.brier.toFixed(4) + "), so it is the model on this site. Almost all of the gain comes from the margin of victory; rest adds a little." :
        "it did not beat the plain model on the holdout, so the site keeps the plain model.") +
      "</p><p>The betting market is still ahead (" + s.market.log_loss.toFixed(4) + " on the holdout). It knows about injuries, quarterbacks and news that this model doesn’t.</p>";
    var q = cmp.qb_not_usual_2020_on;
    if (q) $("qbt").innerHTML = [["not_usual_qb", "A team started someone other than its usual quarterback"], ["usual_qb", "Both teams started their usual quarterback"]].map(function (r) {
      var x = q[r[0]], ours = x.scores[d.site_variant] || x.scores.baseline;
      return "<tr><td>" + r[1] + '</td><td class="num">' + x.games + '</td><td class="num">' + ours.log_loss.toFixed(3) + '</td><td class="num">' + x.scores.market.log_loss.toFixed(3) + '</td><td class="num">' + (ours.log_loss - x.scores.market.log_loss).toFixed(3) + "</td></tr>";
    }).join("");
  }

  function saved(p) {
    p = p || { logged: 0, scored: 0, games: [] };
    var stats = [[p.logged, "forecasts saved before kickoff"], [p.scored, "with a result so far"]];
    if (p.scored) { stats.push([pc(p.accuracy), "picked the winner"]); stats.push([p.log_loss.toFixed(3), "log loss"]); }
    $("saved-stats").innerHTML = stats.map(function (s) { return '<div class="stat"><b>' + esc(s[0]) + "</b><span>" + esc(s[1]) + "</span></div>"; }).join("");
    $("saved-note").innerHTML = (p.scored < 100 ? "Too few games yet to judge: a fair verdict needs a season or more. " : "") +
      'Every saved forecast is marked “Saved before kickoff” on the <a href="football-matches">Matches</a> page; click one to see when it was saved and what it used.';
  }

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

    /* the worked example: the next upcoming game, from the data's own breakdown */
    var next = (d.upcoming || []).filter(function (g) { return g.game_date >= new Date().toISOString().slice(0, 10) && g.explain; })
      .sort(function (a, b) { return a.game_date < b.game_date ? -1 : a.game_date > b.game_date ? 1 : String(a.kickoff_utc) < String(b.kickoff_utc) ? -1 : 1; })[0];
    if (next) {
      var h = TEAM(next.home_team), a = TEAM(next.away_team), x = next.explain, p = next.outcome_probabilities.home, fav = x.gap >= 0 ? h : a;
      var rest = x.home_rest != null && x.away_rest != null ? (Math.round(x.rest) ? " " + (x.rest > 0 ? "<b>+ " : "<b>− ") + Math.abs(x.rest).toFixed(1) + "</b> rest (" + x.home_rest + " days v " + x.away_rest + ")" : " + 0 rest (both " + x.home_rest + " days)") : "";
      $("example").innerHTML = "<p>Next up: the " + esc(a.short) + " at the " + esc(h.short) + " on " + esc(day(next.game_date)) + ".</p>" +
        '<div class="eq">' + esc(h.short) + " " + Math.round(x.home_rating) + (x.home_field ? " <b>+ " + HOME + "</b> home" : " (neutral site)") + rest + " − " + esc(a.short) + " " + Math.round(x.away_rating) +
        " = a gap of <b>" + signed(x.gap) + "</b> points<br>So the " + esc(fav.short) + " are <b>" + pc(x.gap >= 0 ? p : 1 - p) + "</b> to win, the chance shown on the forecasts page. (The plain model, without margin and rest, says " + pc(x.gap >= 0 ? next.baseline_p_home : 1 - next.baseline_p_home) + ".)</div>";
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

    upgrades(d.comparison);
    saved(d.prospective);

    /* calculator */
    var codes = ratings.map(function (r) { return r.team; }).sort(function (x, y) { return TEAM(x).short < TEAM(y).short ? -1 : 1; });
    if (!codes.length) { $("c-out").innerHTML = '<p class="empty" style="color:var(--dark-muted)">Ratings aren’t in this snapshot yet.</p>'; return; }
    var opts = codes.map(function (c) { return '<option value="' + esc(c) + '">' + esc(TEAM(c).short + " (" + Math.round(R[c]) + ")") + "</option>"; }).join("");
    var restOpts = [[4, "4 days (Thursday game)"], [6, "6 days"], [7, "7 days (normal week)"], [10, "10 days"], [14, "14 days (after a bye)"]]
      .map(function (r) { return '<option value="' + r[0] + '">' + r[1] + "</option>"; }).join("");
    $("c-home").innerHTML = opts; $("c-away").innerHTML = opts;
    $("c-hrest").innerHTML = restOpts; $("c-arest").innerHTML = restOpts;
    $("c-home").value = next ? next.home_team : ratings[0].team;
    $("c-away").value = next ? next.away_team : ratings[1].team;
    $("c-hrest").value = "7"; $("c-arest").value = "7";
    function calc() {
      var hc = $("c-home").value, ac = $("c-away").value, neutral = $("c-neutral").checked;
      if (hc === ac) { $("c-out").innerHTML = '<p style="margin:0;color:var(--dark-muted)">Pick two different teams.</p>'; return; }
      var hr = Number($("c-hrest").value), ar = Number($("c-arest").value);
      var h = TEAM(hc), a = TEAM(ac), cols = window.TaBetTeams.barColours(h, a, true), bonus = neutral ? 0 : HOME, rp = restPts(hr, ar), gap = R[hc] + bonus + rp - R[ac], p = chance(gap);
      var winH = K * marginFactor(7, gap) * (1 - p), winA = K * marginFactor(7, -gap) * p;
      $("c-out").innerHTML = '<div class="rowx"><div class="side">' + badge(h) + '<div><span class="nm">' + esc(h.short) + '</span><span class="pc">' + pc(p) + "</span></div></div>" +
        '<span class="vs">VS</span><div class="side away"><div><span class="nm">' + esc(a.short) + '</span><span class="pc">' + pc(1 - p) + "</span></div>" + badge(a) + "</div></div>" +
        '<div class="pbar" aria-hidden="true"><span style="width:' + p * 100 + "%;background:" + cols[0] + '"></span><span style="width:' + (1 - p) * 100 + "%;background:" + cols[1] + '"></span></div>' +
        "<ol><li>Ratings: " + esc(h.short) + " <b>" + Math.round(R[hc]) + "</b>, " + esc(a.short) + " <b>" + Math.round(R[ac]) + "</b> (difference <b>" + signed(R[hc] - R[ac]) + "</b>).</li>" +
        "<li>" + (neutral ? "Neutral site, so no home points." : esc(h.short) + " are at home: <b>+" + HOME + "</b>.") + "</li>" +
        "<li>Rest: " + hr + " days against " + ar + ": <b>" + (rp ? (rp > 0 ? "+" : "−") + Math.abs(rp).toFixed(1) : "0") + "</b>.</li>" +
        "<li>Effective difference: <b>" + signed(gap) + "</b>, so the " + esc(h.short) + " have a <b>" + pc(p) + "</b> chance and the " + esc(a.short) + " <b>" + pc(1 - p) + "</b>.</li>" +
        "<li>If the " + esc(h.short) + " win by 7, they take <b>" + pts(winH) + "</b> points from the " + esc(a.short) + ". If the " + esc(a.short) + " win by 7, they take <b>" + pts(winA) + "</b>.</li></ol>";
    }
    ["c-home", "c-away", "c-neutral", "c-hrest", "c-arest"].forEach(function (id) { $(id).addEventListener("change", calc); });
    calc();
  }

  fetch("data/football.json", { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(load).catch(function () {
    ["example", "table", "seasons", "upg"].forEach(function (id) { var el = $(id); if (el) el.innerHTML = el.tagName === "TBODY" ? '<tr><td colspan="6" class="empty">The NFL data couldn’t load. Try refreshing.</td></tr>' : '<p class="empty">The NFL data couldn’t load. Try refreshing.</p>'; });
    $("f-through").textContent = "Unavailable";
  });
})();
