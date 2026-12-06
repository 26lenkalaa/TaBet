/* NBA page only: the "Next up" card, in the soccer page's style, on the court. It steps through the games
   of the next DAYS days (US Eastern) that haven't tipped off: by itself every ROTATE_MS (a bar along the
   card's bottom fills up meanwhile; a pointer over it, keyboard focus in it, a hidden tab or the pause
   button hold it),
   or with the arrows, the arrow keys or a swipe. Shows a countdown to tip-off when the data has the time,
   and a "your call" pick judged against our forecast. us-sports.js calls init() with the upcoming games. */
(function () {
  "use strict";
  var DAYS = 3, ROTATE_MS = 9000;
  var H = null, el = null, all = [], items = [], at = 0, paused = false, calls = {}, timerEl = null, tipAt = 0;
  var elapsed = 0, last = 0, hovering = false;   /* time the shown game has been on screen while rotating */
  var reduce = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function r100(x) { return Math.round(x * 100); }
  function two(n) { return (n < 10 ? "0" : "") + n; }
  function addDays(d, n) { var t = new Date(d + "T12:00:00Z"); t.setUTCDate(t.getUTCDate() + n); return t.toISOString().slice(0, 10); }
  function tipMs(g) { return g.tip ? Date.parse(g.tip) : NaN; }
  function started(g) { var t = tipMs(g); return isFinite(t) && t <= Date.now(); }
  function tipText(g) {
    var t = tipMs(g);
    if (!isFinite(t)) return "";
    return new Date(t).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit", timeZone: "America/New_York" }).toLowerCase() + " ET";
  }

  /* the games to step through: the next DAYS days, not tipped off yet, in tip-off order */
  function choose() {
    var first = H.today(), end = addDays(first, DAYS);
    return all.filter(function (g) { return g.date >= first && g.date < end && !started(g); })
      .sort(function (x, y) {
        var a = x.date + (x.tip || "~"), b = y.date + (y.tip || "~");
        return a < b ? -1 : a > b ? 1 : 0;
      });
  }

  /* move d games on (0: stay), keeping the shown game when the list changes underneath it */
  function step(d, manual) {
    var shown = items[at];
    items = choose();
    if (!items.length) { at = 0; render(manual); return; }
    var k = -1;
    for (var i = 0; shown && i < items.length; i++) if (items[i].id === shown.id) k = i;
    at = k < 0 ? 0 : (k + d + items.length) % items.length;
    render(manual);
  }
  function setPaused(p) {
    paused = p;
    el.classList.toggle("nx-paused", paused);
    var b = el.querySelector(".nx-pause");
    if (b) {
      b.setAttribute("aria-label", paused ? "Resume rotating the games" : "Pause rotating the games");
      b.setAttribute("aria-pressed", paused ? "true" : "false");
      b.innerHTML = icon(paused ? "play" : "pause");
    }
  }
  function icon(kind) {
    var path = { prev: "M15 6l-6 6 6 6", next: "M9 6l6 6-6 6" }[kind];
    if (path) return '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' + path + '"/></svg>';
    return kind === "play" ? '<svg width="14" height="14" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4l13 8-13 8z" fill="currentColor"/></svg>' :
      '<svg width="14" height="14" viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="4" width="5" height="16" rx="1" fill="currentColor"/><rect x="14" y="4" width="5" height="16" rx="1" fill="currentColor"/></svg>';
  }

  /* rotate only while the card is left alone: not paused, tab visible, no pointer over it, no keyboard focus in it */
  function rotating() {
    if (items.length < 2 || paused || hovering || document.hidden) return false;
    try { if (el.querySelector(":focus-visible")) return false; } catch (e) { /* older browsers: no :focus-visible */ }
    return true;
  }
  function advance() {
    var now = Date.now(), dt = last ? Math.min(now - last, 1000) : 0;
    last = now;
    if (!el || !rotating()) return;
    elapsed += dt;
    if (elapsed >= ROTATE_MS) { step(1, false); return; }
    var bar = el.querySelector(".nx-prog span");
    if (bar) bar.style.transform = "scaleX(" + (elapsed / ROTATE_MS).toFixed(4) + ")";
  }

  function tick() {
    if (!el || !items.length) return;
    if (started(items[at])) { step(0, false); return; }   /* tipped off: on to the next game */
    if (!timerEl) return;
    var left = Math.max(0, tipAt - Date.now());
    var v = [Math.floor(left / 86400000), Math.floor(left / 3600000) % 24, Math.floor(left / 60000) % 60, Math.floor(left / 1000) % 60];
    var boxes = timerEl.querySelectorAll(".v");
    for (var i = 0; i < 4; i++) boxes[i].textContent = two(v[i]);
  }

  function verdictText(g, i, h, a) {
    var p = i === 0 ? g.pH : 1 - g.pH, mk = g.mkt == null ? null : i === 0 ? g.mkt : 1 - g.mkt;
    return "You picked the " + (i === 0 ? h.short : a.short) + ". TaBet gives them " + r100(p) + "%" +
      (mk != null ? ", the market " + r100(mk) + "%" : "") + ". " +
      (p >= 0.5 ? "You’re with the favorite." : p < 0.3 ? "A bold call: you’re backing an upset." : "A reasonable shout.");
  }

  function render(manual) {
    timerEl = null; elapsed = 0;
    if (!items.length) {
      el.innerHTML = '<div class="empty">No NBA games in the next ' + DAYS + " days." + (all.length ? " Later games are in the list below." : "") + "</div>";
      return;
    }
    var g = items[at], n = items.length, h = H.team(g.home), a = H.team(g.away), pA = 1 - g.pH;
    var cols = window.TaBetTeams.barColours(h, a, true), tip = tipText(g);
    var bar = function (p, extra) {
      return '<div class="pbar big ' + extra + '" aria-hidden="true"><span style="width:' + p * 100 + "%;background:" + cols[0] + '"></span><span style="width:' + (1 - p) * 100 + "%;background:" + cols[1] + '"></span></div>';
    };
    var note = [];
    if (g.rest) note.push("Rest: " + h.short + " " + H.rest(g.rest[0]) + ", " + a.short + " " + H.rest(g.rest[1]) + ".");
    if (g.ou) note.push("Total points: we pick the " + (g.ou === "over" ? "over" : "under") + ".");
    var out = g.raw && g.raw.out ? (g.raw.out.home || []).length + (g.raw.out.away || []).length : 0;
    note.push(out ? "Adjusted for the " + out + " player" + (out === 1 ? "" : "s") + " on the injury report." : "Ratings for offense, defense and pace, adjusted for rest and travel.");
    var centre = g.pred ? '<span>Predicted score</span><span class="score">' + g.pred[0] + "–" + g.pred[1] + "</span><span>" +
      (g.margin != null ? esc((g.margin >= 0 ? h.short : a.short) + " by " + Math.abs(g.margin).toFixed(1)) : "") + "</span>" : "";
    var nav = n > 1;
    el.innerHTML =
      '<div class="kicker"><span class="dot" aria-hidden="true"></span><span class="px">' + (at === 0 ? "NEXT UP" : "COMING UP") + '</span><span class="sub">NBA, next ' + DAYS + " days</span>" +
        (nav ? '<span class="count"' + (manual ? ' aria-live="polite"' : "") + ">Game " + (at + 1) + " of " + n + "</span>" +
          '<button class="nx-pause" type="button"></button>' : "") + "</div>" +
      '<div class="surface nba nx' + (nav ? " nav" : "") + '">' + H.court(h, a) +
        (reduce ? "" : '<span class="nx-roll" aria-hidden="true"><svg width="20" height="18" viewBox="0 0 10 9" shape-rendering="crispEdges"><rect x="3" y="0" width="4" height="1" fill="#E2732B"/><rect x="1" y="1" width="3" height="1" fill="#E2732B"/><rect x="4" y="1" width="1" height="1" fill="#3A1A08"/><rect x="5" y="1" width="4" height="1" fill="#E2732B"/><rect x="1" y="2" width="1" height="1" fill="#E2732B"/><rect x="2" y="2" width="1" height="1" fill="#3A1A08"/><rect x="3" y="2" width="2" height="1" fill="#E2732B"/><rect x="5" y="2" width="1" height="1" fill="#3A1A08"/><rect x="6" y="2" width="2" height="1" fill="#E2732B"/><rect x="8" y="2" width="1" height="1" fill="#3A1A08"/><rect x="0" y="3" width="2" height="1" fill="#E2732B"/><rect x="2" y="3" width="1" height="1" fill="#3A1A08"/><rect x="3" y="3" width="2" height="1" fill="#E2732B"/><rect x="5" y="3" width="1" height="1" fill="#3A1A08"/><rect x="6" y="3" width="2" height="1" fill="#E2732B"/><rect x="8" y="3" width="1" height="1" fill="#3A1A08"/><rect x="9" y="3" width="1" height="1" fill="#E2732B"/><rect x="0" y="4" width="10" height="1" fill="#3A1A08"/><rect x="0" y="5" width="2" height="1" fill="#E2732B"/><rect x="2" y="5" width="1" height="1" fill="#3A1A08"/><rect x="3" y="5" width="2" height="1" fill="#E2732B"/><rect x="5" y="5" width="1" height="1" fill="#3A1A08"/><rect x="6" y="5" width="2" height="1" fill="#E2732B"/><rect x="8" y="5" width="1" height="1" fill="#3A1A08"/><rect x="9" y="5" width="1" height="1" fill="#E2732B"/><rect x="1" y="6" width="1" height="1" fill="#E2732B"/><rect x="2" y="6" width="1" height="1" fill="#3A1A08"/><rect x="3" y="6" width="2" height="1" fill="#E2732B"/><rect x="5" y="6" width="1" height="1" fill="#3A1A08"/><rect x="6" y="6" width="2" height="1" fill="#E2732B"/><rect x="8" y="6" width="1" height="1" fill="#3A1A08"/><rect x="1" y="7" width="4" height="1" fill="#E2732B"/><rect x="5" y="7" width="1" height="1" fill="#3A1A08"/><rect x="6" y="7" width="3" height="1" fill="#E2732B"/><rect x="3" y="8" width="4" height="1" fill="#E2732B"/></svg></span>') +
        (nav ? '<button class="navbtn prev" type="button" data-d="-1" aria-label="Previous game">' + icon("prev") + '</button><button class="navbtn next" type="button" data-d="1" aria-label="Next game">' + icon("next") + "</button>" : "") +
        '<div class="feat">' +
          '<div class="row1"><h2 id="next-title">' + esc(H.day(g.date)) + (tip ? ", " + esc(tip) : "") + "</h2>" +
            (tip ? '<div class="nx-timer" role="timer" aria-label="Time until tip-off"><span class="lbl">Tip-off in</span>' +
              ["DAYS", "HRS", "MIN", "SEC"].map(function (u) { return '<span class="box"><span class="v">00</span><span class="u">' + u + "</span></span>"; }).join("") + "</div>" :
              "<span>" + (g.date === H.today() ? 'Tip-off <b class="px gold">TODAY</b>' : "") + "</span>") + "</div>" +
          '<div class="teams3"><div class="side">' + H.badge(h, "lg") + '<div class="nm"><span class="team">' + esc(h.short) + '</span><span class="pct">' + r100(g.pH) + "%</span></div></div>" +
            '<div class="mid">' + centre + "</div>" +
            '<div class="side away"><div class="nm"><span class="team">' + esc(a.short) + '</span><span class="pct">' + r100(pA) + "%</span></div>" + H.badge(a, "lg") + "</div></div>" +
          '<div class="nx-cmp">' +
            '<div class="r"><span class="who">TaBet</span>' + bar(g.pH, "nx-grow") + '<span class="nums">' + r100(g.pH) + " / " + r100(pA) + "</span></div>" +
            (g.mkt != null ? '<div class="r"><span class="who">Market</span>' + bar(g.mkt, "nx-mkt nx-grow") + '<span class="nums">' + r100(g.mkt) + " / " + r100(1 - g.mkt) + "</span></div>" : "") +
          "</div>" +
          '<div class="nx-call"><div class="row1"><span class="px">YOUR CALL</span><span>Who do you think wins?</span></div>' +
            '<div class="nx-picks" role="group" aria-label="Your prediction">' +
              [[0, h.short], [1, a.short]].map(function (c) { return '<button class="nx-pick" type="button" aria-pressed="false" data-i="' + c[0] + '">' + esc(c[1]) + "</button>"; }).join("") +
            '</div><p class="nx-verdict" aria-live="polite" hidden></p></div>' +
          '<div class="nx-foot"><p>' + esc(note.join(" ")) + "</p>" +
            (H.panel ? '<button class="nx-go" type="button">See game details <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></button>' : "") + "</div>" +
          (nav ? '<span class="nx-prog" aria-hidden="true"><span></span></span>' : "") +
        "</div></div>";
    setPaused(paused);
    if (tip) { timerEl = el.querySelector(".nx-timer"); tipAt = tipMs(g); tick(); }

    var go = el.querySelector(".nx-go");
    if (go) go.addEventListener("click", function () { H.panel.open(g); });

    var verdict = el.querySelector(".nx-verdict"), picks = el.querySelectorAll(".nx-pick");
    function show(i, pop) {
      Array.prototype.forEach.call(picks, function (o) { o.setAttribute("aria-pressed", String(+o.getAttribute("data-i") === i)); });
      if (i == null) { verdict.hidden = true; return; }
      verdict.textContent = verdictText(g, i, h, a);
      verdict.hidden = false;
      if (pop) { verdict.style.animation = "none"; void verdict.offsetWidth; verdict.style.animation = ""; }   /* replay the pop */
    }
    if (calls[g.id] != null) show(calls[g.id], false);
    else verdict.style.animation = "none";
    Array.prototype.forEach.call(picks, function (b) {
      b.addEventListener("click", function () {
        var i = +b.getAttribute("data-i");
        calls[g.id] = calls[g.id] === i ? null : i;
        show(calls[g.id], true);
        if (calls[g.id] != null) setPaused(true);   /* stay on the game they just called */
      });
    });
  }

  function init(opts) {
    H = opts; el = opts.el; all = opts.games || [];
    paused = reduce;   /* no moving content for visitors who ask for reduced motion; the play button starts it */
    el.addEventListener("click", function (e) {
      var b = e.target.closest(".navbtn");
      if (b) { step(+b.getAttribute("data-d"), true); var f = el.querySelector('.navbtn[data-d="' + b.getAttribute("data-d") + '"]'); if (f) f.focus({ preventScroll: true }); return; }
      if (e.target.closest(".nx-pause")) { setPaused(!paused); var p = el.querySelector(".nx-pause"); if (p) p.focus({ preventScroll: true }); }
    });
    el.addEventListener("keydown", function (e) {
      if (e.target.closest("input, select, textarea")) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); step(-1, true); var l = el.querySelector(".navbtn.prev"); if (l) l.focus({ preventScroll: true }); }
      else if (e.key === "ArrowRight") { e.preventDefault(); step(1, true); var r = el.querySelector(".navbtn.next"); if (r) r.focus({ preventScroll: true }); }
    });
    var x0 = null, y0 = null;
    el.addEventListener("touchstart", function (e) { x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; }, { passive: true });
    el.addEventListener("touchend", function (e) {
      if (x0 == null) return;
      var dx = e.changedTouches[0].clientX - x0, dy = e.changedTouches[0].clientY - y0;
      x0 = null;
      if (Math.abs(dx) > 50 && Math.abs(dx) > 2 * Math.abs(dy)) step(dx < 0 ? 1 : -1, true);
    }, { passive: true });
    el.addEventListener("pointerenter", function () { hovering = true; });
    el.addEventListener("pointerleave", function () { hovering = false; });
    setInterval(tick, 1000);
    setInterval(advance, 100);
    items = choose(); at = 0;
    render(false);
  }

  window.TaBetNBANext = { init: init, DAYS: DAYS };
})();
