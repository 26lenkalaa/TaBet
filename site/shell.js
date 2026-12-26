/* The header every TaBet page shares: logo, search, the sport tabs and the current sport's own pages.
   A page puts <div id="shell" data-sport="soccer" data-page="matches"></div> at the top of <body>
   and loads this script straight after it, so the header is there before anything else paints.
   Search covers Premier League teams and this season's matches (it needs common.js and teams.js). */
(function () {
  var host = document.getElementById("shell");
  if (!host) return;
  var sport = host.getAttribute("data-sport") || "soccer", page = host.getAttribute("data-page") || "";
  document.body.setAttribute("data-sport", sport);

  var ICON = {
    soccer: '<circle cx="12" cy="12" r="9"/><path d="M12 7.5l3.8 2.8-1.5 4.5h-4.6l-1.5-4.5z"/><path d="M12 3v4.5M15.8 10.3l4.4-1.4M14.3 14.8l2.7 3.8M9.7 14.8L7 18.6M8.2 10.3L3.8 8.9"/>',
    rugby: '<ellipse cx="12" cy="12" rx="9.5" ry="6" transform="rotate(-40 12 12)"/><path d="M7.5 16.5c3-1.5 7.5-6 9-9"/><path d="M6.5 13c1.5 2 3 3.5 4.5 4.5M13 6.5c2 1 3.5 2.5 4.5 4.5"/>',
    basketball: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3v18"/><path d="M5.6 5.6c3 3.2 3 9.6 0 12.8M18.4 5.6c-3 3.2-3 9.6 0 12.8"/>',
    american: '<path d="M4.5 19.5C3 14 5.2 8.2 9 5.6c3.8-2.6 9.5-2.4 10.5-1.1C21 10 18.8 15.8 15 18.4c-3.8 2.6-9.5 2.4-10.5 1.1z"/><path d="M9.5 14.5l5-5"/><path d="M10.2 11.4l2.4 2.4M11.9 9.7l2.4 2.4"/>'
  };
  /* [sport, label, small note, link] */
  var TABS = [["soccer", "Soccer", "", "./"], ["rugby", "Rugby", "", "rugby"], ["basketball", "Basketball", "NBA", "basketball"], ["american", "American Football", "NFL", "football"]];
  /* each sport's own pages: [page id, label, link] */
  var PAGES = {
    soccer: ["PREMIER LEAGUE", [["home", "Home", "./"], ["matches", "Matches", "matches"], ["research", "Research", "research"], ["notebook", "How it works", "notebook"]]],
    rugby: ["INTERNATIONAL RUGBY", [["home", "Forecasts", "rugby"]]],
    basketball: ["NBA", [["home", "Forecasts", "basketball"], ["notebook", "How it works", "basketball-how"]]],
    american: ["NFL", [["home", "Forecasts", "football"], ["matches", "Matches", "football-matches"], ["notebook", "How it works", "football-how"]]]
  };
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function svg(paths, size) { return '<svg width="' + size + '" height="' + size + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + paths + "</svg>"; }

  var tabs = TABS.map(function (t) {
    return '<a class="tab" href="' + t[3] + '" data-sport="' + t[0] + '"' + (t[0] === sport ? ' aria-current="page"' : "") + ">" +
      '<span class="ico">' + svg(ICON[t[0]], 18) + "</span>" + esc(t[1]) + (t[2] ? ' <span class="soon">' + esc(t[2]) + "</span>" : "") + "</a>";
  }).join("");
  var sub = PAGES[sport], subHTML = "";
  if (sub) subHTML = '<div class="subnav"><div class="wrap"><nav aria-label="' + esc(sub[0].toLowerCase()) + ' pages"><span class="league">' + esc(sub[0]) + "</span>" +
    sub[1].map(function (p) { return '<a href="' + p[2] + '"' + (p[0] === page ? ' aria-current="page"' : "") + ">" + esc(p[1]) + "</a>"; }).join("") + "</nav></div></div>";

  host.outerHTML =
    '<header class="top"><div class="wrap">' +
      '<div class="bar"><a class="logo" href="./" aria-label="TaBet home"><span class="mark"><img src="img/tamid-mark.png" width="34" height="34" alt="TAMID Group at Northeastern"></span><span class="name">TABET</span></a>' +
        '<button class="searchbtn" id="searchbtn" type="button" aria-expanded="false" aria-controls="search">' + svg('<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>', 18) + "Search</button></div>" +
      '<div class="search" id="search" hidden><label>' + svg('<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>', 18) +
        '<span class="sr">Search Premier League teams or matches</span><input id="q" type="search" placeholder="Search Premier League teams or matches" autocomplete="off"></label>' +
        '<div id="hits" aria-live="polite"><p class="hint">Try a team like Arsenal, or a short code like LIV.</p></div></div>' +
      '<nav class="tabs" aria-label="Sports">' + tabs + "</nav>" +
    "</div></header>" + subHTML;

  /* ---- search: loads this season's Premier League matches the first time it opens ---- */
  var btn = document.getElementById("searchbtn"), panel = document.getElementById("search"), q = document.getElementById("q"), hits = document.getElementById("hits");
  var T = window.TaBet, TM = window.TaBetTeams, all = null;
  function load() {
    T = T || window.TaBet; TM = TM || window.TaBetTeams;
    if (all || !T || !TM) return Promise.resolve(all || []);
    return T.load().then(function (d) {
      all = d.matches.slice().sort(function (a, b) { return a.kickoff < b.kickoff ? -1 : 1; });
      return all;
    }).catch(function () { all = []; return all; });
  }
  function badge(t) { return '<span class="badge sm" style="background:' + t.bg + ";color:" + t.fg + ";--ring:" + t.ring + '">' + esc(t.code) + "</span>"; }
  function link(m) { return "matches#" + encodeURIComponent(m.id); }
  function draw() {
    var s = q.value.trim().toLowerCase();
    if (!s) { hits.innerHTML = '<p class="hint">Try a team like Arsenal, or a short code like LIV.</p>'; return; }
    if (!all || !TM) { hits.innerHTML = '<p class="hint">Loading matches…</p>'; return; }
    function match(name) { var t = TM.team(name); return name.toLowerCase().indexOf(s) >= 0 || t.code.toLowerCase().indexOf(s) >= 0 || t.short.toLowerCase().indexOf(s) >= 0; }
    var names = {};
    all.forEach(function (m) { names[m.home] = 1; names[m.away] = 1; });
    var teams = Object.keys(names).filter(match).sort().slice(0, 6);
    var games = all.filter(function (m) { return match(m.home) || match(m.away); });
    games = games.filter(function (m) { return m.status !== "played"; }).slice(0, 4).concat(games.filter(function (m) { return m.status === "played"; }).slice(-4).reverse());
    if (!teams.length && !games.length) { hits.innerHTML = '<p class="hint">No teams or matches found for “' + esc(q.value.trim()) + '”. Check the spelling, or try a short code like MCI.</p>'; return; }
    var html = "";
    if (teams.length) html += '<h3>TEAMS</h3><div class="hits teams" style="margin:8px 0 14px">' + teams.map(function (n) {
      return '<a class="hit" href="matches#team=' + encodeURIComponent(n) + '"><span class="t">' + badge(TM.team(n)) + esc(n) + '</span><span class="d">All their matches</span></a>';
    }).join("") + "</div>";
    if (games.length) html += '<h3>MATCHES</h3><div class="hits" style="margin-top:8px">' + games.map(function (m) {
      var h = TM.team(m.home), a = TM.team(m.away), played = m.status === "played";
      var title = played ? h.short + " " + String(m.score).replace("-", "–") + " " + a.short : h.short + " v " + a.short;
      return '<a class="hit" href="' + link(m) + '"><span class="t">' + esc(title) + '</span><span class="d">' + esc(T.when(m.kickoff, "card")) + (played ? ", result" : "") + "</span></a>";
    }).join("") + "</div>";
    hits.innerHTML = html;
  }
  btn.addEventListener("click", function () {
    var open = panel.hidden;
    panel.hidden = !open; btn.setAttribute("aria-expanded", String(open));
    if (open) { q.focus(); load().then(draw); }
  });
  panel.addEventListener("keydown", function (e) { if (e.key === "Escape") { panel.hidden = true; btn.setAttribute("aria-expanded", "false"); btn.focus(); } });
  q.addEventListener("input", draw);
  /* clicking a result on the page you're already on (only the #part changes) closes the panel */
  hits.addEventListener("click", function (e) { if (e.target.closest("a")) { panel.hidden = true; btn.setAttribute("aria-expanded", "false"); } });
})();
