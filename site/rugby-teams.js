/* International rugby badges: a short code and the team's colours, like teams.js does for soccer clubs.
   Each entry: [code, main colour, text colour on main, second colour, short name]. Unknown teams get
   a grey badge with the first three letters, so a new opponent never breaks the page. */
(function () {
  var TEAMS = {
    "Ireland": ["IRE", "#169B62", "#FFFFFF", "#FFFFFF", "Ireland"],
    "France": ["FRA", "#1D2C6B", "#FFFFFF", "#E4002B", "France"],
    "England": ["ENG", "#FFFFFF", "#C8102E", "#C8102E", "England"],
    "Scotland": ["SCO", "#0B2C66", "#FFFFFF", "#FFFFFF", "Scotland"],
    "Wales": ["WAL", "#C8102E", "#FFFFFF", "#00A651", "Wales"],
    "Italy": ["ITA", "#0072CE", "#FFFFFF", "#FFFFFF", "Italy"],
    "New Zealand": ["NZL", "#111111", "#FFFFFF", "#FFFFFF", "New Zealand"],
    "South Africa": ["RSA", "#006A4E", "#FFB81C", "#FFB81C", "South Africa"],
    "Australia": ["AUS", "#FFD100", "#00843D", "#00843D", "Australia"],
    "Argentina": ["ARG", "#74ACDF", "#0B2C66", "#FFFFFF", "Argentina"],
    "Fiji": ["FIJ", "#FFFFFF", "#00205B", "#68BBE3", "Fiji"],
    "Japan": ["JPN", "#BC002D", "#FFFFFF", "#FFFFFF", "Japan"],
    "Georgia": ["GEO", "#9E1B32", "#FFFFFF", "#FFFFFF", "Georgia"],
    "Samoa": ["SAM", "#0033A0", "#FFFFFF", "#CE1126", "Samoa"],
    "Tonga": ["TGA", "#C10000", "#FFFFFF", "#FFFFFF", "Tonga"],
    "Portugal": ["POR", "#C8102E", "#FFFFFF", "#046A38", "Portugal"],
    "Uruguay": ["URU", "#75AADB", "#0B2C66", "#FFFFFF", "Uruguay"],
    "USA": ["USA", "#0A3161", "#FFFFFF", "#B31942", "USA"],
    "United States": ["USA", "#0A3161", "#FFFFFF", "#B31942", "USA"],
    "Canada": ["CAN", "#D80621", "#FFFFFF", "#FFFFFF", "Canada"],
    "Romania": ["ROU", "#FCD116", "#002B7F", "#002B7F", "Romania"],
    "Spain": ["ESP", "#C60B1E", "#FFFFFF", "#FFC400", "Spain"],
    "Chile": ["CHI", "#D52B1E", "#FFFFFF", "#0039A6", "Chile"],
    "Namibia": ["NAM", "#003580", "#FFFFFF", "#D21034", "Namibia"],
    "Hong Kong": ["HKG", "#DE2910", "#FFFFFF", "#FFFFFF", "Hong Kong"],
    "Netherlands": ["NED", "#F36C21", "#FFFFFF", "#FFFFFF", "Netherlands"],
    "Germany": ["GER", "#111111", "#FFFFFF", "#DD0000", "Germany"],
    "Belgium": ["BEL", "#111111", "#FDDA24", "#EF3340", "Belgium"],
    "Russia": ["RUS", "#FFFFFF", "#0039A6", "#D52B1E", "Russia"],
    "Kenya": ["KEN", "#BB0000", "#FFFFFF", "#006600", "Kenya"],
    "Zimbabwe": ["ZIM", "#006400", "#FFD200", "#FFD200", "Zimbabwe"],
    "Brazil": ["BRA", "#FFDF00", "#009739", "#002776", "Brazil"],
    "Poland": ["POL", "#DC143C", "#FFFFFF", "#FFFFFF", "Poland"],
    "Paraguay": ["PAR", "#D52B1E", "#FFFFFF", "#0038A8", "Paraguay"],
    "Colombia": ["COL", "#FCD116", "#003893", "#CE1126", "Colombia"],
    "Uganda": ["UGA", "#000000", "#FCDC04", "#D90000", "Uganda"],
    "Switzerland": ["SUI", "#DA291C", "#FFFFFF", "#FFFFFF", "Switzerland"],
    "Sweden": ["SWE", "#006AA7", "#FECC00", "#FECC00", "Sweden"],
    "Czechia": ["CZE", "#11457E", "#FFFFFF", "#D7141A", "Czechia"],
    "Czech Republic": ["CZE", "#11457E", "#FFFFFF", "#D7141A", "Czechia"],
    "Ukraine": ["UKR", "#0057B7", "#FFD700", "#FFD700", "Ukraine"],
    "Korea": ["KOR", "#C60C30", "#FFFFFF", "#003478", "Korea"],
    "South Korea": ["KOR", "#C60C30", "#FFFFFF", "#003478", "Korea"],
    "British and Irish Lions": ["BIL", "#C8102E", "#FFFFFF", "#FFFFFF", "Lions"],
    "British & Irish Lions": ["BIL", "#C8102E", "#FFFFFF", "#FFFFFF", "Lions"]
  };
  function team(name) {
    var t = TEAMS[name];
    if (!t) t = [String(name).replace(/[^A-Za-z]/g, "").slice(0, 3).toUpperCase(), "#4B5563", "#FFFFFF", "#FFFFFF", name];
    var light = parseInt(t[1].slice(1), 16) > 0xE0E0E0;   /* white shirts need an outline on white cards */
    return { name: name, code: t[0], bg: t[1], fg: t[2], ring: t[3], short: t[4], light: light };
  }
  window.TaBetRugby = { team: team };
})();
