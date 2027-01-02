/* NFL and NBA badges: team colours and names by the codes the data uses, like teams.js for soccer.
   Each entry: [name, main colour, text colour on main, second colour]. */
(function () {
  var NFL = {
    ARI: ["Cardinals", "#97233F", "#FFFFFF", "#FFB612"], ATL: ["Falcons", "#A71930", "#FFFFFF", "#000000"],
    BAL: ["Ravens", "#241773", "#FFFFFF", "#9E7C0C"], BUF: ["Bills", "#00338D", "#FFFFFF", "#C60C30"],
    CAR: ["Panthers", "#0085CA", "#FFFFFF", "#101820"], CHI: ["Bears", "#0B162A", "#FFFFFF", "#C83803"],
    CIN: ["Bengals", "#FB4F14", "#000000", "#000000"], CLE: ["Browns", "#311D00", "#FFFFFF", "#FF3C00"],
    DAL: ["Cowboys", "#003594", "#FFFFFF", "#869397"], DEN: ["Broncos", "#FB4F14", "#002244", "#002244"],
    DET: ["Lions", "#0076B6", "#FFFFFF", "#B0B7BC"], GB: ["Packers", "#203731", "#FFB612", "#FFB612"],
    HOU: ["Texans", "#03202F", "#FFFFFF", "#A71930"], IND: ["Colts", "#002C5F", "#FFFFFF", "#A2AAAD"],
    JAX: ["Jaguars", "#006778", "#FFFFFF", "#D7A22A"], KC: ["Chiefs", "#E31837", "#FFFFFF", "#FFB81C"],
    LV: ["Raiders", "#000000", "#FFFFFF", "#A5ACAF"], OAK: ["Raiders", "#000000", "#FFFFFF", "#A5ACAF"],
    LAC: ["Chargers", "#0080C6", "#FFFFFF", "#FFC20E"], SD: ["Chargers", "#0080C6", "#FFFFFF", "#FFC20E"],
    LA: ["Rams", "#003594", "#FFFFFF", "#FFA300"], LAR: ["Rams", "#003594", "#FFFFFF", "#FFA300"], STL: ["Rams", "#003594", "#FFFFFF", "#FFA300"],
    MIA: ["Dolphins", "#008E97", "#FFFFFF", "#FC4C02"], MIN: ["Vikings", "#4F2683", "#FFFFFF", "#FFC62F"],
    NE: ["Patriots", "#002244", "#FFFFFF", "#C60C30"], NO: ["Saints", "#D3BC8D", "#101820", "#101820"],
    NYG: ["Giants", "#0B2265", "#FFFFFF", "#A71930"], NYJ: ["Jets", "#125740", "#FFFFFF", "#FFFFFF"],
    PHI: ["Eagles", "#004C54", "#FFFFFF", "#A5ACAF"], PIT: ["Steelers", "#FFB612", "#101820", "#101820"],
    SF: ["49ers", "#AA0000", "#FFFFFF", "#B3995D"], SEA: ["Seahawks", "#002244", "#FFFFFF", "#69BE28"],
    TB: ["Buccaneers", "#D50A0A", "#FFFFFF", "#34302B"], TEN: ["Titans", "#0C2340", "#FFFFFF", "#4B92DB"],
    WAS: ["Commanders", "#5A1414", "#FFB612", "#FFB612"]
  };
  var NBA = {
    ATL: ["Hawks", "#E03A3E", "#FFFFFF", "#C1D32F"], BOS: ["Celtics", "#007A33", "#FFFFFF", "#BA9653"],
    BKN: ["Nets", "#000000", "#FFFFFF", "#FFFFFF"], CHA: ["Hornets", "#1D1160", "#FFFFFF", "#00788C"],
    CHI: ["Bulls", "#CE1141", "#FFFFFF", "#000000"], CLE: ["Cavaliers", "#860038", "#FFFFFF", "#FDBB30"],
    DAL: ["Mavericks", "#00538C", "#FFFFFF", "#B8C4CA"], DEN: ["Nuggets", "#0E2240", "#FEC524", "#FEC524"],
    DET: ["Pistons", "#C8102E", "#FFFFFF", "#1D42BA"], GSW: ["Warriors", "#1D428A", "#FFC72C", "#FFC72C"],
    HOU: ["Rockets", "#CE1141", "#FFFFFF", "#C4CED4"], IND: ["Pacers", "#002D62", "#FDBB30", "#FDBB30"],
    LAC: ["Clippers", "#C8102E", "#FFFFFF", "#1D428A"], LAL: ["Lakers", "#552583", "#FDB927", "#FDB927"],
    MEM: ["Grizzlies", "#5D76A9", "#FFFFFF", "#12173F"], MIA: ["Heat", "#98002E", "#FFFFFF", "#F9A01B"],
    MIL: ["Bucks", "#00471B", "#EEE1C6", "#EEE1C6"], MIN: ["Timberwolves", "#0C2340", "#FFFFFF", "#78BE20"],
    NOP: ["Pelicans", "#0C2340", "#FFFFFF", "#C8102E"], NYK: ["Knicks", "#006BB6", "#FFFFFF", "#F58426"],
    OKC: ["Thunder", "#007AC1", "#FFFFFF", "#EF3B24"], ORL: ["Magic", "#0077C0", "#FFFFFF", "#C4CED4"],
    PHI: ["76ers", "#006BB6", "#FFFFFF", "#ED174C"], PHX: ["Suns", "#1D1160", "#FFFFFF", "#E56020"],
    POR: ["Trail Blazers", "#E03A3E", "#FFFFFF", "#000000"], SAC: ["Kings", "#5A2D81", "#FFFFFF", "#63727A"],
    SAS: ["Spurs", "#000000", "#FFFFFF", "#C4CED4"], TOR: ["Raptors", "#CE1141", "#FFFFFF", "#000000"],
    UTA: ["Jazz", "#002B5C", "#F9A01B", "#F9A01B"], WAS: ["Wizards", "#002B5C", "#FFFFFF", "#E31837"]
  };
  function make(map) {
    return function (code) {
      var t = map[code] || [code, "#4B5563", "#FFFFFF", "#FFFFFF"];
      return { name: code, code: code, short: t[0], bg: t[1], fg: t[2], ring: t[3] };
    };
  }
  window.TaBetUS = { nfl: make(NFL), nba: make(NBA) };
})();
