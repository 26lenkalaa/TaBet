# Market-gap research: where TaBet loses to Pinnacle, and why (2026-12-01)

Status: **development only, nothing confirmatory.** Every season used here (PL 2022-23 → 2025-26) is
already spent in the data ledger. Odds are used only to **group matches for diagnosis**. They never
enter a model, a feature or a fitting target. Everything fitted here is fitted on match outcomes.

Code: `prototypes/run_market_gap.py` (phase I, LM1, DR1 and the lineup-response check) and
`prototypes/run_lm2_dev.py` (LM2). Outputs are in `results/market_gap/`: `results.json`,
`lm1_ledger.csv` and `lm2_dev.json`.

## 0. Summary

1. **The diagnostic reproduces,** and it doesn't depend on how it was set up:
   - it holds under Shin, proportional and power margin removal;
   - it holds for max-change and total-variation movement measures, for quintiles, and for quantiles taken within each season;
   - it holds under 14-day block and matchday-cluster intervals.

   The gap sits in matches where Pinnacle's price moved between its pre-closing and closing odds.
2. **It is not mainly "late news TaBet missed".** Two facts argue against that:
   - In the same matches, TaBet is already worse than **Pinnacle's pre-closing price**, which is earlier than the news: +0.046 in the top-10% movement group and +0.024 in the middle group. In quiet matches the two are level (+0.000).
   - In the middle group, Pinnacle itself barely improved from pre-closing to close (+0.002), yet TaBet trails by +0.027.

   The movement marks matches where the market **already** knew more, or valued it better, before kickoff. TaBet's confirmed XI does not close that.
3. **TaBet's lineup stage barely acts where it should.**
   - The confirmed XI changes TaBet's gap in the big-movement matches by only 0.002: V1x (no lineup) is +0.075 and V2x is +0.073.
   - Big-movement matches have more absent regulars (+1.0 per match), more of each team's top-3 creators missing (+0.30), and more rotation (+1.0 changed starters) than matched quiet controls.
   - Across all matches, TaBet's gap is larger when two or more of a team's top-3 creators are absent: +0.036 vs +0.009. It is also larger with heavy rotation (+0.028 vs +0.009) and with a goalkeeper change (+0.032 vs +0.013).
4. **Simply scaling up the lineup response doesn't help.** A walk-forward scale k on (log V2x − log V1x), fitted on outcomes, is unstable (k = 0, 0, 1.45) and gains nothing (+0.0008 [−0.0010, +0.0027]). The existing XI-strength signal is the wrong shape, not too weak. See section 4 for the LM2 results.
5. **Draws:**
   - TaBet under-predicts draws in high-scoring matchups (18.5% predicted vs 20.9% observed).
   - It under-predicts 2-2 results (68.8 expected vs 91 observed) and over-predicts 0-0 (76.1 vs 65).
   - A conditional draw multiplier on expected total goals and goal difference is **worse** walk-forward: +0.0058 [+0.0005, +0.0123]. A constant multiplier changes nothing. **DR1 as specified is not promising**, so it doesn't go to a holdout.
6. **LM2:** of six lineup-disruption features added one at a time, only **C1** helps, a nonlinear penalty for an XI much weaker than usual:
   - dev 2022-24: −0.0023 [−0.0043, −0.0004];
   - 2024-26: −0.0012 [−0.0040, +0.0017];
   - all of the gain is in the most-weakened-XI quartile, about −0.008 in both periods.

   No historical lineup data is left unspent, so the only possible confirmation is a **prospective shadow test**. A draft is in section 8.
7. **Recent seasons:** the movement pattern is weaker in 2024-26 and its intervals include 0 (quiet −0.010, middle +0.014, top 10% +0.043). Most of the aggregate gap is from 2022-24.

## 1. Phase I: verifying the diagnostic

| Check | Result |
|---|---|
| Inclusion | V2x walk-forward ledger, PL 2022-23 → 2025-26: 1,520 forecasts. Pinnacle PS and PSC exist for all of 2022-25 and the first 210 matches of 2025-26, after which football-data stops carrying Pinnacle. **1,350 matches.** |
| "Friday" odds | football-data's pre-closing columns (PS*). They're collected on Friday afternoon for weekend fixtures and Tuesday afternoon for midweek ones. Monday games therefore have about 3 days of horizon, and midweek games 1–2 days. |
| Weekend vs midweek | Weekend gap +0.019 [+0.008, +0.031] (n 1,144); midweek +0.022 [−0.001, +0.047] (n 206); Monday only +0.043 (n 70). Mean movement is similar (0.025 vs 0.026). Midweek has slightly more top-10% moves (13% vs 9%). There's no sign that the horizon difference drives the result. |
| Margin removal | Overall gap: Shin +0.0195, proportional +0.0191, power +0.0196. The movement-group pattern is the same under all three. |
| Movement metric | Max \|PSC − PS\| over H/D/A, the headline. Total variation gives identical groups. Quintiles: +0.001, +0.000, +0.033, +0.023, +0.041. Within-season quantiles: +0.004, +0.026, +0.074. Linear slope: +0.010 per 0.01 move [+0.004, +0.017] (block bootstrap). |
| Paired log-loss and contributions | Per-match V2x − PSC. Group shares sum to the total: 8% + 55% + 37%. |
| Intervals | 14-day calendar-block bootstrap and matchday-cluster bootstrap. They agree to within about 0.003 everywhere. These are subgroup analyses of spent data with no multiplicity correction, so they are hypothesis-generating only. |
| Direction | In matches with above-median movement, the gap is larger when the price moved **away** from TaBet's position (+0.048, n 333) than toward it (+0.024, n 342). It's similar whether the favourite shortened or drifted. It's larger when the draw drifted (+0.046) than when it shortened (+0.029). |
| Disagreement confound | Movement barely correlates with TaBet's disagreement with the pre-closing price (r = 0.055). The movement pattern holds within each disagreement tertile. |
| Absence confound | The movement pattern holds both when 0–1 and when 2+ of a team's top-3 creators are absent. |
| Era | 2022-24: +0.014 / +0.036 / +0.097. 2024-26: −0.010 / +0.014 / +0.043, every interval including 0. |

**What the grouping can and cannot say:** movement is not news. Price moves also come from money flow and from
bookmakers correcting earlier prices. No timestamped news archive exists for these seasons, so no
match's movement can be attributed to a verified piece of news (see section 6).

## 2. LM1: forensic ledger of the 135 biggest-movement matches

`results/market_gap/lm1_ledger.csv` has the 135 top-10% matches and their 135 matched quiet controls. Each row shows:
- TaBet's no-lineup (V1x) and confirmed-XI (V2x) probabilities;
- Pinnacle's pre-closing and closing probabilities, with the movement size and direction;
- the result, and the log-loss differences against the closing and the pre-closing price;
- for each side: absent regulars (started ≥ 60% of the previous 10 league matches) and their importance (share of the team's FPL threat + creativity over those 10 matches), absent top-3 creators, newcomer importance, starters changed since the last league match, goalkeeper change, change in defender count (a formation proxy), rest days and European participation (by season).

The ledger keeps the matches TaBet won as well as those it lost, to limit hindsight bias: TaBet beat the close in 43 of the 135 (32%).

**Controls:** each big-movement match is paired with a quiet one (bottom-half movement) from the same season. The pair is the nearest match on TaBet's lineup-free expected goal difference and expected total goals. They were not matched on lineup deviation, because that is the exposure being studied. Balance: expected goal difference differs by +0.009 [−0.011, +0.028] and total by +0.003 [−0.009, +0.016]. The gap is +0.073 for the big-movement matches and −0.014 [−0.043, +0.015] for the controls.

| Feature (both sides summed) | Big-movement | Quiet controls | Difference (95% interval) |
|---|---|---|---|
| Absent regulars | 5.95 | 4.94 | **+1.03 [+0.55, +1.51]** |
| Absence importance | 0.393 | 0.308 | **+0.084 [+0.044, +0.123]** |
| Top-3 creators absent | 1.36 | 1.05 | **+0.30 [+0.06, +0.54]** |
| Starters changed vs last XI | 5.28 | 4.30 | **+0.98 [+0.47, +1.49]** |
| Goalkeeper change | 0.32 | 0.28 | +0.05 [−0.08, +0.18] |
| Defender-count change | 0.47 | 0.41 | +0.06 [−0.09, +0.20] |
| European side involved | 0.86 | 0.72 | +0.14 [−0.01, +0.30] |
| TaBet's lineup response (max prob change V1x → V2x) | 0.011 | 0.009 | +0.002 [−0.000, +0.005] |

**Associated with TaBet's error, V2x − PSC across all 1,315 matches with features:**

| Condition | Gap when high | Gap when low |
|---|---|---|
| Top-3 creators absent (≥ 2 summed) | +0.036 [+0.020, +0.052] | +0.009 [−0.004, +0.021] |
| Starters changed (> 4) | +0.028 [+0.014, +0.042] | +0.009 [−0.006, +0.024] |
| Goalkeeper change | +0.032 [+0.014, +0.049] | +0.013 [+0.001, +0.025] |

Within the big-movement matches, rotation (+0.100 vs +0.048) and a goalkeeper change (+0.107 vs +0.053) go with the largest errors.

Of the 135 big-movement matches, 17 have none of the lineup flags (top-3 absence, goalkeeper change, six or more changes). Their gap is +0.106 [+0.021, +0.213]. These movements are **unexplained** by anything we can observe.

**Taxonomy (with evidence status):**
- **Supported by observable data:**
  - Big movement goes with lineup disruption: more absences, more of the top creators missing, more rotation.
  - TaBet's error grows with the same disruption, while its lineup stage barely moves its forecast.
- **Plausible, not verified:**
  - The market priced injury and rotation news before its pre-closing snapshot that TaBet values poorly even after seeing the XI.
  - Goalkeeper changes matter beyond what the GK-quality experiment captured.
- **Unexplained:** 13% of big moves have no lineup signal, possibly money flow, motivation or tactical news.
- **Not supported:** time of season, promoted teams, big-six matches, rest days (no difference) and European participation (weak, interval includes 0).

## 3. Lineup response (input to LM2 and LM5)

The question was whether TaBet reacts too little to lineups. To test it, the confirmed-lineup update was scaled by k, with p ∝ exp(log V1x + k·(log V2x − log V1x)), fitted on outcomes:
- k in-sample on 2022-26 is 1.58;
- walk-forward: k = 0 when fitted on 2022-23, 0 on 2022-24, and 1.45 on 2022-25;
- the walk-forward gain over V2x on 2023-26 is +0.0008 [−0.0010, +0.0027], worse;
- in the big-movement matches it is +0.0049 [−0.0017, +0.0109].

**Reading:** uniformly amplifying the current lineup signal does not help. If lineups are the mechanism, the signal needs a different representation, which is what LM2 tests.

**LM5 (live), descriptive only.** Over 21 finished matches, the predicted-XI forecast pE beat the no-lineup p0 by 0.028. Over 10 matches, the kickoff forecast pK was 0.002 worse than pE. Updates are small: p0 → pE averages a 0.018 maximum probability change, and pE → pK averages 0.012. That is far too few matches to judge responsiveness. The live log already archives each horizon separately (p0, pE, pK, pKD), so LM5 builds up without any new code.

## 4. LM2: lineup-disruption features in development

**Setup:**
- Each candidate adds **one** pre-specified block to the frozen V2x stage 2. The stage 2 is a Poisson regression on goals with the Dixon-Coles offset; the features are adjusted xG strength (half-life 90 d), XI strength (position prior) and the opponent's back-line regularity; L2 is 100, and it runs walk-forward by matchday.
- The V2x baseline is reproduced to 1e-11.
- All features come from FPL appearances before kickoff, plus the match's confirmed XI, as V2x already uses.
- Gains are candidate minus V2x (negative = better), with 14-day block intervals. Six candidates means the Bonferroni level is 99.17%.

| Candidate | Dev 2022-24 (n 760) | 2024-26 (n 760) |
|---|---|---|
| **C1 nonlinear:** min(f_xi_position, 0)² | **−0.0023 [−0.0043, −0.0004]**; 99.17%: [−0.0051, +0.0001] | −0.0012 [−0.0040, +0.0017] |
| C2 largest absent player's share | +0.0002 [−0.0006, +0.0011] | +0.0001 [−0.0002, +0.0004] |
| C3 top-3 creators' lost share | +0.0001 [−0.0002, +0.0004] | −0.0000 [−0.0006, +0.0006] |
| C4 opponent's absent DEF/GK regulars and keeper change | −0.0012 [−0.0032, +0.0005] | −0.0001 [−0.0019, +0.0017] |
| C5 two or more top-3 creators absent | +0.0001 [−0.0009, +0.0010] | −0.0007 [−0.0017, +0.0002] |
| C6 rotation (changes vs last XI) | −0.0003 [−0.0023, +0.0015] | −0.0014 [−0.0034, +0.0006] |

**C1 secondary comparisons (descriptive):**

| Subgroup | Dev 2022-24 | 2024-26 |
|---|---|---|
| Weaker XI in the lowest quartile (n 190 each) | **−0.0081 [−0.0135, −0.0027]** | −0.0074 [−0.0184, +0.0060] |
| All other matches | −0.0003 [−0.0013, +0.0007] | +0.0009 [−0.0009, +0.0028] |
| Big market move (diagnostic only) | −0.0042 [−0.0124, +0.0027] | −0.0022 [−0.0132, +0.0092] |

**Reading:**
- C1 is the only candidate with the same sign in both periods. Its gain sits where its mechanism says it should: an XI much weaker than usual is penalised more than the linear term allows. It doesn't degrade the other matches.
- Absence counts, top-creator losses and rotation add nothing over the existing XI-strength term (C2, C3, C5, C6), so the information is already in f_xi_position. What was wrong is the **shape** of the response.
- C1's dev interval misses 0 at 95% but not at the Bonferroni level, and 2024-26 is directionally consistent but inconclusive. Both periods are spent data. **C1 is a hypothesis worth a confirmatory test, not a finding.**

**LM3 (replacement-aware player impact):** not run. C2 and C3, which value the absent player relative to the team, add nothing over f_xi_position. That term already compares the XI's rating with the usual XI's, so it is replacement-aware. A hierarchical position-specific player model would be a large build with no development signal behind it, so it is deferred unless C1's confirmation fails in a way that points to it.

## 5. DR1: conditional draws

| Diagnostic | V2x | Pinnacle close | Observed |
|---|---|---|---|
| Mean draw probability | 0.224 | 0.234 | 0.235 |
| Spread (SD) of draw probability | 0.045 | 0.052 | — |
| Draw Brier score | 0.1782 | 0.1774 | — |
| Draw AUC (discrimination) | 0.559 | 0.569 | — |

The two models' draw probabilities correlate at 0.79.

- **Reliability:** TaBet's lowest bin is under-confident (says 18.1%, observed 20.0%) and its top bin is over-confident (29.6% vs 25.8%, n 97). Pinnacle's bins are within about 1.5 points.
- **By expected total goals:**
  - low tertile: TaBet 26.2%, Pinnacle 26.3%, observed 26.2%;
  - middle: 22.6%, 23.8%, 23.3%;
  - high: 18.5%, 20.1%, 20.9%.

  TaBet's draw probability falls too fast as expected goals rise.
- **Scorelines:**
  - 0-0: 76.1 expected vs 65 observed;
  - 1-1: 138.7 vs 145;
  - 2-2: 68.8 vs 91.

  TaBet under-predicts high-scoring draws. Its Dixon-Coles correction only lifts low scores. The fitted ρ, backed out per match, has a median of −0.014.

**Development model:** q_draw = p_draw · exp(a + b·z_total + c·z_absdiff + d·z_total·z_absdiff). Home and away are kept and the three are renormalised. It is fitted walk-forward by season with a fixed small L2 on b, c and d.

| Model | Gain vs V2x, 2023-26 (n 970) |
|---|---|
| Constant (a only) | +0.0000 [−0.0012, +0.0013] |
| Conditional | **+0.0058 [+0.0005, +0.0123]**, worse |

The coefficients flip sign between seasons. **Decision: DR1 as specified stops here.** The scoreline pattern (too few 2-2, too many 0-0) points to goal correlation in open games, not a match-level draw multiplier. That is the bivariate-Poisson question, which pBP is already testing in the shadow log, so no new test is opened.

## 6. Data availability and leakage audit

| Source | Before kickoff? | Historical | Live | Status |
|---|---|---|---|---|
| FPL appearances: starters, minutes, positions, threat, creativity | History yes; this match's XI only at kickoff | 2021-22 → | yes | Used. A 24-hour model must use a predicted XI. FPL positions are season labels. |
| FPL `status` / `chance_of_playing` / `news` | yes | **no archive** | yes | Already feeds predicted XIs live. Usable only prospectively. |
| API-Football `/injuries` | **no**: reconciled after the match (§5.34) | 2020-21 → | — | Forensic use only, labelled as such. Not used here. |
| Press conferences and late fitness tests (timestamped) | yes, if captured live | **no archive** | would need collection and a licence check | LM4: prospective only. |
| Independent lineup providers (FFScout, RotoWire) | yes | no archive | yes (already archived from GW10) | Already in the live log. |
| European and cup fixture dates | yes | private Supabase (FAT) | yes | Here a season-level flag only. FAT (fatigue) is closed. |
| Odds (football-data, The Odds API) | yes | yes | yes | **Diagnostic grouping only.** Never a feature or target. |

**SEALED2** (13 football-data leagues) has results and odds, but no lineups and no xG. LM2 and LM3 cannot be tested there. A lineup hypothesis has to be confirmed **prospectively**, in a shadow log beside pK, or on newly acquired data, not on SEALED2.

## 7. Decisions

| Item | Decision |
|---|---|
| Phase I | Done. The pattern holds under every check, but "late news" is **not** the supported explanation (section 0, point 2). |
| LM1 | Done. Ledger and matched controls are published. Lineup disruption is the supported mechanism; 13% of big moves are unexplained. |
| LM2 | **C1 goes forward** as amendment A15, logged as pKN and pEN, the only lineup hypothesis that does. C2–C6 stop. |
| LM3 | Deferred: no development signal beyond f_xi_position. |
| DR1 | **Stops:** the conditional multiplier is worse walk-forward. The scoreline pattern goes to the existing pBP shadow test. |
| LM4 | No historical source passes the before-kickoff test (section 6). Next step is prospective collection only, after a licence check. No model change. |
| LM5 | It needs no new code, since every horizon is already logged. Reassess at the end of 2026-27. |
| Holdouts | **None used.** SEALED2 can't test lineup ideas (no XIs). Every lineup-bearing historical league-season is spent (data ledger). C1 can only be confirmed **prospectively**. |
| Equivalence with Pinnacle | Not claimed anywhere. "Level in quiet matches" means an interval that includes 0, not equivalence. Claiming equivalence would need a pre-specified margin and test. |

## 8. Pre-registration: now amendment A15

Committed as **amendment A15** in `docs/PROSPECTIVE_PROTOCOL.md` on 2026-12-01, before any code for it existed. The draft below is kept for the record. A15 is what governs. It differs in one respect: it uses A12/A14's decision thresholds (adopt if the mean is ≤ −0.0005 with the whole interval below 0; reject if the lower bound is above −0.0015; otherwise extend once), so it matches the other kickoff-record tests. Code: `tabet/lineup_nl.py`, `kickoff.add_pkn` and `shadow.add_nl`.

**Draft (superseded by A15): nonlinear lineup penalty, prospective shadow test**
- **Candidate:** the live kickoff model pK, with min(f_xi_position, 0)², standardised on the training rows like the other features, added to the stage-2 design. Everything else stays frozen: L2 100, walk-forward refit, the same predicted-XI and confirmed-XI inputs. It is logged as shadow records:
  - **pKN**, beside pK, using the confirmed XI;
  - **pEN**, beside pE, using the predicted XI at 24 hours.
- **Primary contrast:** pKN − pK, mean per-match log-loss, all PL matches with both records from the first gameweek after the addendum is committed through the end of 2027-28. Secondary: pEN − pE, and the subgroup where the weaker XI's f_xi_position is in the training quartile of most-weakened XIs (descriptive).
- **Decision rule** (the existing adoption rule): adopt if the mean gain ≤ −0.001 and the whole 95% 14-day block-bootstrap interval is below 0. Otherwise not adopted. No interim looks except the descriptive weekly score.
- **Expected size and duration:** about 0.0015–0.002 per match on average. Per-match SD is about 0.028, so excluding 0 needs roughly 700–1,000 matches, about two PL seasons. A smaller real effect will probably end inconclusive; that's accepted in advance.
- **Ledger:** 2027-28 (and the possible 2028-29 extension) is one closed prospective test set shared by S2SH, SC, S2C and F8, with quota 4 (A14 ledger note). C1 needs a protocol amendment (A15) that adds it to that set and raises the quota to 5, committed before any pKN record exists. The 2026-27 records join the live family, as F8's do.
- **Safeguards:** shadow only. pE and pK stay as they are, the protocol's live record is untouched, and odds are a benchmark only.

Implementation is about 20 lines in `tabet/shadow.py` plus a test. It changes nothing public. It waits for the addendum to be approved and committed.

## 9. Lineup-prediction accuracy (LP, 2026-12-01): outcome-free, so it spends nothing from the live test

Code: `prototypes/run_lineup_prediction.py` → `results/lineup_prediction/` and `prototypes/lineup_accuracy.py` →
`results/lineup_accuracy/`. It compares predicted XIs with FPL's actual starters and never reads results.

**Data:** gameweeks 10–13, 42 team-matches with a 24-hour record and the actual XI.

| Rule (24 h) | Starters right, of 11 | vs RotoWire (fixture-clustered 95%) |
|---|---|---|
| Vote of RotoWire, FFS and FPL projection | 9.38 | +0.10 [−0.05, +0.26] |
| Vote, dropping players FPL flags at ≤ 25% | 9.38 | +0.10 [−0.05, +0.26] |
| FFS | 9.33 | +0.05 [−0.24, +0.36] |
| RotoWire | 9.29 | — |
| FPL's own projection | 8.36 | −0.93 [−1.24, −0.64] |
| Our history-only projection | 7.79 | −1.50 [−1.86, −1.17] |

**What goes wrong:**
- Each scraped source gets about 1.7 starters per team wrong per match.
- Only 3 to 5 of about 70 errors per source involve a player FPL had flagged. The sources already account for injury news.
- 50 of each source's 70 wrong picks were **shared by the other source** (and by FPL's projection). The errors are manager choices that nobody predicted publicly, so combining sources can't fix them.

**By lead time** (all saved snapshots): accuracy is flat from 4 days out to under 6 hours (FFS 9.4–9.5, RotoWire 9.3–9.5). It's lower only beyond 4 days (8.7–9.1). Waiting for a later prediction doesn't help; only the official team sheet does.

**What it would be worth:**
- The 24-hour XI-strength error is small: mean 0.025 against a spread of 0.054 in confirmed XIs, correlation 0.74–0.85.
- Of 4 confirmed much-weaker XIs, each source missed 1.
- pE sits on average 0.012 (max 0.026) from pK, the forecast with the confirmed XI. A perfect 24-hour lineup can move pE by about one percentage point on average.

**Decision:** no change to how pE combines sources. The best rule's +0.1 starters is within noise, and it would need a protocol amendment. Lineup prediction is close to the ceiling of public sources. Even perfect XIs would change the forecast by about 1 point, so this is **not** where the market gap is. That supports section 2: the gap is in how disruption is valued (C1, A15), not in which XI we expect. Rerun the study at the end of 2026-27 with the larger sample.
