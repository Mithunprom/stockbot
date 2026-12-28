# StockBot Program Roadmap

Maintained by the TPM persona (Program Office weekly review + nightly desk).
Last updated: 2026-12-28 W53 program review (M3 n=57 Nov 18–Dec 27: PF=0.927 NOISE; strategy-only PF=0.76 n=50; WR=49.1%; net −$300; expectancy −$5.27; max DD $2,074; entry drought ENDED Dec 21 but 3 positions carried over holiday weekend (half-day exit gap, H51); freeze intact, 0 src merges, 0 direct pushes — 6th clean week; Railway worker week 30). Live data via live-snapshot relay (Dec 27 12:46 UTC).

## 🔴 CODE RED — declared 2026-07-20 by owner (CFO)

**Trigger:** trailing-7d PF 0.30 (n=17) AND a confirmed ledger defect: partial-fill
exits wrote corrupted `pnl_pct`, and `_seed_kelly_from_db()` re-injected those rows into
position sizing after every redeploy. Full declaration: `reports/program/CODE-RED-2026-07-20.md`.

**Posture (manifesto governance rule F):** integrity first, validation throughput
second, new alpha queued.

**Exit criteria (all three required):**

| Criterion | Status |
|-----------|--------|
| Integrity Sentinel clean 5 consecutive trading days | ✅ **MET** — ALL GREEN at 08:25 UTC Jul 28. Continuing clean: ALL GREEN Aug 24 13:25 UTC. |
| Kelly window verified sane | ✅ OK — kelly_seed_sanity confirmed; mode: normal, fraction=0.2349 |
| ≥1 hypothesis reaches data_run | ❌ BLOCKED — Railway worker not yet enabled (22 consecutive weeks since Jul 15) |

**Repair summary (complete):** PRs #14, #15, #17, #20 healed all 5 corrupt rows.
Fill-corrected T30 PF = 0.864 (was 0.60 stored). Integrity criterion **MET** as of Jul 28.
CODE RED cannot exit until Railway worker unblocks the `data_run` criterion.

## North Star

Stable ops → measured edge → paper-trading gate → client product.
No stage skips a gate. PnL is never reported without Sharpe/PF/WR/DD/n.

**M2 RESET (2026-08-02):** v0.6.0 changed max_hold 390→30 bars — a confirmed strategy
change (research: IC at 390 bars = 0.004, edge gone; backtest PF@30 = 4.55 vs 0.54 @390).
Prior M2 stats (PF=0.636@n=35) measured a broken strategy and are retired. New M2 window
starts from v0.6.0 deploy. Bot resumed Aug 6.

**M2 RETIRED (Sep 21):** n=110, PF=0.857, WR=44.5% (49W/1T/60L), net -$804.19. RETIRED — was
measuring a bot with corrupted feature serving (OBV session-anchoring bug; entries at ~46th
pctile of model's own ranking vs top decile). v0.7.0 fixed root cause. M2 data is an infra
failure case study, NOT strategy evidence.

**M3 Sep 23–Oct 7 (v0.8.0 era) RETIRED:** n=27 closed; 22/27 exits (81%) were `integrity_broker_reconcile` — the watchdog zombie check compared bars_held against SIZING_MAX_HOLD_BARS=30 but profit-target mode holds full session; every position was force-sold at ~90 bars. Root cause diagnosed and fixed in v0.9.1 (Oct 6). Genuine strategy exits in window: n=5 (WDC stop_loss, CVX take_profit, LITE take_profit, PLTR trailing_stop, WFC session_close), net +$572, PF=1.99 — n too small to measure edge. Do not read full-window PF=4.62 as strategy performance.

**M3 RESET Oct 8** (v0.9.3 strategy change: ensemble weights 0.60/0.10/0.10/0.20 → 1.0/0/0/0). Owner-directed. M3 window: **n=28** closed (Oct 8–Oct 28). PF=0.553 (noise), WR=60.7% (17W/11L), net −$1,268.14. n=0 open. Oct 16 batch (IC gate dead + Kelly cliff, 6 entries, net −$2,148) contaminates; Oct 26-28 sub-window n=15 PF=1.46 WR=73.3% (post-fix). Zero integrity_broker_reconcile exits — exit pipeline clean. **TRADING RESUMED Oct 26** (v0.9.7 Kelly ramp fix). Kelly active at 0.5001. Entry rank 79.2 UNHEALTHY.

## Milestones

| ID | Milestone | Gate | Status |
|----|-----------|------|--------|
| M1 | Outage-free operations | 2 weeks w/o critical watchdog event | 🟡 IN PROGRESS — ~73 days (Jul 10–Sep 21); watchdog+sentinel OK Dec 27; no outages or halts |
| M2 | Measured edge (v0.6.0) | PF ≥ 1.2 at n ≥ 100 on v0.6.0 | 🏁 **RETIRED** — n=110, PF=0.857; was measuring broken feature serving pipeline. v0.7.0 deployed Sep 21. |
| M3 | Measured edge (v0.10.0+) | PF ≥ 1.2 at n ≥ 100 | 🔴 **IN PROGRESS, SLOW** — n=57 (Nov 18–Dec 27), +5 vs W52. PF=0.927 NOISE (IBR-inflated; strategy-only PF=0.76, n=50). WR=49.1% (28W/29L). Net −$300. Expectancy −$5.27/trade. Max DD $2,074. 3 positions open (Dec 24) at snapshot. Entries resumed Dec 21 (8 in 4 days) but ~5 closed/wk → n=100 ETA ≈ late Feb–Mar 2027. Sharpe not computed (n too small). |
| M4 | H1/H5/H3/H2/H4 validation (data runs) | Walk-forward backtest standard | 🔴 BLOCKED — Railway worker not enabled. 15+ hypotheses total blocked. Week **30**. |
| M5 | Paper-trading gate | Sharpe ≥ 1.5, DD ≤ 8%, 3 months | ⚪ NOT STARTED — depends on M3 |
| M6 | Client/commercial track | M5 + registration/partner decision | ⚪ NOT STARTED |

## Current Single Bottleneck (TPM)

**#1 DURABLE: Railway worker service (week 30 as of W53)** (`python agent_worker.py`, env `AGENT_WORKER_ENABLE=true` + Alpaca paper keys). Blocks M4 and CODE RED exit. Outstanding **30 consecutive weeks** (since W29, Jul 15). ~10 minutes in Railway dashboard. This is the single gate that unlocks everything else.

**#2 (W53) — ENTRY DROUGHT ENDED; accrual still slow.** Dec 21–24: 8 entries, 5 closed (+$222 net, MSTR +$213 carries it). Kelly still inactive (f=0.0, n=7). Cause of the Dec 11–20 drought was never diagnosed (PR #148 unmerged) — it can recur. M3 needs ~43 more closed trades.

**#3 (W53 NEW) — HALF-DAY EXIT GAP (H51).** Dec 24 (1pm ET close) entries WFC/SMCI/PFE never hit SESSION_FLAT_ET=15:55 ET and were still open at the Dec 27 snapshot (~$15.9k notional, PFE+WFC; held over Christmas + weekend; next session flat Dec 28 should clear them). Same pattern Nov 27 (NFLX/HPE carried to Nov 30). Exit-correctness bug, freeze-exempt candidate; queued as H51. Bot carried overnight/holiday gap risk the design says it should not.

**#3 IBR exit contamination.** 7/50 M3 exits (14%) are `integrity_broker_reconcile`. Rate improved from 22% but contamination persists. SNDK id 325 (+$620 IBR, Dec 1) accounts for 99% of IBR net +$625 — single outlier drives all headline PF inflation (0.869 all-exits vs 0.696 strategy-only). H43 cluster (PRs #131–139, 9 PRs) unmerged week 2. Per manifesto D, PF must be reported with this caveat.

**#3 SCIENTIFIC: Near-zero model in production.** v0.10.0 pinned lgbm_v3_clean.pkl (OOS IC=+0.0078 vs 2bps cost → edge/cost 0.23×). Kelly normal mode (f=0.1763) is the only safety net. Strategy-only PF=0.593 is consistent with below-break-even model expectation. No new alpha work is productive until Kelly confirms or blocks this model at n=100.

**#4 EMAIL SILENT: EMAIL_ALERTS_ENABLED=false** (owner-directed Oct 16) — unconfirmed whether re-enabled in v0.10.0. Any CB halt from new M3 window will be silent. Must re-enable NOW.

**H24/H25 (PRs #51–57) STILL UNMERGED (week 27+ from opening).** Kelly ACTIVATED Dec 2–3 as predicted; fraction=0.1763 (normal mode, benign). Activation without guards was live risk — averted this cycle. Structural debt persists for next Kelly window cycle. Merge before next window transitions.

**GOVERNANCE: ✅ W50 zero direct pushes** — 3rd consecutive clean week (W48 W49 W50). 90+ open PRs; triage now required. Close superseded: #104 (remedy falsified), #36 (117d stale), #42, #48 (superseded by #62), #74 (superseded by v0.9.4), #118 (PM VETO), #124 (off north-star).

## Freeze Status (TPM-enforced)

- **M3 clock RESET to Nov 18** (v0.10.0 strategy change: feature pipeline v2→v3 + new model pinned). No strategy merges until n=100 closed trades on v0.10.0+ or a walk-forward-validated backtest justifies an exception. Prior M3 window (Oct 8–Oct 30, n=40) is retired — was measuring a model trained on leaky features.
- **W53 freeze audit: INTACT.** `git diff 5f9c4c9..HEAD` (W52 review → now) touches only agent_state.json (nightly logs #154–158). No src/config/tests/workflow merges, 0 direct pushes (6th clean week). Open freeze-pending PRs: #142 (H44), #147 (H49 burst guard), #149 (H49 IC floor) — all HOLD until n=100. #144 (H48, REJECTED W52) still open — owner to close.
- **W52 freeze audit: INTACT.** No src/config/tests changes merged W52; only chore(rnd-log) PRs #150–152 and program PR #146. 0 direct pushes (5th clean week). Open freeze-pending PRs: #142 (H44), #144 (H48 — REJECTED, close), #147 (H49 burst guard), #149 (H49 IC floor) — all HOLD until n=100.
- **H36 (PR #104) — FREEZE CLASSIFICATION PENDING (W45 NEW).** retention 7→14d + WARMUP_BARS 1950→3500. TPM classifies as correctness fix (analogous to v0.7.0 WARMUP_BARS 300→1950 — fixing a serving defect, not changing the strategy). If owner agrees: FREEZE-EXEMPT, M3 clock holds. If classified as strategy change: M3 clock resets to H36 deploy date. Owner confirmation required before merge.
- **W41 v0.8.4 retrain freeze classification:** M3 clock was Sep 23 either way; v0.9.3 supersedes this classification question — M3 is now Oct 8.
- **W42: v0.9.1 (Oct 6)** — correctness fix (exit zombie threshold + Kelly carry filter). FREEZE-EXEMPT. Does not reset M3 clock.
- **W42: v0.9.3 (Oct 8)** — STRATEGY CHANGE (owner-directed). LGBM 100%, Transformer/TCN/Sentiment zeroed. M3 clock resets to Oct 8. Research evidence: Transformer/TCN IC ~0.001 (coin-flip), Sentiment never validated. 405 tests pass.
- Bug fixes, infra, monitoring always exempt.
- **PR #35 (H15: persist n_trades_today)** — FREEZE-EXEMPT. Daily trade cap resets to 0 on
  restarts, circumventing the cap. 38 days stale. Merge recommended.
- **H24 cluster (PRs #51, #52, #53, #54)** — FREEZE-EXEMPT. Kelly boundary structural fixes.
  Kelly now "inactive" (fraction=0.0) — less urgent than Sep 20-21 scenario, but structural
  fix still owed before Kelly builds under M3. Merge recommended.
- **H25 cluster (PRs #56, #57)** — FREEZE-EXEMPT. Systemic Kelly guard.
- **PR #65 (H28: entry-spread timer)** — FREEZE-EXEMPT. Risk-control enhancement.
- **SUPERSEDED by v0.7.0 — CLOSE RECOMMENDED:**
  - PR #36 (H14 ATR exits) — incorporated in v0.7.0
  - PR #62 (H27 sector map) — superseded by fail-closed sector resolution
  - PRs #42/#48 (H19/H22 sector completeness) — superseded by fail-closed sector resolution
- v0.7.0 deployed Sep 21: feature pipeline v2 (OBV session-anchored, WARMUP_BARS 300→1950),
  feature version guard, feature archive + backfill, retrained model (OOS IC15=0.1795),
  fail-closed sector guards, working exit barriers, functional Kelly block, entry_rank monitor.
  STRATEGY CHANGE — M3 clock resets to Sep 21, 2026.
- v0.7.1: entry_rank fields surfaced at /diagnostics.
- v0.7.2: diagnostics fix (entry_rank export).
- v0.7.3: forecast email opt-in.
- Draft PRs queued: #7 (H1), #9 (H5 phase needs re-scope), #10 (H2+H6), #11 (H7 re-scope),
  #26 (H11), #29 (H12). All blocked on Railway worker for data runs.
- Non-draft PRs #25 (PROD_PARAMS) and #27 (H9+H10) — may be superseded by v0.7.0; triage.

## Risk Register

| Risk | Severity | Mitigation |
|------|----------|-----------|
| **HALF-DAY EXIT GAP (W53 NEW, H51)** | **HIGH** | Early-close days skip 15:55 ET session flat; 3 positions (~$15.9k) carried over Dec 24→28. Observed twice (Nov 27, Dec 24). Fix is freeze-exempt exit correctness; needs owner/nightly desk. |
| ENTRY DROUGHT (W52) — ended Dec 21 | MEDIUM (down from HIGH) | 8 entries Dec 21–24. Cause undiagnosed (PR #148 unmerged); can recur. Do NOT loosen gates under freeze. |
| **IBR exit contamination (M3)** | **CRITICAL** | 7/50 M3 exits (14%, improved from 22%). IBR net +$625 inflates headline PF 0.696→0.869. SNDK id 325 (+$620) is 99% of IBR net — single outlier. Strategy-only PF=0.696. H43 cluster (PRs #131–139, 9 PRs) unmerged week 2. Principal Skeptic sign-off required before trusting headline PF. |
| **Kelly activation without H24/H25 structural guards** | **HIGH** | Kelly active f=0.1763 for 2 weeks; PRs #51–57 unmerged **28 weeks**. Aug 31/Oct 16 failure mode live. No catastrophic event yet. Merge before next transition. |
| **Model OOS IC=+0.0078 vs 2bps round-trip cost — expected to lose** | **CRITICAL — W48** | Clean retrain on v3 features confirmed: IC×sigma = 0.46bps expected return vs 2.0bps cost. Edge/cost = 0.23×. Kelly normal mode (f=0.1763) is the only safety net. Strategy-only PF=0.593 consistent with below-break-even expectation. n=27 live (all NOISE). |
| **EMAIL_ALERTS_ENABLED=false** — ALL outbound email suppressed incl. CB halts | **CRITICAL** | Owner-directed Oct 16 (v0.9.6). Unconfirmed whether re-enabled in v0.10.0. Any CB halt from new M3 window will be silent. Must re-enable NOW. |
| **H24/H25 (PRs #51–57) unmerged — Kelly structural guards absent** | **CRITICAL** | Kelly active f=0.1763, window rebuilding without guards. Week **28** unmerged. Freeze-exempt; merge NOW. |
| **Railway worker week 30** — CODE RED exit + all M4 validations blocked | **CRITICAL** | ~10 min owner action. No validation throughput without it. |
| ~~BACKCAST EVALUATOR LOOK-AHEAD BIAS~~ | **RESOLVED — W48** | v0.10.0 deployed feature pipeline v3; all 30 features 0.000e+00 in point_in_time_audit.py. H42 DEPLOYED. |
| ~~PR #118 — strategy search against broken evaluator~~ | **RESOLVED — W48** | PR #118 PM VETO still stands; evaluator is now fixed but model IC is sub-threshold. Close PR #118. |
| ~~CB HALTED since Nov 2~~ | **RESOLVED — W48** | DRAWDOWN_PEAK_EPOCH re-anchored high-water mark (owner-authorized Nov 18). Trading resumed under Kelly governor. |
| ~~Kelly HARD BLOCKED −0.4259~~ | **LIKELY RESOLVED** | Oct 29–30 losses rolled off window ~Nov 8–10 by calendar. Unconfirmed (API blocked from cloud). Kelly inactive mode under v0.10.0 governor regardless. |
| **DRAWDOWN_PEAK_EPOCH bypasses a risk control** | **HIGH** | Apr 3 peak of $108,588 excluded from HWM. Explicit, owner-authorized, logged at WARNING. Counter-argument on record: account still 11% below ATH. |
| ~~Serving IC=−0.010 — model trading near-random~~ | **RESOLVED W47** | Research path was leaking. IC +0.025 in serving was the honest number. No serving bug. |
| SMTP credential expired | **RESOLVED — v0.9.6** | Credential recovered; superseded by EMAIL_ALERTS_ENABLED concern above |
| Exit pipeline residual gap | **RESOLVED — v0.9.4** | v0.9.4 (Oct 14) wall-clock SESSION_FLAT_ET=15:55 ET; 4 session_close exits Oct 15 confirm. |
| **IC fill job dead Oct 8–16** — M3 entries without IC quality gate accumulating | **HIGH — W43** | v0.9.5 (Oct 16) fixed. IC gate now accumulating from Oct 16. M3 early sample (n=13) traded without IC filtering. |
| **Kelly probation — H24/H25 (PRs #51–57) still unmerged; bot silent since Oct 16** | **CRITICAL — W44** | Kelly activated post-Oct 16 and Oct 16 losses likely drove fraction into probation. This is the Aug 31 replay. Merge H24/H25 NOW. |
| **H33 (PR #91) freeze classification outstanding** — reactive hypothesis from Oct 16 bad day | **HIGH — W43** | Changes which entries are taken; strategy change candidate; must not merge during M3 freeze until classified |
| Exit mode mismatch — A/B shows 30-bar timer > profit-target | **HIGH — W42** | exit_mode_ab.py (n=42,472): timer PF 2.46 vs profit-target PF 1.54. Production running weaker mode. Owner decision needed. |
| PR governance breach — 8 consecutive weeks of direct pushes | **HIGH — WORSE** | ≥4 direct pushes W43 (v0.9.5, v0.9.6, test, research). PR queue: 50+. Triage: close superseded PRs #36, #42, #48, #74. |
| RetrainAgent hot-swapping models daily at 08:00 ET | **MEDIUM** | v0.8.9 fixed FFSA path; model can change without deploy; MIN_VAL_IC gate + version guard are the only checks. |
| v0.9.3 M3 clock reset classification | **MEDIUM — W42** | Strategy change confirmed by commit; M3 clock Oct 8. Owner should formally confirm. |
| H24 cluster (PRs #51–#54) — Kelly boundary structural fix not merged | **HIGH** | Kelly epoch resolved immediate block; structural risk returns as Kelly rebuilds; merge recommended |
| H25 cluster (PRs #56–#57) — systemic Kelly guard not merged | **HIGH** | Freeze-exempt; merge recommended |
| PR #35 (H15) — daily cap circumventable on restart | **HIGH** | Still unmerged; double-batch confirmed Sep 21; merge recommended |
| Railway worker not running — CODE RED exit + 16+ validations blocked | **CRITICAL** | Week 16; ~10 min owner action |
| ~35 open PRs | **HIGH** | Direct-push habit makes queue management harder; triage needed |
| PR #43 (H18b SPY gate) freeze classification outstanding | **MED** | Strategy change candidate; must not merge during M3 freeze |
| PR #41 (H18a Gate 5c) vs H12 (PR #29) overlap | **MED** | Disambiguation needed before either merges |
| H5 + H7 need re-scoping for 30-bar horizon | **MED** | Re-scope before Railway runs |
| Hypothesis accumulation without validation | **MED** | 15+ queued, 0 data runs in 16 weeks (Railway worker) |
| **RESOLVED** H13 halt strands positions — ✅ v0.9.0 Oct 1 | — | — |
| **RESOLVED** rs_vwap_dev cross-sectional serving — ✅ v0.8.2 Sep 29 | — | — |
| **RESOLVED** Kelly hard-block -0.2699 — ✅ v0.8.3 epoch re-seed (owner-authorized) | — | — |
| **RESOLVED** RetrainAgent FFSA failure — ✅ v0.8.9 Sep 30 | — | — |
| **RESOLVED** EXIT_PROFIT_TARGET_MODE ambiguity — ✅ ON confirmed by take_profit exit | — | — |
| **RESOLVED** Train/serve skew — ✅ v0.7.0 Sep 21 | — | — |
| **RESOLVED** PR #36 (H14 dead stops) — ✅ incorporated in v0.7.0 | — | — |
| **RESOLVED** Kelly block hardcoded False — ✅ fixed in v0.7.0 | — | — |
| **RESOLVED** M2 gate — ✅ RETIRED (measuring broken infra) | — | — |
| **RESOLVED** Bot HALTED — ✅ Halt lifted Aug 6 | — | — |
| **RESOLVED** MSCI zombie (id 119, 14d open) — ✅ Closed Aug 10 via v0.6.2 | — | — |
| **RESOLVED** Sentinel CRITICAL stale_open_rows — ✅ ALL GREEN continuing | — | — |

## Decision Log

- 2026-12-14: W51 program review — M3 n=50 (Nov 18–Dec 10): PF=0.869 NOISE (⚠️ IBR-inflated; strategy-only PF=0.696), WR=46.0% (23W/27L), net −$527, max DD $2,181 (Nov 30 peak +$1,545 → Dec 10 trough −$636). W51 week (Dec 7–10) n=23: net −$382, WR=61% (14W/9L), PF=0.80. Dec 10 bad day: n=6, net −$1,192 (TER stop_loss −$568 worst). IBR 7/50=14% (down from 22%); SNDK id 325 +$620 is 99% of IBR net — single outlier. 5 new PRs (H44/H46/H47/H48); 0 direct pushes (4th consecutive clean governance week). Railway worker week 28. 6 owner decisions needed. Report: reports/program/2026-W51.md.
- 2026-12-07: W50 program review — M3 n=27 (Nov 18–Dec 4): PF=0.932 NOISE (⚠️ IBR-inflated; strategy-only PF=0.593), WR=33.3% (9W/18L), net −$145.66, max DD $1,690.60. Kelly ACTIVATED Dec 2–3 as predicted; f=0.1763 normal mode — activation benign (H24/H25 still unmerged but no failure). IBR exits 6/27 (22%) — M3 contamination flagged; H43 cluster (PRs #135–139) opened to fix. Dec 4 worst day: n=6, net −$1,032 (DDOG stop_loss −$529). 0 direct pushes W50 (3rd consecutive clean governance week). Railway worker week 27. 6 owner decisions needed. Report: reports/program/2026-W50.md.
- 2026-11-30: W49 program review — M3 n=6 (Nov 18–29): PF=0.879 NOISE, WR=33.3% (2W/4L), net pnl_pct=−1.90%. Kelly inactive (n=6/10, activates ~Dec 2–3). TIME-CRITICAL: H24/H25 (PRs #51–57) must merge before Kelly activation to prevent Aug 31/Oct 16 failure replay. Integrity ALL GREEN Nov 29. 0 direct pushes W49 (2nd consecutive clean governance week). 87 open PRs — triage required. Railway worker week 26. 5 new PRs opened W49 (H43/H45 diagnostics + research). Report: reports/program/2026-W49.md.
- 2026-11-23: W48 program review — v0.10.0 deployed Nov 18 (owner-authorized after 13 flat sessions). Three blockers cleared: (1) H42 anchor fix deployed — feature pipeline v2→v3, all 30 features 0.000e+00 in point-in-time audit; (2) DRAWDOWN_PEAK_EPOCH — HWM re-anchored, CB halt lifted; (3) clean model lgbm_v3_clean.pkl pinned (OOS IC=+0.0078, val_ic=0.0218 — below MIN_VAL_IC=0.05, below break-even trading cost of 2bps; owner explicitly accepted; Kelly is the safety net). M3 clock RESET to Nov 18 (strategy change). Prior M3 window (n=40, Oct 8–Oct 30) retired — measuring a leaky-feature model. Live data blocked from cloud session (Railway app network-denied). T30 PF=0.256 last confirmed Oct 30. 4 direct pushes W48 (owner-authorized). Railway worker week 25. 6 owner decisions needed. Report: reports/program/2026-W48.md.
- 2026-11-16: W47 program review — CRITICAL: backtest evaluator has look-ahead bias on 7/30 features (mtf_confluence/trend_15m/trend_5m/rsi_15m, orb_dev/vpin_interact/range_atr — FFSA top-5 contaminated). Nov 13 point-in-time audit reverses Oct 27 conclusion: serving IC +0.025 is the honest number, +0.181 backtest was inflated. PR #104 must CLOSE (remedy falsified). PR #118 (multi-agent strategy search) PM VETO. Model retraining required before any strategy work. PRs opened W47: #114–117 (diagnostics, freeze-exempt), #118 (veto), #119 (H42 anchor-feature fix = new P0). M3 n=40 UNCHANGED (zero trades since Oct 30, 17+ calendar days). CB-HALTED since Nov 2. Kelly may have cleared by Nov 16 (window roll-off ~Nov 8–10; unconfirmed, API blocked). 2 direct pushes W47 (Nov 13, research only). Railway worker week 24. 7 owner decisions needed. Report: reports/program/2026-W47.md.
- 2026-11-09: W46 program review — CB HALTED since Nov 2 (v0.9.9 exposed true DD 11.01% from Apr 3 peak $108,588.50; was reporting 7.33% — measurement fix, not new loss). EMAIL_ALERTS_ENABLED=false → halt was silent; owner notified only by nightly-desk PushNotification. M3 n=40 UNCHANGED (zero trades Oct 31–Nov 8, 7+ trading days). T30 PF=0.256 CODE RED. Kelly worsened −0.2622→−0.4259 (Oct 29–30: 12 trades 3W/9L net −$2,443). Kelly window rolls off ~Nov 8–10; H24/H25 must merge before reactivation. H36 PR #104 unmerged (highest EV fix available). H37/H38 diagnostics PRs #107–109, #111–112 opened W46 (all freeze-exempt). W46: 0 direct pushes — 2nd clean governance week since W36. Railway worker week 23. 6 owner decisions needed. Report: reports/program/2026-W46.md.
- 2026-11-02: W45 program review — ROOT CAUSE CONFIRMED: serving IC=−0.010 vs full-history IC=+0.181 (sim_live_ic_gap.py Oct 27). Mechanism: ohlcv_1m 7d retention = WARMUP_BARS=1950 ceiling, mtf_* features can't converge. H36 PR #104 opened Oct 31 (retention 7→14d + WARMUP_BARS 1950→3500). M3 updated n=40 (Oct 8–Oct 30): PF=0.310, WR=52.5% (21W/19L), net −$3,711. T30 PF=0.257 (CODE RED criterion active: <0.8). Oct 30 worst day: all 6 trades negative, net −$1,439. Kelly HARD BLOCKED at −0.2622. v0.9.7 (Kelly inactive ramp) + v0.9.8 (probe size fractional) shipped as direct pushes — governance breach resumed (3 direct pushes W45, 9 of last 10 weeks). H24/H25 PRs #51–57 unmerged week 22. Entry rank 86.3 HEALTHY. Railway worker week 22. 6 owner decisions needed. Report: reports/program/2026-W45.md.
- 2026-10-26: W44 program review — M3 n=13 UNCHANGED (Oct 8–16, no new trades Oct 19–26). Bot silent 6 trading days — Kelly probation suspected (Oct 16 losses hit unguarded Kelly window at activation moment; H24/H25 PRs #51–57 unmerged). Zero commits W44 — first clean governance week since W36. Watchdog OK (light_run, 2/7 checks). Health: v0.9.6, signal_loop active, 0 open positions. EMAIL_ALERTS_ENABLED=false unchanged (no CB alerts). Railway worker week 20. 6 owner decisions needed. Report: reports/program/2026-W44.md.
- 2026-10-19: W43 program review — M3 n=13 (Oct 8–16): PF=0.349 (noise), WR=46.2%, net −$1,506.99, 0 integrity_broker_reconcile exits ✅. Oct 16 bad batch: 6 simultaneous entries at open, 5 losses, net −$1,412 for day. IC fill job was dead throughout Oct 8–16 (v0.9.5 fixed Oct 16; IC gate now accumulating). v0.9.6 (Oct 16): EMAIL_ALERTS_ENABLED=false — ALL email suppressed incl. CB halts. Kelly activation likely post-Oct 16 (n≈14 in window, H24/H25 guards unmerged). H33 (PR #91) opened Oct 17: post-stop-loss entry pause, freeze classification needed. ≥4 direct pushes W43 (week 8 of governance breach). Railway worker week 19. 6 owner decisions needed. Report: reports/program/2026-W43.md.
- 2026-10-12: W42 program review — M3 clock RESET Oct 8 (v0.9.3 strategy change: LGBM 100% ensemble, owner-directed). Prior Sep 23-Oct 7 window RETIRED (exit pipeline bug: watchdog force-sold at 90 bars in profit-target mode; 22/27 exits integrity_broker_reconcile). 5 commits W42 all direct pushes: v0.9.1 (exit zombie fix + Kelly carry filter), IC retention fix (7→120d, gate now arms), v0.9.2 (bump), v0.9.3 (LGBM-only). Research: exit_mode_ab.py shows 30-bar timer PF 2.46 vs profit-target PF 1.54 (n=42,472). n=0 closed in new M3 window (1 open: SWKS). Kelly f=−0.0467 probation. Watchdog OK Oct 11. SMTP still dead. Railway worker week 17. 6 owner decisions needed. Report: reports/program/2026-W42.md.
- 2026-10-05: W41 program review — M3 clock CONFIRMED Sep 23 (EXIT_PROFIT_TARGET_MODE=ON; LITE ID 255 take_profit Oct 2 confirms live). n=18 closed (PF=5.11 noise; 11/18 exits integrity_broker_reconcile; halt-recovery contaminated — do not read as edge). 9 commits W41: v0.8.2 (rs_vwap_dev serving fix, root cause 7-session zero-trades), v0.8.3 (Kelly epoch owner-authorized), v0.8.4 (retrain OOS IC15=0.1839; freeze class pending), v0.8.5–v0.8.9 (infra/correctness), v0.9.0 (H13 halt-aware exits — live incident Sep 30, fixed Oct 1). SMTP credential expired — all alert emails dead for unknown duration. Integrity ALL GREEN Oct 5 13:25 UTC. Watchdog OK. 6 open positions. Railway worker week 16. 4 owner decisions needed. Report: reports/program/2026-W41.md.
- 2026-09-28: W40 program review — M3 Day 1 (Sep 21): n=11, entry_rank_mean=96.9 ✅ (skew fix confirmed), first stop_loss exit STX ✅ (barriers working), SNDK negative-ensemble 2nd confirmed, H15 double-batch 11 vs 6. Kelly hard-blocked EOD Sep 21 (fraction=-0.2699). Sep 22–28: 0 trades. v0.8.0 deployed Sep 23: profit-target exits (env-gated) + Kelly probe freeze fix (KELLY_PROBE_MIN_N 300→30). v0.8.1 diagnostics fix. PRs #68–71 opened (all diagnostics, freeze-exempt). Kelly rolloff ~Oct 1 — PRs #35/#51–57 must land first. Railway worker week 15. 6 owner decisions needed. Report: reports/program/2026-W40.md.
- 2026-09-21: W39 program review — ✅ v0.7.0 DEPLOYED (merged Sep 21 05:45 UTC). ROOT CAUSE DIAGNOSED AND FIXED: train/serve skew (OBV session-anchoring, WARMUP_BARS 300→1950). Entries were at ~46th pctile of model's own ranking vs top decile (measured). v0.7.0: feature pipeline v2, version guard, feature archive (99 sessions), retrained model (OOS IC15=0.1795), fail-closed sector guards (24→57 tickers), working exit barriers, functional Kelly block, entry_rank monitor. M2 RETIRED (was measuring broken infra). M3 starts today n=0. Kelly: -0.6661 → inactive 0.0 (Sep 20-21 rolloff). Integrity ALL GREEN Sep 21. W39: 0 new trades. Railway worker week 14. 6 owner decisions needed. Report: reports/program/2026-W39.md.
- 2026-09-14: W38 program review — 🔴 M2 DECLINING: n=110, PF=0.857 (was 0.926). Sep 10-11: 12 new trades 7W/5L, net -$449.58. Aug 31 losses rolled off Kelly window Sep 10 (calendar basis); bot resumed trading without H24 guard live. Sep 11: LITE -$428 at ensemble=0.191 with zero stop protection (H14 33d stale, H12 PR #29 not merged). Kelly -0.6661 (probation, recovering from -5.37). H24 deadline Sep 12 MISSED — PRs #51-54 still open; next window transition ~Sep 20-21. H25 cluster PRs #56-57 added (systemic Kelly guard: min unique days + cluster-day cap). All 110 exits via max_hold. ~30 open PRs, 0 code merges in 2 weeks. Railway worker week 13. TPM recommendation: reset M2 gate after merging H14+H15+H24+H25. Report: reports/program/2026-W38.md.
- 2026-09-07: W37 program review — 🚨 M2 GATE MISSED. Aug 31 structural defect: Kelly window-empty condition fired 12 full-size entries (2 batches of 6 = H15 daily-cap-reset signature; all max_hold = H14 stops dead). Result: 2W/10L, net -$937.85. M2 PF collapsed 1.152→0.926 (below 1.0), net +$583→-$354, T30 PF=0.182 (worst on record). Kelly crashed -0.7343→-5.3731 (deep probation). Sep 1–5: 0 new trades. Sep 7: watchdog OK, fresh ticks, 0 open positions. Desk shipped 4 H24 PRs (#51–#54) addressing Kelly boundary defect — all freeze-exempt, must merge before ~Sep 12. Total open PRs: 30 (was 20). PR #35/#36 now 26d stale — their absence caused real harm Aug 31. Railway worker week 12. Owner gate-posture decision required: PF=0.926@n=98 is a gate failure; continue window or reset after structural fixes. Report: reports/program/2026-W37.md.
- 2026-08-31: W36 program review — M2 v0.6.0: n=86 UNCHANGED (0 new trades W36, Kelly probation -0.7343). W36 (Aug 25-31): 0 closed trades — Kelly probation deadlock (was +0.2349 at W35). Probes also blocked per H21 PR #47. M2 gate ETA revised to ~Sep 8–10 (Kelly window rolls off ~Sep 4–5). Integrity Sentinel ALL GREEN Aug 31 12:25 UTC. Watchdog OK, v0.6.2, signal_loop_active, 0 errors, 0 open positions. Diagnostics: 5 tickers pass gates (CRM/WDAY/ARM/AMD/COIN) but Kelly inactive blocks sizing. No strategy code shipped — freeze intact. New PRs: #46 (H20 Kelly ETA), #47 (H21 probe_ic_debug), #48 (H22 MNST sector fix), #49 (H23 Kelly rolloff schedule). Total open PRs: 20 (was 16). Railway worker week 11 — sole CODE RED exit blocker. PR #36 (H14) and #35 (H15) now 19d stale; upgraded H14 to CRITICAL (stops must be live when Kelly recovers). Report: reports/program/2026-W36.md.
- 2026-08-24: W35 program review — M2 v0.6.0: n=86 (PF=1.152 ⚠️ BELOW GATE, WR=46.5% 40W/1T/45L, net +$583.24, exp $6.78/trade). W35 (IDs 176-212, 37 trades): 15W/22L, PF=0.535, net -$1,165.60. Aug 19 sector selloff: INTC -$371/KLAC -$328/WDC -$318/MU -$220 = -$1,222 in one day, all max_hold exits. Ex-Aug 19, W35 ≈ breakeven (+$56). Integrity Sentinel ALL GREEN Aug 24 13:25 UTC. Watchdog OK, 0 open positions. No strategy code shipped — freeze intact at v0.6.2. New PRs #41 (Gate 5c/H18 ensemble), #42 (H19 SECTOR_MAP), #43 (H18 SPY session gate — FREEZE CLASSIFICATION NEEDED), #44 (H18 Kelly diagnostics). PR #43 requires freeze classification before merge (strategy change candidate). Railway worker week 10 — sole CODE RED exit blocker. M2 gate IMMINENT: ≈14 trades remaining, ETA Aug 25–26.
- 2026-08-17: W34 program review — M2 v0.6.0: n=49 (PF=2.33, WR=51.0%, net +$1,748.84, exp $35.69/trade, 25W/23L/1T). All 49 exits via max_hold — H14 (PR #36) still unmerged, stops dead code. New trades IDs 164–175 (Aug 13–14): 8W/4L, net +$800.89, PF=4.54; CIEN +$358 (35% sub-period gross). Integrity Sentinel ALL GREEN Aug 17 13:25 UTC. Watchdog OK, 0 open positions. New PRs: #38 (H16 session-boundary cap, needs freeze classification), #39 (H17 diagnostic fix). No strategy code shipped — freeze intact. Railway worker week 9 — sole CODE RED exit blocker. All 13 hypotheses blocked.
- 2026-08-13: Nightly review — M2 v0.6.0: n=37 (PF=1.87, WR=47.2%, net +$947.95). All 37 exits via max_hold — root cause: SL/trail/TP floors are 3.6× too wide for 30-bar holds (H14 in PR #36 addresses). Trailing-30: PF=2.03, WR=43.3%. Integrity Sentinel ALL GREEN Aug 12. Kelly mode: normal, fraction=0.2349. JNJ anomaly: ID 163 BUY with ensemble_signal=-0.0238. PRs #35 (H15) and #36 (H14) open, freeze-exempt. Merge order: chore/rnd-log-aug13 first (avoids conflict), then #35/#36. Railway worker week 8 — sole CODE RED exit blocker.
- 2026-08-10: W33 review — halt lifted (Aug 6), MSCI zombie closed (Aug 10) via v0.6.2 (universe-rotation exit bug). v0.6.2 revealed portfolio_heat blind spot ($12.6k / 12.9% deployed and invisible during zombie). M2 v0.6.0: n=16, PF=2.02 (noise). Railway worker week 7 — sole CODE RED exit blocker. Decisions outstanding: Railway worker (CRITICAL), halt-aware exits PRs #31/#32 (HIGH), PR #25/#27 merge (MED).
- 2026-08-03: W32 review — bot halted (Jul 28), M2 reset (v0.6.0), Railway week 6. Sentinel CRITICAL (stale_open_rows all 6 positions). H10 marked superseded by v0.6.0. H5/H7 flagged for re-scoping. 2 CRITICAL owner decisions outstanding: lift halt + Railway worker.
- 2026-08-02: v0.6.0 MAJOR — max_hold 390→30 (research: IC@390=0.004, edge gone 26x past training horizon). PF@30=4.55 vs 0.54@390 OOS. M2 clock reset. v0.6.1: resume-persistence fix. Sentinel CRITICAL: stale_open_rows (MSCI/AMAT/TSLA >5d). Bot still halted.
- 2026-07-28: Integrity exit criterion MET (Day 5/5 clean). v0.5.4 durable risk state deployed (max_drawdown was 0.00% anchored; true DD 6.66%). v0.5.5 peak equity fix deployed. CODE RED still active — Railway worker (data_run criterion) outstanding 4 weeks.
- 2026-07-27: W31 review — M2 off-track (PF 0.741@n=32); v0.5.0 LGBM classification flagged; CODE RED Day 4/5
- 2026-07-20: CODE RED declared; Integrity Sentinel + Principal Skeptic onboarded
- 2026-07-13: Hard freeze at v0.4.4; TPM+PM personas onboarded
- 2026-07-15: W29 weekly review — freeze confirmed; 3 owner decisions escalated
- 2026-07-20: W30 weekly review — 403 CRITICAL (day 8); Railway worker CRITICAL (week 2)
- 2026-07-10: PR-only governance; risk controls never weakened (manifesto)
- 2026-07-11: H5 must be signal-conditional (unconditional 3-day holds = −493bps, June backtest)
- 2026-07-13: Owner approved H5+H3 deploy ahead of data runs (paper = lab)
- 2026-12-21: W52 program review — M3 n=52 (Nov 18–Dec 18): PF=0.871 NOISE (strategy-only 0.697), WR=46.2%, net −$522, expectancy −$10.05, max DD $2,074. Entry drought: 2 trades since Dec 10. Freeze intact, 0 direct pushes. H48 (PR #144) REJECTED by PM — single-day motivated strategy change. Railway worker week 29. Report: reports/program/2026-W52.md.
- 2026-12-28: W53 program review — M3 n=57 (Nov 18–Dec 27): PF=0.927 NOISE (strategy-only 0.76, n=50), WR=49.1%, net −$300, expectancy −$5.27, max DD $2,074. Drought ended; half-day session_close gap found (H51). Freeze intact, 0 direct pushes. Railway week 30. Live API denied from cloud; data from live-snapshot Dec 27 12:46 UTC.
