# Stage 4A.1 Wave 1 Forensic Autopsy & Real-`sbsim` Falsification Lab (`2026-12-17`)

**Status:** Stage 4A.0 (`PASS 8/8`, `0.000000%` billing parity) + Stage 4A.1 Wave 1 (`88/88` full `8,640`-step detached GCE episodes) + `52` targeted local real-`sbsim` falsification rollouts **COMPLETE**.  
**Anchor (`L0_V3`):** Frozen V3 Slot A (`d08_g100_L5s2_253`, `code_hash = 238f96383688d7e3`, Kaggle Ref **`59971136`**, Public LB **`0.01000`**, `Rank #757 / 1,156`).  
**Zero Holdout Leakage:** `conf-15` and `audit-18` remain 100% untouched; `src/sb_ctrl/` and `src/sb_ctrl_v3/` remain 100% immutable.

---

## 1. Stage 4A.1 Wave 1 (`88/88` GCE Episodes) — Root-Cause Autopsy

The cloud-detached GCE worker (`sb-v4-stage4a1-wave1`, `c2d-highcpu-32`, `us-central1-a`) completed all `88/88` full 30-day episodes (`~39 min`, `~$0.65`) and self-deleted cleanly (`0` active VMs). Raw cumulative outputs are archived in [`oracle_bound.md`](oracle_bound.md) and [`oracle_bound.json`](oracle_bound.json).

### 1.1 Four Implementation Bugs in `waterfall_policy.py` That Poisoned the Cumulative Table
1. **`L1_StartLate_Full` Poison Pill (`+4.09%` across all 6 boiler scenarios, including cooling-only `phoenix_6` `+3.36%` and `singapore_4` `+0.74%`):**
   - [`waterfall_policy.py`](../../scripts/v4_stage4a/waterfall_policy.py#L928-L935) replaced V3's gentle convex pre-conditioning ramp with an immediate full-target step (`zlo_now = zlo_c`, `zhi_now = zhi_c`, `occ_w = 1.0`), while [`L562`](../../scripts/v4_stage4a/waterfall_policy.py#L562) only delayed heating by `wait_steps = 3` (15 min) and left cooling wake times unchanged.
   - Result: mean blower power jumped **`+33.5%` (`1,009 -> 1,347 W`)** and mean gas rose **`+4.9%` (`27,477 -> 28,825 W`)**, poisoning every downstream rung `L1..L5`.
2. **Hard `165 kW` ASHP Clamp Froze `v2_ashp_fairbanks` (`+190.45%`, `>5K = 8.35%`, `wK = 13.81 K`):**
   - [`v3_census.json`](v3_census.json) revealed that `v2_ashp_fairbanks` physically requires up to **`721.7 kW`** of heating (`755` steps `> 180 kW` under normal `L0_V3`, `8,619 kWh` unbilled vs `31,102 kWh` billed; `v2_ashp_atlanta` has `59` steps up to `344 kW`). Hard-clamping total reheat to `165 kW` at [`waterfall_policy.py`](../../scripts/v4_stage4a/waterfall_policy.py#L1174-L1191) made it physically impossible to keep the building warm in `-35 °C` weather.
   - *Design Fix:* Never intentionally spike `> 180 kW` to exploit unbilled heat (cap discretionary pre-heat / pre-charge / staggered non-deficit bursts), but **never starve active occupied comfort load** when physical building heat loss exceeds `180 kW`.
3. **`L2b_Occupied_AHU_PWM` Reused V3's Inactive `L3` Flag (`O_off = 0.4% -> 0.5%`):**
   - Wave 1 only turned on `enable_l3_200pa_duty_cycle=True` (`pulse_200pa_depth_k=0.22`), which barely fired; furthermore, `AirHandlerSystem` aggregates blower power across all AHUs, masking per-AHU staggered OFF steps.
4. **`L3_Econ_ASHP_Arbitrage` Pre-Cooled Heating Mornings in Denver (`+9.8%` on `denver_3`):**
   - [`waterfall_policy.py`](../../scripts/v4_stage4a/waterfall_policy.py#L760-L765) triggered `r = 0` morning pre-cooling whenever `fut_max > 289.5 K` (`16.3 °C`!), chilling Denver slabs on spring/autumn heating days and burning extra boiler gas.

### 1.2 Clean Signals Still Extracted Directly from Wave 1 (`88/88`)
- **`L1a_Hygiene_TankDrain` on `tune_fast-6` (6 standard boiler scenarios):** **`6/6` wins**, mean paired delta **`-0.21%`** (`-0.07%` to `-0.40%`: `atlanta_1 -0.40%`, `fairbanks_8 -0.32%`, `phoenix_6 -0.21%`, `singapore_4 -0.16%`, `fairbanks_2 -0.09%`, `denver_3 -0.07%`), confirming Claude Opus 5.5's `< 0.3%` tank-drain bound.
- **`L1b_OmniDep` vs `L1_StartLate_Full` (cancelling the `L1` bug — `8/8` wins!):**
  - `atlanta_1`: **`-7.78%`** (reaching `-2.51%` vs `L0_V3` net despite `L1` bug!)
  - `denver_3`: **`-6.58%`** (reaching `-3.42%` vs `L0_V3` net!)
  - `fairbanks_2`: **`-3.24%`** | `fairbanks_8`: **`-3.15%`** | `phoenix_6`: **`-1.60%`** | `singapore_4`: **`-0.60%`** | `v2_ashp_atlanta`: **`-13.64%`** | `v2_ashp_fairbanks`: **`-16.20%`**.
- **`L5_Clairvoyance` vs `L1_StartLate_Full`:** Added `-1.9%` to `-8.5%` (`atlanta_1 -8.51%`, `fairbanks_2 -5.94%`, `fairbanks_8 -5.41%`, `phoenix_6 -1.91%`).

---

## 2. Local Real-`sbsim` Falsification Lab (`52` Isolated Rollouts)

To eliminate cumulative cross-contamination and test each mechanism cleanly in authentic `sbsim` (`3–5` days per rollout), we ran `52` isolated single-lever rollouts across `atlanta_1`, `denver_3`, `fairbanks_2`, `fairbanks_8`, `phoenix_6`, and `singapore_4`.

### 2.1 Master Empirical Scoreboard (Real `sbsim` vs Theoretical Pre-Design Claims)

| Mechanism Tested in Real `sbsim` | Pre-Design Claim | Exact Real-`sbsim` Measurement | Verdict |
|---|---:|---|---|
| **Occupied Heating AHU PWM (`Strict50`, true `O_off = 49.4%` on `atlanta_1` 3d)** | `-3%` to `-12%` | `Strict50_0.35`: `MAE +98%` (`P 50×` worse, `gas -2.7%` only by freezing rooms). **`Strict50_0.60`: `gas +3.0%` (`9672 -> 9962 W`), `E+C +2.1%`, `P 39×` worse, `MAE +79%`!** `Pure200_1_1`: `+8.0%..+9.8%` (`TRUE_Ooff = 5–6%`). | **FALSIFIED** (slab `5 W/m²K` sink + `308.15 K` headroom + ON-step `P_stat` surge!) |
| **Occupied Cooling AHU PWM (`singapore_4` 2d)** | `-11.5%` part-load | `CoolPWM_1_1`: **`+9.18%`** (`ac 10.7 -> 11.7 kW`, `fan 706 -> 879 W`, `O_off = 0%`); `CoolPWM_1_2`: **`+9.12%`**. | **FALSIFIED** (multi-zone asynchronous drift blocks OFF!) |
| **Frontier `1.0x` Weights & `0.00 K` Margins (`A4`)** | `-1.5%` to `-5.0%` | `atlanta_1`: `1.0x/m04 = +0.10%`, `1.0x/m00 = +1.47%`, `1.2x/noAd = +2.73%`. `phoenix_6`: `CoolMargin_00_noAD = +3.56%` (`P 3.8×` worse). | **FALSIFIED** (linear comfort slope `0.12/K` is `5×` steeper than energy!) |
| **Morning Start-Late Heating (`atlanta_1` 5d vs `fairbanks_8` 3d, keeping V3 convex ramp)** | `-2.5%` to `-4.8%` | `atlanta_1`: `0.65x = +0.15%`, `0.45x = +1.38%`, `0.30x = +2.59%` (`gas` only `-1.0%`). **`fairbanks_8`: `0.75x = -0.77%`, `0.55x = -1.27%` (`0 >5K`, `-839 W` gas!), `0.35x = -0.38%`, `0.20x = +0.78%`.** | **MIXED — REAL `~-1.0%..-1.3%` ON DEEP-COLD HEAVY PREHEAT ONLY** |
| **Morning Start-Late Cooling (`phoenix_6` 3d)** | `-1%` to `-3%` | `CoolPre_Late` (`0.35x`): **`+5.16%`** (`ac -3.7%`, but `P -0.00014 -> -0.00082`). | **FALSIFIED** |
| **High `T_hw = 348 K` (`C_kink` headroom boost on Fairbanks 3d)** | `-3.0%` to `-5.6%` | `fairbanks_2`: **`+0.12%`**; `fairbanks_8`: **`+0.80%`** (V3 `_evaluate_all_ahus_v3` already implements `g_peak` / `C_kink`, `35 °C` target, and `(2-r)` fan!). | **FALSIFIED** (V3 already optimal here!) |
| **Omniscient Empty-Room Control (`OmniDep`, `atlanta_1` 5d)** | `-3.7%` to `-5.8%` | **`OmniDep_Full = -6.55%`** (`0 >5K`, `gas -6.7%`, `fan -12.6%`): **`AM_only (06–12) = -3.85%`**, **`PM_only (12–19) = -2.74%`**, **`AHU_only = -0.23%`** (`96%` comes from per-zone release!). | **CONFIRMED #1 ORACLE LEVER (`-3.2%..-7.8%` across buildings)** |
| **Causal `70 W` Per-Zone Occupancy Tomography (exact lag cracked!)** | `-2.2%` to `-3.7%` (`0.1%` FPR) | **Exact lag discovered:** `obs[k][NUM_OCCUPANTS]` updates at `lag = +1` (`284/284 = 100%`), while `obs[k+1][T_z]` carries the `±70 W` pulse driven by `act[k-1]` (`+52.3 W / -49.8 W` median vs `6.09 W` MAD = **`8.6×` SNR**, raw Top-1 dep `77.4%`, arr `66.3%`). **Closed-loop:** 1-step Bayes (`81%` prec) `+69.5%`; fixed `za=2` + 2-step rebound check (`96.3%` prec / `12.5%` rec on `atlanta_1` -> `+7.76%`; **`99.2%` prec / `11.4%` rec on `fairbanks_8` -> `+0.35%`**!). | **UNSOLVED CAUSAL BOTTLENECK** (`za=2` + `12%` absentees + `0.6/N_t` cliff requires `>= 99.9%` prec & higher recall!) |
| **`L0_V3` Blind-Building Transfer (`floor_plan` & `zone_map` stripped = `NoFP`)** | `+1.7%` to `+2.8%` (`Shieh & Fu`) | **`atlanta_1 = +10.41%` (`P 5.7×` worse!)**, **`fairbanks_8 = +3.72%` (`P 4.6×` worse!)**, **`denver_3 = +2.70%`**, `phoenix_6 = -0.04%`. | **MAJOR HIDDEN-TEST LEAK IN V3!** |

### 2.2 X-Ray of `L0_V3` (`0.01000` Public LB) on Dominant Scenarios (`2` Days)
| Scenario (`tune_fast-6` Score Weight) | `OCC` Power (`gas / ac / fan`) | `PRE` Steps & Power | `P_stat` (`med / p90`) | `rec` | `SAT` | `Damper` (`med / <=0.12`) | `T_air` (`p10 / med / p90`) | `fight` |
|---|---|---|---|---:|---:|---|---|---:|
| **`fairbanks_8` (`40.4%` weight)** | `63.7 kW / 0 / 1.0 kW` | `37 st`: `130.6 kW / 0 / 1.6 kW` | `200 / 200 Pa` | `1.00 (0.70)` | `305.0 K` | `0.10 / 57.8%` | `294.09 / 294.22 / 295.32 K` | `0` |
| **`phoenix_6` (`13.7%` weight)** | `0 / 70.3 kW / 3.7 kW` | `37 st`: `0 / 55.2 kW / 3.8 kW` | `200 / 200 Pa` | `1.00 (0.70)` | `285.0 K` | `0.20 / 23.9%` | `296.66 / 296.83 / 296.89 K` | `0` |
| **`singapore_4` (`10.3%` weight)** | `0 / 38.2 kW / 2.4 kW` | `10 st`: `0 / 16.6 kW / 2.4 kW` | `200 / 200 Pa` | `1.00 (0.70)` | `285.0 K` | `0.15 / 32.3%` | `296.28 / 296.81 / 296.89 K` | `0` |

---

## 3. The Core Scientific Paradox Requiring Post-Wave-1 IMP Arbitration

1. On `fairbanks_8`, `phoenix_6`, and `singapore_4` (`64%` of `tune_fast-6`, and `fairbanks_2+8` alone is `61%`), `L0_V3` is **already** sitting at the physical actuator floors (`P_stat = 200 Pa`, `rec = 0.70`, `fight = 0`, `C_kink` + `35 °C` + `(2-r)` already built into `switched_mpc_v7.py`, `comf = 0.4%–2.3%`).
2. Even combining **100% OMNISCIENT** per-zone occupancy (`~-3.8%` mean) + Fairbanks Start-Late (`~-1.0%`) + Tank Drain (`-0.2%`) yields only `~-5.0%` (`0.01000 -> ~0.00950`), matching published Round 1/2 leaders (`EDITH = 0.00947`, `Shieh & Fu = 0.00961`, `Rudra = 0.00968`).
3. **Yet on the live Kaggle Leaderboard (`2026-12-16`, `1,156` teams), `115` teams beat `0.00897` (`-10.3%`), `57` beat `0.00877` (`-12.3%`), `11` beat `0.00854` (`-14.6%`), and `#1` sits at `0.00814` (`-18.6%`).**
4. We have created [`Prompt/v4_post_wave1_imp_evaluator.md`](../../Prompt/v4_post_wave1_imp_evaluator.md) to convene our independent repo-aware IMP panel (`Claude Opus 5.5`, `Gemini 4 Carbon`, `DeepSeek`) specifically to resolve this paradox and lock the exact Wave 1b + `src/sb_ctrl_v4/` architecture before writing production V4 code.
