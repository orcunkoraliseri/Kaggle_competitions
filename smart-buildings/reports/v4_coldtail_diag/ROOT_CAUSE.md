# V4 Cold-Tail Regression — DEV Root-Cause Diagnosis (`proc_shift/b2_fairbanks_m15k`)

- **Holdout Hygiene:** Strictly DEV-only (`assert_scenarios_safe` enforced; `0` touches to `conf-15` or `audit-18`). Frozen `src/sb_ctrl/`, `src/sb_ctrl_v3/`, and `src/sb_ctrl_v4/` untouched.
- **Triggering Context:** Stage 4D returned `NO_V4_SUBMISSION` because both `P_V4_Clean_Full` (`5.620 K`) and `F_V4_PurePhysics` (`5.630 K`) hit `0.101% >5K` on `building_train_1/fairbanks_1` (vs V3 `4.560 K`), paralleling Stage 4C DEV `proc_shift/b2_fairbanks_m15k` (`3.173% -> 5.513% / 6.282%`).

## 1. 8-Config Single-Factor Factorial (`8,640` steps, `reports/v4_coldtail_diag/b2_fairbanks_m15k_factorial.json`)

| Config | MAE | `>5K` (`occ=3,120`) | `Δ >5K` steps | `wK` | `room_26 / room_57 / room_84` |
|---|---:|---:|---:|---:|---|
| `V3_Anchor` | `0.023787` | `3.173%` (`99`) | `0` | `8.06 K` | `32 / 47 / 20` |
| `V4_OnlyArrHold` | `0.023641` | `3.237%` (`101`) | `+2` | `8.06 K` | `34 / 47 / 20` |
| `V4_OnlyEdge` | `0.023595` | `3.269%` (`102`) | `+3` | `8.06 K` | `34 / 47 / 21` |
| **`V4_OnlyTsa`** | `0.023801` | **`4.071%` (`127`)** | **`+28`** | `8.09 K` | `31 / 71 / 25` |
| **`V4_OnlyFlowTret`** | `0.023518` | **`5.160%` (`161`)** | **`+62`** | **`8.21 K`** | `37 / 103 / 21` |
| `V4_NoTsa` | `0.023502` | `5.192%` (`162`) | `+63` | `8.26 K` | `36 / 105 / 21` |
| `V4_PurePhysics` | `0.023587` | `5.513%` (`172`) | `+73` | `8.22 K` | `33 / 115 / 24` |
| `V4_Clean_Full` | `0.023489` | `6.282%` (`196`) | `+97` | `8.22 K` | `32 / 136 / 28` |

## 2. Exact Mechanism (`step=298`, `ch=6.833`, `AHU 6`, `room_57`, `V=85`, `K=9`)

- `room_57` is at `ta = 288.60 K` (`15.4 °C`), `tf = 286.23 K` (`13.1 °C`, `-7.77 K` below `294.0 K`), while the other 9 zones on AHU 6 sit at `20.3–21.2 °C`.
- `V4_Clean_Full` **shut AHU 6 completely `OFF` (`on=0/1, P=0, d=0.10, rh=0.00`)**, plunging `room_57` to **`285.78 K` (`-8.22 K`)**. Note `V3_Anchor` has the exact same latent bang-bang bug (shutting AHU 6 `OFF` at `s=270`, `tz=277.89 K`, and `s=327`, `tz=285.94 K`).
- **1-Step Knife-Edge Comparison (`lam_e_rec = 1.613e-7`, `lam_rht_rec = lam_rht = 7.796e-8`, `lambda_m[room_57] = 0.0`):**
  - `OFF (c=0)`: `reg_off = 0.010150` (`e_cost = 0`, `rht_cost = 0`).
  - `ON (P=200 Pa)` with V3 biased `AreaTret` (`292.83 K` -> `T_sa = 276.76 K`): `qr_sum = 38.10 kW`, `reg_on = 0.007071`, `e_cost = 0.000117`, `rht_cost = 0.002971` -> **`TOT_ON = 0.010159` (`+0.000009` knife-edge!)**.
  - `ON (P=200 Pa)` with V4 true `FlowTret` (`291.32 K` -> `T_sa = 275.70 K`): `qr_sum = 39.70 kW`, `reg_on = 0.007071`, `e_cost = 0.000118`, `rht_cost = 0.003095` -> **`TOT_ON = 0.010284` (`+0.000134` -> flips `OFF`!)**.

## 3. Why It Happened (Latent V2/V3 Bug Amplified by Accurate V4 Physics)

1. **Both `FlowTret` and `TsaEchoFix` are physically right** — removing V3's optimistic `AreaTret` (`-0.000124` artificial reheat discount) merely pushed a latent 1-step bang-bang knife-edge over zero.
2. **Myopic 1-step ON/OFF switching ignores multi-step 2R2C compounding:** At `ch=6.833`, `lambda_m` is `0.0` and `lam_rht_rec` equals undiscounted `lam_rht`, so the controller compares 1-step comfort relief (`0.003079`) against instantaneous 1-step reheat (`0.003095`) and ignores how shutting OFF drops `t_air`/`t_mass` further into the `(dev - 5)^2` quadratic cliff over subsequent steps.
3. **Important MAE-vs-Tail Nuance:** On infeasible `-34 °C` `b2_fairbanks_m15k`, `V4_OnlyFlowTret` actually *improved* 30-day MAE (`0.023787 -> 0.023518`, `-1.13%`) by shedding `~16 kW` of parasitic reheat across 9 healthy rooms when `room_57` cannot reach `21 °C` even at max reheat (`25 kW`, `308.15 K`).

## 4. Clean V5 Hypotheses (Test Strictly on DEV Before Any Holdout)

1. **H1 — Multi-Step (`H=6..12`) ON-vs-OFF Switch Guard:** Whenever `best_c == 0` and any zone on AHU `k` has `t_free < zlo - 0.5` (or `> 2.5 K` cold/hot deficit), run a cheap 2-row (`OFF` vs `best_on`) `Graph-2R2C` rollout over `H=6..12` steps before allowing shutoff — keeping AHU ON when multi-step quadratic regret outweighs multi-step reheat+fan cost, while still shedding truly infeasible corner zones.
2. **H2 — Tail-Aware Recovery / `>5K` Anti-Shutoff Floor:** Discount `lam_rht_rec` smoothly or veto `c=0` when `dev_off > 3.0 K` (`<= 5.0 K` feasible band), preventing unnecessary `4.5 K -> 5.6 K` bang-bang plunges in cold-feasible buildings.
3. **H3 — Check `lam_rht` / `lambda_m` Consistency & Other `wK` Jumps (`denver_3`, `phoenix_1`, `atlanta_1`):** Confirm whether the same 1-step `ON <-> OFF` flip explains the `+0.5..+0.9 K` `wK` jumps in mild/hot DEV scenarios too.
4. **Honest Strategic Check:** Even a perfect V5 fix over V4 addresses tail safety and marginal bang-bang loss (likely `~0.00985–0.00995` Public LB vs `#1 = 0.00814`), so weigh effort vs. a larger clean-sheet control upgrade or the `$15,000` OpenReview paper track (`Jan 15, 2027` deadline).
