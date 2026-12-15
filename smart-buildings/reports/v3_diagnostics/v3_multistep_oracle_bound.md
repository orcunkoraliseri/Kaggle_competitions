{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "jupytext": {
      "notebook_metadata_filter": "-all",
      "cell_metadata_filter": "-all",
      "text_representation": {
        "extension": ".md",
        "format_name": "markdown"
      }
    },
    "kernelspec": {
      "name": "python3",
      "language": "python",
      "display_name": "Python 3 (ipykernel)"
    }
  },
  "cells": [
    {
      "id": "7a5fcd0c",
      "cell_type": "markdown",
      "source": "# Stage 3A Multi-Step Graph-2R2C Oracle Bound (`tune_fast`)\n\n- **Actual `sbsim` V2 Mean MAE:** `0.008757`\n- **Surrogate V2 Replay Mean MAE:** `0.010594`\n- **Out-of-Sample Surrogate RMSE:** `1-step = 0.080 K` (`decoupled = 0.087 K`), `12-step (1h) = 0.218 K` (`decoupled = 0.261 K`)\n\n## 1. Lever-by-Lever Mean Headroom vs Surrogate-V2 Replay\n\n| Oracle Mode | Mean MAE | Delta vs Surrogate-V2 | Gate 3A (`<= -1.5%`) |\n|---|---:|---:|---|\n| `v2_replay` | `0.010594` | `0.00%` | Anchor |\n| `O1_shallow_pulse_coast` | `0.030436` | `+187.30%` | BELOW_GATE |\n| `O2_exact_weights_microshed` | `0.046723` | `+341.04%` | BELOW_GATE |\n| `O3_optimal_morning_ramp` | `0.036367` | `+243.29%` | BELOW_GATE |\n| `O4_holiday_empty_exact` | `0.011611` | `+9.60%` | BELOW_GATE |\n| `O5_combined_multistep_floor` | `0.032804` | `+209.65%` | BELOW_GATE |\n\n## 2. Per-Scenario Out-of-Sample Calibration & Oracle Breakdown\n\n| Scenario | `h1` RMSE (Graph/Dec) [K] | `h12` RMSE (Graph/Dec) [K] | `O1` Pulse | `O2` MicroShed | `O3` MornRamp | `O4` Empty | `O5` Combined |\n|---|---:|---:|---:|---:|---:|---:|---:|\n| `building_train_2/fairbanks_2` | 0.072/0.088 | 0.211/0.312 | +152.48% | +373.63% | +245.61% | +5.93% | +194.70% |\n| `building_train_2/phoenix_6` | 0.051/0.055 | 0.164/0.183 | +12.51% | +28.42% | +17.75% | +27.92% | +13.59% |\n| `building_train_5/denver_3` | 0.080/0.084 | 0.237/0.256 | -45.35% | -5.33% | -19.91% | +0.11% | -44.62% |\n| `building_train_5/singapore_4` | 0.045/0.046 | 0.124/0.130 | +6.83% | +17.72% | +9.76% | +50.19% | +7.08% |\n| `building_train_8/atlanta_1` | 0.073/0.077 | 0.234/0.266 | -12.80% | +45.86% | +17.23% | -3.28% | -10.64% |\n| `building_train_8/fairbanks_8` | 0.162/0.173 | 0.336/0.418 | +412.97% | +663.31% | +493.21% | +1.48% | +447.74% |",
      "metadata": {}
    }
  ]
}