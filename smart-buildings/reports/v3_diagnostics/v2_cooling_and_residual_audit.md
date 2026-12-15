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
      "id": "28e3ae77",
      "cell_type": "markdown",
      "source": "# Stage 3A Diagnostic \u2014 V2 Cooling/OA, Lone-Zone Trigger & J14 Residual Audit\n\n- **Scenarios:** `6` (`tune_fast`)\n- **Mean MAE vs 0:** `0.008757`\n\n## 1. Per-Scenario Score, Cooling/Heating OA & Lone-Zone Triggers\n\n| Scenario | MAE | >5K (%) | wK | Heat OA% (Min200%) | Cool OA% (Min200%) | Cool MinDmp% | 0-OOB AHU% | <=2-OOB AHU% | 0-OOB CE% |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n| `building_train_2/fairbanks_2` | `0.01061` | 0.13% | 5.97 | 65.3 (34.1) | \u2014 | \u2014 | 74.1% | 92.1% | 16.1% |\n| `building_train_2/phoenix_6` | `0.00735` | 0.00% | 1.79 | \u2014 | 22.2 (10.3) | 16.7% | 93.8% | 96.7% | 73.7% |\n| `building_train_5/denver_3` | `0.00367` | 0.00% | 2.32 | 44.7 (28.4) | 12.0 (4.9) | 67.2% | 71.9% | 90.9% | 35.1% |\n| `building_train_5/singapore_4` | `0.00564` | 0.00% | 0.75 | \u2014 | 12.7 (6.5) | 10.4% | 90.6% | 94.8% | 69.5% |\n| `building_train_8/atlanta_1` | `0.00428` | 0.00% | 1.19 | 45.7 (29.7) | 0.0 (0.0) | 49.5% | 84.1% | 97.7% | 32.7% |\n| `building_train_8/fairbanks_8` | `0.02098` | 0.00% | 4.47 | 45.1 (18.8) | \u2014 | \u2014 | 74.9% | 92.3% | 29.4% |\n\n## 2. `CalibratedObserverV2` 1-Step Prediction Residuals (K) & `E_wall` Coupling\n\n| Scenario | V | Edges | All RMSE (MBE) [K] | Perim RMSE [K] | Core RMSE [K] | Morning 06-09 RMSE [K] | `E_wall` Corr `r` |\n|---|---:|---:|---:|---:|---:|---:|---:|\n| `building_train_2/fairbanks_2` | 85 | 202 | 0.110 (+0.000) | 0.118 | 0.100 | 0.136 | +0.003 |\n| `building_train_2/phoenix_6` | 85 | 202 | 0.059 (-0.000) | 0.071 | 0.040 | 0.096 | +0.044 |\n| `building_train_5/denver_3` | 79 | 165 | 0.072 (+0.000) | 0.069 | 0.081 | 0.119 | +0.012 |\n| `building_train_5/singapore_4` | 79 | 165 | 0.051 (-0.000) | 0.054 | 0.040 | 0.117 | -0.005 |\n| `building_train_8/atlanta_1` | 30 | 58 | 0.091 (+0.000) | 0.094 | 0.074 | 0.111 | -0.011 |\n| `building_train_8/fairbanks_8` | 30 | 58 | 0.201 (+0.001) | 0.202 | 0.194 | 0.110 | +0.000 |",
      "metadata": {}
    }
  ]
}