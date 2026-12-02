# Speed HPC Job Ledger (ClimX)

Account: `chachemv` / `o_iseri` | Live Limits: `cpu=32, gres/gpu=4` | Partition: `ps` (`-t 7-00:00:00`)

| JobID | Name | State / Action | Resources | Purpose | Notes |
|---|---|---|---|---|---|
| `1740633` | `climx_setup` | `COMPLETED` (`0:0`, `00:02:10`) | 4 CPU, 16G RAM | Clone `IPL-UV/ClimX` (`142de09`), `uv sync` Py3.11 + `torch 2.6.0+cu124` | Log: `/speed-scratch/o_iseri/climx/logs/climx_setup_1740633.out` |
| `1740634` | `climx_hf_dl` | `COMPLETED` (`0:0`, `00:20:37`) | 4 CPU, 16G RAM | Download `isp-uv-es/ClimX` `full/` (~171.45 GB) + verify `.nc` | `full_data_manifest.json` verified (19:21) |
| `1740641` | `climx_cache` | `COMPLETED` (`0:0`, `03:57:20`) | 8 CPU, 96G RAM | Build per-var float32 memmaps, `monthly_stats`, thresholds, GT indices | Empty `.err`; full cache ready |
| `1740665` | `climx_qdm_stats` | `COMPLETED` (`0:0`, `01:09:35`) | 12 CPU, 64G RAM | Full aerosol audit, 365-day DOY clim, DOY-deseasonalized QDM stats | Empty `.err`; DOY clim + all QDM stats ready |
| `1740666` | `climx_famA` | `CANCELLED` | 12 CPU, 64G RAM | Replaced by 96G `climx_famA_v2` (`1740727`) | Cancelled cleanly before execution |
| `1740667` | `climx_famB_gpu` | `CANCELLED` | 8 CPU, 1 A100, 64G | Replaced by OOM-safe 96G `climx_famB_gpu` (`1740728`) | Cancelled cleanly before execution |
| `1740716` | `climx_famA_v2` | `CANCELLED` | 12 CPU, 64G RAM | Replaced by 96G `climx_famA_v2` (`1740727`) | Cancelled cleanly before execution |
| `1740717` | `climx_famC` | `CANCELLED` | 12 CPU, 64G RAM | Replaced by 96G `climx_famC` (`1740729`) | Cancelled cleanly before execution |
| `1740727` | `climx_famA_v2` | `OUT_OF_MEMORY` (`00:16:10`, 96G) | 12 CPU, 96G RAM | Full `192x288` Family A v2 (`M=80`) | Pre-streaming full-86yr `daily_m` (~48.6 GB) pushed RSS to 96G; fixed via year-by-year streaming (`0.57 GB`) |
| `1740728` | `climx_famB_gpu` | `CANCELLED` | 8 CPU, 1 A100, 96G | Replaced by streaming `climx_famB_gpu` (`1741792`) | Cancelled before entering synthesis OOM |
| `1740729` | `climx_famC` | `CANCELLED` | 12 CPU, 96G RAM | Replaced by streaming `climx_famC` (`1741794`) | Cancelled cleanly |
| `1740730` | `climx_phase4` | `CANCELLED` | 12 CPU, 96G RAM | Replaced by fold-inverted streaming `climx_phase4` (`1741795`) | Cancelled cleanly |
| `1741791` | `climx_famA_v2` | `CANCELLED` (`01:03:51`, 92.2G) | 12 CPU, 96G RAM | Replaced by zero-mmap pool-grouped `1742331` | Linux `mmap_mode="r"` page-cache RSS hit 92.2G |
| `1741792` | `climx_famB_gpu` | `CANCELLED` (`01:03:51`, 73.1G) | 8 CPU, 1 A100, 96G | Replaced by `bfloat16` lazy-QDM `1742332` | Upgraded host tensor + seek-based batch synthesis |
| `1741794` | `climx_famC` | `CANCELLED` | 12 CPU, 96G RAM | Replaced by `1742333` | Cancelled cleanly |
| `1741795` | `climx_phase4` | `CANCELLED` | 12 CPU, 96G RAM | Replaced by `1742337` | Cancelled cleanly |
| `1742331` | `climx_famA_v2` | `RUNNING` (`speed-42`, `02:29:09`, `MaxRSS 78.4G`) | 12 CPU, 96G RAM | Zero-mmap pool-grouped Family A v2 (`ghg2`, `alpha=50`, `M=80`) | Exact `0.0` disk parity; `oof_famA_v2_ssp126.npz` (`4.9G`) saved, empty `.err` |
| `1742332` | `climx_famB_gpu` | `RUNNING` (`speed-42`, `02:29:09`, `MaxRSS 68.9G`) | 8 CPU, 1 A100 `2g.20gb`, 96G | `bfloat16` Family B v2 PeriodicResUNet (`ghg2`, 25 ep, `M=60`) | Both seeds trained (`2455s`, `2521s`); `oof_famB_v2_ssp126.npz` (`4.9G`) saved, empty `.err` |
| `1742333` | `climx_famC` | `PENDING` (`afterok:1742331`) | 12 CPU, 96G RAM | Zero-mmap pool-grouped Family C (`ghg2`, `24 EOFs`, `M=60`) | Exact `0.0` disk parity; reads each pool year once |
| `1742337` | `climx_phase4` | `PENDING` (`afterok:1742332:1742333`) | 12 CPU, 96G RAM | Phase 4 7-point simplex `M=40` + `M=80` CONFIRM/AUDIT + `M=100` final parquets | Includes 5-realization full 7-variable spot audit |
