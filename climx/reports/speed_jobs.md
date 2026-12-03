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
| `1742331` | `climx_famA_v2` | `CANCELLED` (`04:27:00`, `MaxRSS 90.58G`) | 12 CPU, 96G RAM | Replaced by fused Numba kernel `1742983` | Fold 1 took >4.3h with `MaxRSS` climbing toward 96G; fused kernel cuts synthesis >15x & removes 11-14 GB `buf` |
| `1742332` | `climx_famB_gpu` | `CANCELLED` (`04:27:00`, `MaxRSS 68.88G`) | 8 CPU, 1 A100 `2g.20gb`, 96G | Replaced by fused Numba + cached-OOF `1742984` | `oof_famB_v2_ssp126.npz` (`4.9G`) preserved & verified on disk |
| `1742333` | `climx_famC` | `CANCELLED` | 12 CPU, 96G RAM | Replaced by fused Numba `1742985` | Cancelled cleanly before start |
| `1742337` | `climx_phase4` | `CANCELLED` | 12 CPU, 96G RAM | Replaced by fused Numba `1742986` | Cancelled cleanly before start (avoids 70h+ runtime & `M=100` `buf` OOM) |
| `1742983` | `climx_famA_v2` | `CANCELLED` | 12 CPU, 96G RAM | Fused pixel-parallel Family A v2 (`ghg2`, `alpha=50`, `M=80`) | Replaced after L1 cache layout + `float32` peak memory fix (`56s/fold` vs `25m/fold`) |
| `1742984` | `climx_famB_gpu` | `CANCELLED` | 8 CPU, 1 A100 `2g.20gb`, 96G | Fused Numba Family B v2 (`ghg2`, 25 ep, `M=60`) | Replaced by `1743358` with L1-hot `float32` synthesis |
| `1742985` | `climx_famC` | `CANCELLED` | 12 CPU, 96G RAM | Fused Numba Family C (`ghg2`, `24 EOFs`, `M=60`) | Replaced by `1743359` |
| `1742986` | `climx_phase4` | `CANCELLED` | 12 CPU, 96G RAM | Phase 4 fused simplex + CONFIRM/AUDIT + `M=100` final | Replaced by `1743360` |
| `1743357` | `climx_famA_v2` | `COMPLETED` (`0:0`, `02:52:00`) | 12 CPU, 96G RAM | L1-hot `float32` Family A v2 (`ghg2`, `alpha=50`, `M=80`) | `main=+0.1355` (`126=+0.0354`, `370=+0.1669`, `585=+0.2041`), `uq=+0.2942`; `M=80` parquets saved |
| `1743358` | `climx_famB_gpu` | `COMPLETED` (`0:0`, `07:08:49`) | 8 CPU, 1 A100 `2g.20gb`, 96G | L1-hot `float32` Family B v2 (`ghg2`, 25 ep, `M=60`) | `main=+0.0672` (`126=-0.0654`, `370=+0.0989`, `585=+0.1680`), `uq=+0.2559`; `M=60` parquets saved |
| `1743359` | `climx_famC` | `COMPLETED` (`0:0`, `02:25:57`) | 12 CPU, 96G RAM | L1-hot `float32` Family C (`ghg2`, `24 EOFs`, `M=60`) | `main=+0.1342` (`126=+0.0350`, `370=+0.1646`, `585=+0.2029`), `uq=+0.2931`; `M=60` parquets saved |
| `1743360` | `climx_phase4` | `COMPLETED` (`0:0`, `08:47:12`) | 12 CPU, 128G RAM | Phase 4 L1-hot `float32` simplex + CONFIRM/AUDIT + `M=100` | `MaxRSS 128.0G`; `M=40` best `(1.0,0.0,0.0)` `+0.1305`; `CONFIRM M=80` `+0.1357` / `AUDIT` `+0.1355`; `M=100` finals (`0` invariant viol) |
