#!/bin/bash
# Shared SLURM CPU-quota helpers for Concordia Speed HPC (<= 32 total R+PD CPUs).
# Uses pure bash + POSIX awk ONLY (no Python on Speed login nodes).

MAX_ACCOUNT_CPUS=32
HARD_ARRAY_CAP=28

parse_squeue_peak_cpus() {
  # Parse lines formatted as "JOBID|STATE|CPUS" on stdin and print peak R+PD CPUs.
  awk -F'|' '
  function count_range(expr,    n, i, parts, p, spos, step, rng, dpos, a, b, cnt) {
    n = split(expr, parts, ",")
    cnt = 0
    for (i = 1; i <= n; i++) {
      p = parts[i]
      if (p == "") continue
      spos = index(p, ":")
      if (spos > 0) {
        step = int(substr(p, spos + 1))
        rng = substr(p, 1, spos - 1)
      } else {
        step = 1
        rng = p
      }
      if (step < 1) step = 1
      dpos = index(rng, "-")
      if (dpos > 0) {
        a = int(substr(rng, 1, dpos - 1))
        b = int(substr(rng, dpos + 1))
        if (b >= a) cnt += int((b - a) / step) + 1
      } else {
        cnt += 1
      }
    }
    return cnt
  }
  {
    gsub(/\r/, "", $0)
    if ($0 == "" || NF < 3) next
    jid = $1
    st = $2
    cpus = int($3)
    if (cpus <= 0) next

    upos = index(jid, "_")
    if (upos == 0) {
      non_arr += cpus
      next
    }

    base = substr(jid, 1, upos - 1)
    suf = substr(jid, upos + 1)
    arrays[base] = 1

    if (st == "R") {
      run_cpus[base] += cpus
    } else if (st == "PD") {
      lbr = index(suf, "[")
      if (lbr == 0) {
        pd_single[base] += cpus
      } else {
        inner = substr(suf, lbr + 1)
        rbr = index(inner, "]")
        if (rbr > 0) inner = substr(inner, 1, rbr - 1)
        ppos = index(inner, "%")
        if (ppos > 0) {
          range_expr = substr(inner, 1, ppos - 1)
          thr = int(substr(inner, ppos + 1))
          rc = count_range(range_expr)
          if (thr > 0) {
            has_thr[base] = 1
            thr_cpus[base] += thr * cpus
            thr_range_cpus[base] += rc * cpus
          }
        } else {
          rc = count_range(inner)
          pd_unthr[base] += rc * cpus
        }
      }
    } else {
      other_cpus[base] += cpus
    }
  }
  END {
    total = non_arr + 0
    for (b in arrays) {
      active = run_cpus[b] + pd_single[b] + other_cpus[b]
      if (has_thr[b]) {
        max_possible = active + thr_range_cpus[b]
        capped_thr = thr_cpus[b]
        if (thr_range_cpus[b] > 0 && max_possible < capped_thr) {
          capped_thr = max_possible
        }
        peak = (active > capped_thr) ? active : capped_thr
      } else {
        peak = active + pd_unthr[b]
      }
      total += peak
    }
    printf "%d\n", total
  }'
}

compute_peak_used_cpus() {
  local sq_meta sq_run parsed_peak run_sum c
  if ! sq_meta="$(squeue -u "$USER" -t R,PD -h -o "%i|%t|%C")"; then
    echo "ERROR: squeue metadata query failed; refusing to submit." >&2
    return 1
  fi
  if ! sq_run="$(squeue -r -u "$USER" -t R -h -o "%C")"; then
    echo "ERROR: squeue expanded running query failed; refusing to submit." >&2
    return 1
  fi

  parsed_peak="$(printf '%s\n' "$sq_meta" | parse_squeue_peak_cpus)"
  run_sum=0
  for c in $sq_run; do
    if [[ "$c" =~ ^[0-9]+$ ]]; then
      run_sum=$((run_sum + c))
    fi
  done

  if [[ "$run_sum" -gt "$parsed_peak" ]]; then
    printf '%d\n' "$run_sum"
  else
    printf '%d\n' "$parsed_peak"
  fi
}

compute_safe_array_cap() {
  local n_tasks="${1:?missing n_tasks}"
  local req_max="${2:?missing requested max conc}"
  local reserve_extra="${3:-1}"
  local peak_used="${4:?missing peak_used_cpus}"
  local avail cap

  avail=$((MAX_ACCOUNT_CPUS - peak_used - reserve_extra))
  if [[ "$avail" -lt 1 ]]; then
    echo "ERROR: peak_used=$peak_used + reserve=$reserve_extra leaves $avail CPUs (cap $MAX_ACCOUNT_CPUS). Refusing to submit." >&2
    return 1
  fi

  cap="$req_max"
  if [[ "$cap" -gt "$HARD_ARRAY_CAP" ]]; then cap="$HARD_ARRAY_CAP"; fi
  if [[ "$n_tasks" -lt "$cap" ]]; then cap="$n_tasks"; fi
  if [[ "$avail" -lt "$cap" ]]; then cap="$avail"; fi
  if [[ "$cap" -lt 1 ]]; then
    echo "ERROR: resolved CAP=$cap < 1. Refusing to submit." >&2
    return 1
  fi
  printf '%d\n' "$cap"
}
