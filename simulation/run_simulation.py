import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

STRATEGIES = ["GitFlow", "GitHub Flow", "TBD"]
TEAM_SIZES = [4, 10, 25, 50]
MATURITY = ["Düşük", "Orta", "Yüksek"]

# ---------------------------------------------------------------- parametreler
P = {
    "T": 60.0,              
    "sprint_len": 10.0,     
    "warmup": 15.0,         
    "hours_per_day": 8.0,
    "lambda_c": 3.0,        
    "k_files": 3.0,         
    "F0": 300.0,            
    "f_per_dev": 60.0,
    "eta": 0.04,            
    "r0_hours": 0.75,       
    "alpha_drift": 0.12,    
    "rho_defect": 0.008,    
    "beta_stale": 0.06,     
    "eps_conflict": 0.10,   
    "phi_failure": 0.5,     
    "gamma_noflag": 1.5,    

    "item_mean": {"GitFlow": 5.0, "GitHub Flow": 1.5, "TBD": 0.5},
    "item_cv": {"GitFlow": 0.7, "GitHub Flow": 0.6, "TBD": 0.5},

    "review_factor": {"GitFlow": 1.0, "GitHub Flow": 1.0, "TBD": 0.3},

    "maturity": {
        "Düşük":  {"det": 0.55, "ci_h": 2.0,  "review_h": 16.0, "ff": 0.3,
                   "deploy_gap_d": 1.0,   "stab_d": 3.0, "stab_det": 0.45, "omega": 0.05},
        "Orta":   {"det": 0.75, "ci_h": 0.75, "review_h": 6.0,  "ff": 0.6,
                   "deploy_gap_d": 0.25,  "stab_d": 2.0, "stab_det": 0.55, "omega": 0.03},
        "Yüksek": {"det": 0.90, "ci_h": 0.25, "review_h": 2.0,  "ff": 0.9,
                   "deploy_gap_d": 0.0,   "stab_d": 1.0, "stab_det": 0.65, "omega": 0.01},
    },
    "gf_release_fix_per_dev": 0.3,  
}

LT_BINS = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0])  


def lognormal(rng, mean, cv, size):
    s2 = np.log1p(cv ** 2)
    return rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), size)


def n_files(N):
    return P["F0"] + P["f_per_dev"] * N


def conflict_mean(c_own, c_window, F):
    k = P["k_files"]
    S = F * (1.0 - np.exp(-k * c_own / F))
    U = F * (1.0 - np.exp(-k * c_window / F))
    return P["eta"] * S * U / F


# ---------------------------------------------------------------- tek kosum
def simulate_run(strategy, N, mat, rng, keep_sample=False):
    T, W = P["T"], P["warmup"]
    m = P["maturity"][mat]
    hpd = P["hours_per_day"]
    F = n_files(N)

    mean_item = P["item_mean"][strategy]
    if strategy == "TBD":
        mean_item *= 1.0 + (1.0 - m["ff"])   
    cv = P["item_cv"][strategy]

    n_need = int((T + W) / mean_item * 2.5) + 10
    starts, devs = [], []
    for _ in range(N):
        d = lognormal(rng, mean_item, cv, n_need)
        s = -W - rng.uniform(0, mean_item) + np.concatenate([[0.0], np.cumsum(d[:-1])])
        keep = s < T
        starts.append(s[keep])
        devs.append(d[keep])
    start = np.concatenate(starts)
    dev = np.concatenate(devs)
    nb = start.size

    commits = rng.poisson(P["lambda_c"] * dev) + 1
    review = rng.exponential(m["review_h"] * P["review_factor"][strategy], nb) / hpd
    ci = m["ci_h"] / hpd
    m0 = start + dev + review + ci            

    order = np.argsort(m0)
    m_sorted = m0[order]
    cum = np.concatenate([[0.0], np.cumsum(commits[order])])
    c_win = cum[np.searchsorted(m_sorted, m0, "left")] - cum[np.searchsorted(m_sorted, start, "right")]
    c_win = np.maximum(c_win, 0.0)
    mu = conflict_mean(commits, c_win, F)
    K = rng.poisson(mu)                        

    life0 = m0 - start
    rw_hours = K * P["r0_hours"] * (1.0 + P["alpha_drift"] * life0) * lognormal(rng, 1.0, 0.5, nb)
    merge = m0 + rw_hours / hpd                 
    life = merge - start


    mult = 1.0 + (P["gamma_noflag"] * (1.0 - m["ff"]) if strategy == "TBD" else 0.0)
    lam_d = P["rho_defect"] * commits * (1.0 + P["beta_stale"] * life) * mult + P["eps_conflict"] * K
    n_def = rng.poisson(lam_d)
    esc_p = 1.0 - m["det"]
    if strategy == "GitFlow":
        esc_p *= 1.0 - m["stab_det"]          
    n_fail = rng.binomial(rng.binomial(n_def, esc_p), P["phi_failure"])

    in_win = (merge >= 0) & (merge < T)

    # ---------------------------------------------------- dagitim modeli
    extra_rw = 0.0
    extra_conf = 0
    extra_merges = 0
    if strategy == "GitFlow":
        sl = P["sprint_len"]
        cuts = np.arange(sl, T + 1e-9, sl)
        prod_of_branch = np.full(nb, np.nan)
        dep_times, dep_fail = [], []
        prev = 0.0
        for c in cuts:
            sel = (merge >= prev) & (merge < c)
            prod = c + m["stab_d"]
            prod_of_branch[sel] = prod

            c_rel = rng.poisson(P["gf_release_fix_per_dev"] * N) + 1
            c_dev = P["lambda_c"] * N * m["stab_d"]
            k_bm = rng.poisson(conflict_mean(c_rel, c_dev, F))
            extra_conf += int(k_bm > 0)
            extra_merges += 1
            extra_rw += k_bm * P["r0_hours"] * (1 + P["alpha_drift"] * m["stab_d"])
            fails = n_fail[sel].sum() + rng.binomial(1, m["omega"])
            dep_times.append(prod)
            dep_fail.append(fails > 0)
            prev = c
        dep_times = np.array(dep_times)
        dep_fail = np.array(dep_fail)
        batch_sizes = np.array([((merge >= c - sl) & (merge < c)).sum() for c in cuts])
    else:
        gap = max(m["deploy_gap_d"], ci)
        dur = ci
        idx = np.where(merge >= -W)[0]
        o = idx[np.argsort(merge[idx])]
        ms = merge[o]
        prod_of_branch = np.full(nb, np.nan)
        dep_times, dep_fail, batch_sizes = [], [], []
        i, last = 0, -np.inf
        n = ms.size
        while i < n:
            t = max(ms[i], last + gap)
            j = np.searchsorted(ms, t, "right")
            b = o[i:j]
            prod_of_branch[b] = t + dur
            if 0 <= t < T:
                fails = n_fail[b].sum() + rng.binomial(1, m["omega"])
                dep_times.append(t + dur)
                dep_fail.append(fails > 0)
                batch_sizes.append(j - i)
            last = t
            i = j
        dep_times = np.array(dep_times)
        dep_fail = np.array(dep_fail)
        batch_sizes = np.array(batch_sizes)

    # ---------------------------------------------------- metrikler
    w = in_win & ~np.isnan(prod_of_branch)
    lt_branch = prod_of_branch[w] - (start[w] + dev[w] / 2.0)  
    lt_hours = np.average(lt_branch, weights=commits[w]) * hpd

    overlap = np.clip(np.minimum(merge, T) - np.maximum(start, 0.0), 0, None)
    par_branches = overlap.sum() / T

    rework_total = rw_hours[in_win].sum() + extra_rw
    capacity_h = N * T * hpd

    n_dep = dep_times.size
    res = {
        "strategy": strategy, "N": N, "maturity": mat,
        "n_merges": int(in_win.sum()) + extra_merges,
        "parallel_branches": par_branches,
        "branch_lifetime_d": life[in_win].mean(),
        "branch_lifetime_p90_d": np.percentile(life[in_win], 90),
        "commits_per_branch": commits[in_win].mean(),
        "p_conflict": (np.count_nonzero(K[in_win]) + extra_conf) / (in_win.sum() + extra_merges),
        "conflict_files_per_merge": (K[in_win].sum()) / max(in_win.sum(), 1),
        "p_merge_hell": np.mean(K[in_win] >= 3),       
        "rework_hours": rework_total,
        "rework_pct": 100.0 * rework_total / capacity_h,
        "deploys": n_dep,
        "deploy_per_week": n_dep / (T / 5.0),
        "batch_size": batch_sizes.mean() if n_dep else np.nan,
        "lead_time_h": lt_hours,
        "lead_time_median_h": np.median(lt_branch) * hpd,
        "cfr": dep_fail.mean() if n_dep else np.nan,
    }

    b = np.clip(np.digitize(life[in_win], LT_BINS) - 1, 0, LT_BINS.size - 2)
    cnt = np.bincount(b, minlength=LT_BINS.size - 1)
    flt = np.bincount(b, weights=(n_fail[in_win] > 0).astype(float), minlength=LT_BINS.size - 1)

    sample = None
    if keep_sample:
        sample = pd.DataFrame({
            "start_d": start[in_win], "dev_d": dev[in_win], "lifetime_d": life[in_win],
            "commits": commits[in_win], "window_commits": c_win[in_win],
            "conflict_files": K[in_win], "rework_h": rw_hours[in_win],
            "defects": n_def[in_win], "failure_defects": n_fail[in_win],
            "prod_time_d": prod_of_branch[in_win],
        })
    return res, cnt, flt, sample


# ---------------------------------------------------------------- analitik yaklasimlar
def analytic(strategy, N, mat):
    m = P["maturity"][mat]
    hpd = P["hours_per_day"]
    F = n_files(N)
    d = P["item_mean"][strategy] * ((1 + (1 - m["ff"])) if strategy == "TBD" else 1.0)
    L = d + m["review_h"] * P["review_factor"][strategy] / hpd + m["ci_h"] / hpd
    c = P["lambda_c"] * d + 1
    C_w = P["lambda_c"] * (N - 1) * L
    mu = conflict_mean(c, C_w, F)
    p_c = 1 - np.exp(-mu)
    rework_pct = 100 * mu * P["r0_hours"] * (1 + P["alpha_drift"] * L) / (d * hpd)
    mult = 1.0 + (P["gamma_noflag"] * (1.0 - m["ff"]) if strategy == "TBD" else 0.0)
    lam_branch = P["rho_defect"] * c * (1 + P["beta_stale"] * L) * mult + P["eps_conflict"] * mu
    esc = 1 - m["det"]
    if strategy == "GitFlow":
        esc *= 1 - m["stab_det"]
        branches_per_batch = N * P["sprint_len"] / d
        lt_h = (d / 2 + (L - d) + P["sprint_len"] / 2 + m["stab_d"]) * hpd
        dpw = 5.0 / P["sprint_len"]
    else:
        ci = m["ci_h"] / hpd
        gap = max(m["deploy_gap_d"], ci)
        rate = N / d                                   
        dep_rate = 1.0 / (gap + 1.0 / rate)            
        branches_per_batch = rate / dep_rate
        lt_h = (d / 2 + (L - d) + gap / 2 + ci) * hpd
        dpw = dep_rate * 5.0
    cfr = 1 - (1 - m["omega"]) * np.exp(-P["phi_failure"] * esc * lam_branch * branches_per_batch)
    return {"strategy": strategy, "N": N, "maturity": mat, "L_d": L, "p_conflict": p_c,
            "rework_pct": rework_pct, "lead_time_h": lt_h, "deploy_per_week": dpw, "cfr": cfr}


# ---------------------------------------------------------------- ana akis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261202)
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)

    t0 = time.time()
    rows, bin_rows, samples = [], [], []
    for si, s in enumerate(STRATEGIES):
        for N in TEAM_SIZES:
            for mi, mat in enumerate(MATURITY):
                cnt_tot = np.zeros(LT_BINS.size - 1)
                flt_tot = np.zeros(LT_BINS.size - 1)
                for r in range(a.reps):
                    rng = np.random.default_rng([a.seed, si, N, mi, r])
                    res, cnt, flt, smp = simulate_run(s, N, mat, rng, keep_sample=(r == 0))
                    res["rep"] = r
                    rows.append(res)
                    cnt_tot += cnt
                    flt_tot += flt
                    if r == 0:
                        smp.insert(0, "maturity", mat)
                        smp.insert(0, "N", N)
                        smp.insert(0, "strategy", s)
                        samples.append(smp)
                for b in range(LT_BINS.size - 1):
                    bin_rows.append({"strategy": s, "N": N, "maturity": mat,
                                     "lt_lo_d": LT_BINS[b], "lt_hi_d": LT_BINS[b + 1],
                                     "branches": int(cnt_tot[b]), "failure_branches": int(flt_tot[b])})
        print(f"{s} tamam ({time.time() - t0:.1f} s)")

    raw = pd.DataFrame(rows)
    cols = ["strategy", "N", "maturity", "rep"]
    raw = raw[cols + [c for c in raw.columns if c not in cols]]
    raw.to_csv(DATA / "raw_runs.csv", index=False, float_format="%.6g")

    metrics = [c for c in raw.columns if c not in cols]
    g = raw.groupby(["strategy", "N", "maturity"], sort=False)[metrics]
    mean, sd, n = g.mean(), g.std(), g.count()
    se = sd / np.sqrt(n)
    summ = mean.add_suffix("_mean").join(sd.add_suffix("_sd")).join((1.96 * se).add_suffix("_ci95"))
    summ = summ[[f"{c}_{k}" for c in metrics for k in ("mean", "sd", "ci95")]].reset_index()
    summ.to_csv(DATA / "summary_metrics.csv", index=False, float_format="%.6g")

    pd.DataFrame(bin_rows).to_csv(DATA / "branch_lifetime_bins.csv", index=False)
    pd.concat(samples).to_csv(DATA / "branch_sample_rep0.csv", index=False, float_format="%.5g")
    pd.DataFrame([analytic(s, N, m) for s in STRATEGIES for N in TEAM_SIZES for m in MATURITY]) \
        .to_csv(DATA / "analytic_approx.csv", index=False, float_format="%.6g")
    with open(DATA / "parameters.json", "w", encoding="utf-8") as fh:
        json.dump({"reps": a.reps, "seed": a.seed, "strategies": STRATEGIES,
                   "team_sizes": TEAM_SIZES, "maturity": MATURITY, **P}, fh,
                  ensure_ascii=False, indent=2)
    print(f"{len(raw)} kosum, toplam {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
