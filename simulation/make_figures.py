#!/usr/bin/env python3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / "data", ROOT / "figures"
FIG.mkdir(exist_ok=True)

STRATS = ["GitFlow", "GitHub Flow", "TBD"]
COL = {"GitFlow": "#3D6DB0", "GitHub Flow": "#D07A2C", "TBD": "#8E5AA8"}  
MRK = {"GitFlow": "o", "GitHub Flow": "s", "TBD": "^"}
HATCH = {"GitFlow": "", "GitHub Flow": "///", "TBD": ".."}                  
LBL = {"GitFlow": "GitFlow", "GitHub Flow": "GitHub Flow", "TBD": "Trunk-Based (TBD)"}
NS = [4, 10, 25, 50]
MATS = ["Düşük", "Orta", "Yüksek"]
BASE = "Orta"   

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": "#555555",
    "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#222222",
    "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "axes.grid": True, "axes.axisbelow": True,
    "lines.linewidth": 1.4, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "axes.formatter.use_locale": False,
})
W2 = 7.16   

S = pd.read_csv(DATA / "summary_metrics.csv")
A = pd.read_csv(DATA / "analytic_approx.csv")
R = pd.read_csv(DATA / "raw_runs.csv")
B = pd.read_csv(DATA / "branch_lifetime_bins.csv")


def tr_num(ax, axis="y", fmt="{:g}"):
    """Ondalik ayirac olarak virgul (Turkce)."""
    f = matplotlib.ticker.FuncFormatter(lambda v, _: fmt.format(v).replace(".", ","))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def sub(df, s, mat=BASE):
    return df[(df.strategy == s) & (df.maturity == mat)].set_index("N").loc[NS]


def panel_tag(ax, t):
    ax.set_title(t, loc="left", fontweight="bold")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


# ----------------------------------------------------------- Sekil 1
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
for s in STRATS:
    d, a = sub(S, s), sub(A, s)
    for k, (col, scale) in enumerate([("p_conflict", 100), ("rework_pct", 1)]):
        y, e = d[f"{col}_mean"] * scale, d[f"{col}_ci95"] * scale
        ax[k].fill_between(NS, y - e, y + e, color=COL[s], alpha=0.18, lw=0)
        ax[k].plot(NS, y, color=COL[s], marker=MRK[s], ms=4.5, mec="white", mew=0.6, label=LBL[s])
    ax[0].plot(NS, a["p_conflict"] * 100, color=COL[s], ls="--", lw=0.9, alpha=0.9)
    # Merge Hell (>=3 celiskili dosya) orani, noktali
    ax[0].plot(NS, d["p_merge_hell_mean"] * 100, color=COL[s], ls=":", lw=1.0)
for k in range(2):
    ax[k].set_xscale("log")
    ax[k].set_xticks(NS)
    ax[k].set_xticklabels([str(n) for n in NS])
    ax[k].minorticks_off()
    ax[k].set_xlabel("Ekip büyüklüğü, $N$ (geliştirici)")
    tr_num(ax[k])
ax[0].set_ylabel("Birleşme çatışması olasılığı (%)")
ax[1].set_ylabel("Yeniden işleme eforu (toplam kapasitenin %'si)")
panel_tag(ax[0], "(a) Birleşme başına çatışma olasılığı")
panel_tag(ax[1], "(b) Entegrasyon yeniden işleme eforu")
ax[0].set_ylim(0, None)
ax[1].set_ylim(0, None)
h, l = ax[0].get_legend_handles_labels()
h += [Line2D([], [], color="#666666", ls="-"), Line2D([], [], color="#666666", ls="--", lw=0.9),
      Line2D([], [], color="#666666", ls=":")]
l += ["Simülasyon (%95 GA)", "Analitik yaklaşım", "Merge Hell (≥3 çatışmalı dosya)"]
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.07),
           handlelength=2.0, columnspacing=1.2)
fig.tight_layout(w_pad=2.0)
save(fig, "sekil1_cakisma_rework")

# ----------------------------------------------------------- Sekil 2
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
x = np.arange(len(NS))
bw = 0.26
for i, s in enumerate(STRATS):
    d = sub(S, s)
    for k, col in enumerate(["lead_time_h", "deploy_per_week"]):
        ax[k].bar(x + (i - 1) * bw, d[f"{col}_mean"], bw * 0.92, color=COL[s], hatch=HATCH[s],
                  edgecolor="white", lw=0.4, label=LBL[s],
                  yerr=d[f"{col}_ci95"], error_kw=dict(lw=0.6, capsize=1.5, ecolor="#333333"))
for k in range(2):
    ax[k].set_yscale("log")
    ax[k].set_xticks(x)
    ax[k].set_xticklabels([f"N = {n}" for n in NS])
    ax[k].grid(axis="x", visible=False)
    ax[k].set_xlabel("Ekip büyüklüğü")
    tr_num(ax[k])
ax[0].set_ylabel("Değişiklik liderlik süresi (çalışma saati)")
ax[1].set_ylabel("Teslimat sıklığı (dağıtım / hafta)")
panel_tag(ax[0], "(a) Lead Time (commit → üretim)")
panel_tag(ax[1], "(b) Deployment Frequency")
ax[0].axhline(8, color="#888888", lw=0.6, ls="--")
ax[0].text(-0.45, 8.6, "1 iş günü (8 çalışma saati)", fontsize=6.5, color="#555555", ha="left", va="bottom",
           bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
ax[1].axhline(5, color="#888888", lw=0.6, ls="--")
ax[1].text(-0.3, 5.4, "Günde bir dağıtım", fontsize=6.5, color="#555555", va="bottom", ha="left",
           bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9), zorder=5)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))
fig.tight_layout(w_pad=2.0)
save(fig, "sekil2_leadtime_teslimat")

# ----------------------------------------------------------- Sekil 3
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.35))
# (a) dal duzeyi: dal omru sinifina gore uretim arizasi tasima olasiligi
mcol = {"Düşük": "#B85C4A", "Orta": "#C9A03A", "Yüksek": "#4F8A6B"}
mmrk = {"Düşük": "v", "Orta": "D", "Yüksek": "o"}
for mat in MATS:
    g = B[B.maturity == mat].groupby(["lt_lo_d", "lt_hi_d"])[["branches", "failure_branches"]].sum().reset_index()
    g = g[g.branches >= 200]
    p = g.failure_branches / g.branches
    ci = 1.96 * np.sqrt(p * (1 - p) / g.branches)
    xm = np.sqrt(np.maximum(g.lt_lo_d, 0.125) * g.lt_hi_d)
    ax[0].errorbar(xm, p * 100, yerr=ci * 100, color=mcol[mat], marker=mmrk[mat], ms=4, mec="white",
                   mew=0.5, lw=1.3, capsize=1.5, elinewidth=0.6, label=f"{mat} olgunluk")
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel("Dal ömrü (iş günü, logaritmik)")
ax[0].set_ylabel("Üretim arızası taşıyan dal oranı (%)")
panel_tag(ax[0], "(a) Dal düzeyi: ömür – arıza ilişkisi")
ax[0].legend(frameon=False, loc="upper left")
tr_num(ax[0], "x")
tr_num(ax[0], "y")

rng = np.random.default_rng(1)
for s in STRATS:
    for mat in MATS:
        r = R[(R.strategy == s) & (R.maturity == mat)]
        r = r.iloc[rng.choice(len(r), min(60, len(r)), replace=False)]
        ax[1].scatter(r.branch_lifetime_d, r.cfr * 100, s=6, color=COL[s], alpha=0.25, lw=0, marker=MRK[s])
    m = S[S.strategy == s]
    ax[1].scatter(m.branch_lifetime_d_mean, m.cfr_mean * 100, s=26, color=COL[s], marker=MRK[s],
                  edgecolor="white", lw=0.7, zorder=3, label=LBL[s])

for mat in MATS:
    r = R[R.maturity == mat]
    c = np.polyfit(np.log(r.branch_lifetime_d), r.cfr * 100, 1)
    xx = np.linspace(np.log(r.branch_lifetime_d.min()), np.log(r.branch_lifetime_d.max()), 50)
    ax[1].plot(np.exp(xx), np.polyval(c, xx), color=mcol[mat], lw=0.9, ls="--")
    ax[1].text(np.exp(xx[-1]) * 1.04, np.polyval(c, xx[-1]), mat, fontsize=6.5, color="#444444", va="center")
ax[1].set_xscale("log")
ax[1].set_xlabel("Ortalama dal ömrü (iş günü, logaritmik)")
ax[1].set_ylabel("Değişiklik hata oranı, CFR (%)")
ax[1].set_ylim(0, 100)
ax[1].set_xlim(None, 14)
panel_tag(ax[1], "(b) Koşum düzeyi: dal ömrü – CFR")
ax[1].legend(frameon=False, loc="upper left")
tr_num(ax[1], "x")
fig.tight_layout(w_pad=2.0)
save(fig, "sekil3_dal_omru_cfr")

# ----------------------------------------------------------- Sekil 4
X = S[["strategy", "N", "maturity", "deploy_per_week_mean", "lead_time_h_mean", "cfr_mean", "rework_pct_mean"]].copy()


def mm(v, good_high):
    z = (v - v.min()) / (v.max() - v.min())
    return z if good_high else 1 - z


X["score"] = 100 * (mm(np.log(X.deploy_per_week_mean), True) + mm(np.log(X.lead_time_h_mean), False)
                    + mm(X.cfr_mean, False) + mm(X.rework_pct_mean, False)) / 4
X.to_csv(DATA / "composite_score.csv", index=False, float_format="%.4g")
best = X.loc[X.groupby(["N", "maturity"]).score.idxmax()].set_index(["N", "maturity"]).strategy

cmap = LinearSegmentedColormap.from_list("ortaton", ["#F3EFE6", "#B7C9DB", "#6E92B8", "#33557F"])
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.15), sharey=True)
for k, s in enumerate(STRATS):
    M = np.array([[X[(X.strategy == s) & (X.N == n) & (X.maturity == mat)].score.iloc[0] for n in NS]
                  for mat in MATS])
    im = ax[k].imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto", origin="lower")
    for i, mat in enumerate(MATS):
        for j, n in enumerate(NS):
            v = M[i, j]
            top = best[(n, mat)] == s
            ax[k].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                       color="white" if v > 62 else "#222222",
                       fontweight="bold" if top else "normal")
            if top:
                ax[k].add_patch(plt.Rectangle((j - 0.46, i - 0.44), 0.92, 0.88, fill=False,
                                              ec="#1E1E1E", lw=1.1))
    ax[k].set_xticks(range(len(NS)))
    ax[k].set_xticklabels([str(n) for n in NS])
    ax[k].set_yticks(range(len(MATS)))
    ax[k].set_yticklabels(MATS)
    ax[k].grid(False)
    ax[k].set_xlabel("Ekip büyüklüğü, $N$")
    ax[k].set_title(f"({'abc'[k]}) {LBL[s]}", loc="left", fontweight="bold")
    for sp in ax[k].spines.values():
        sp.set_visible(False)
ax[0].set_ylabel("Süreç olgunluğu")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
cb.set_label("Bileşik performans skoru (0–100)")
cb.outline.set_visible(False)
save(fig, "sekil4_olcek_olgunluk")
print("Sekiller kaydedildi:", sorted(p.name for p in FIG.glob("*.png")))
