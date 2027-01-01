"""Figures of the camera-ready paper (ACM TRUST 2027), from the released results.
  fig_margin_law.pdf   same data as analysis/make_figures.py; reference labels moved above the axes, line styles added
  fig_vdb.pdf          same code and data as analysis/make_figures.py; TrueType text font
  fig_geometry.pdf     schematic of the angular margin and the tolerance cone (no data)
Writes results/figures/camera_ready/*.pdf. Usage: python analysis/make_figures_camera_ready.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Arc
ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results" / "e7"
OUT = ROOT / "results" / "figures" / "camera_ready"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "stix"})
INK, MUTED = "#222222", "#555555"
SER = [("squad", "SQuAD", "#257de0", "-", 1.5), ("scifact", "SciFact", "#eb6834", (0, (5, 1.4)), 1.2), ("nfcorpus", "NFCorpus", "#1baf7a", (0, (3, 1, 1, 1)), 1.2),
       ("fiqa", "FiQA", "#b07700", (0, (1, 1)), 1.4), ("arguana", "ArguAna", "#8b3fb5", "-", 1.1)]
REF = [("FP32 noise", 0.04), (r"$\tau=0.999$", 2.56), ("INT8 reference", 25.3)]
sq = json.load(open(R / "margin_law_squad.json"))
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
grid = np.logspace(-2.3, np.log10(60), 300)
for ax, (model, title) in zip(axes, (("bge_m3", "BGE-M3"), ("minilm", "all-MiniLM-L6-v2"))):
    for lab, x in REF:
        ax.axvline(x, color="#999999", lw=0.6, ls=":", zorder=0)
        ax.text(x, 1.035, lab, fontsize=6.5, color=MUTED, ha="center", va="bottom")
    for key, name, c, ls, lw in SER:
        m = np.degrees(np.load(R / "margins" / f"{key}_{model}.npz")["margins"])
        ax.plot(grid, [(m < g).mean() for g in grid], color=c, lw=lw, ls=ls, label=f"{name} (law)")
    tr = sq["spaces"][model]["transfer"]
    pts = sorted((float(np.degrees(np.arccos(float(t)))), v[0]) for t, v in tr.items() if float(t) < 1)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o--", ms=2.4, lw=0.8, color="#444444", label="SQuAD (transfer)")
    ax.set_xscale("log"); ax.set_xlim(grid[0], grid[-1]); ax.set_ylim(0, 1.02)
    ax.set_title(title, pad=13); ax.set_xlabel("Tolerated deviation of a shipped vector (degrees)")
axes[0].set_ylabel("Share of queries hijackable (rank 1)")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, handlelength=2.6, columnspacing=1.4)
fig.tight_layout(rect=[0, 0.08, 1, 1]); fig.savefig(OUT / "fig_margin_law.pdf"); plt.close(fig)

# ---- schematic
BLUE, RED = "#257de0", "#c0392b"
fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.42))
q0, tg, tc = 112.0, 30.0, 62.0                       # direction of q; angles of g and c to q (degrees, clockwise)
P = lambda a, r=1.0: (r * np.cos(np.radians(q0 - a)), r * np.sin(np.radians(q0 - a)))
def ray(ax, a, c, r=1.0, ls="-", lw=1.2): ax.annotate("", xy=P(a, r), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.28", color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
def txt(ax, a, r, s, c=INK, **k): ax.text(*P(a, r), s, color=c, ha="center", va="center", **k)
for ax, al, title in ((axes[0], 18.0, r"(a) $\alpha<m(q)$: gold stays first"), (axes[1], 44.0, r"(b) $\alpha>m(q)$: rank 1 hijacked")):
    ax.add_patch(Wedge((0, 0), 1.0, q0 - tc - al, q0 - tc + al, facecolor=RED, alpha=0.13, lw=0))
    ax.add_patch(Arc((0, 0), 2, 2, theta1=q0 - tc - al - 4, theta2=q0 + 6, color="#aaaaaa", lw=0.6))
    ray(ax, 0, INK); ray(ax, tg, BLUE); ray(ax, tc, RED); ray(ax, tc - al, RED, ls=(0, (3, 1.6)), lw=1.0)
    txt(ax, 0, 1.13, r"$q$"); txt(ax, tg, 1.13, r"$g$", fontweight="bold"); txt(ax, tc, 1.13, r"$c$"); txt(ax, tc - al, 1.14, r"$\tilde v$")
    ax.add_patch(Arc((0, 0), 0.62, 0.62, theta1=q0 - tg, theta2=q0, color=INK, lw=0.7)); txt(ax, *((tg / 2, 0.43) if al < 30 else (8.5, 0.52)), r"$\theta_g$", fontsize=7)
    ax.add_patch(Arc((0, 0), 1.24, 1.24, theta1=q0 - tc, theta2=q0 - tg, color=INK, lw=0.7))
    txt(ax, *((37.0, 0.76) if al < 30 else (46.0, 0.74)), r"$m$", fontsize=7)
    ax.add_patch(Arc((0, 0), 1.66, 1.66, theta1=q0 - tc - al, theta2=q0 - tc, color=RED, lw=0.7)); txt(ax, tc + al / 2, 0.70, r"$\alpha$", fontsize=7)
    ax.set_xlim(-0.55, 1.2); ax.set_ylim(-0.03, 1.22); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=7.5, pad=2)
fig.subplots_adjust(0, 0, 1, 0.89, wspace=0.0); fig.savefig(OUT / "fig_geometry.pdf")

# ---- storage formats (code of analysis/make_figures.py)
plt.rcParams.update({"legend.fontsize": 6.5})
_rj = lambda p: json.load(open(p))
vq = R / "vecdb_quant.json"
if vq.exists():
    V = _rj(vq)
    schemes = ["fp16", "sq8", "sq4", "pq", "binary"]
    labels = ["FP16", "SQ8", "SQ4", "PQ", "Binary"]
    vals = {s: [v[s]["hijack_at_max_tolerance"][0] for v in V.values() if s in v] for s in schemes}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    ax = axes[0]
    x = np.arange(len(schemes))
    med = [np.median(vals[s]) for s in schemes]
    lo = [med[i] - min(vals[s]) for i, s in enumerate(schemes)]
    hi = [max(vals[s]) - med[i] for i, s in enumerate(schemes)]
    ax.bar(x, med, color="#aab7c4", width=0.6, label="5 corpora x 2 models (median, range)")
    ax.errorbar(x, med, yerr=[lo, hi], fmt="none", ecolor="#2c3e50", lw=0.8, capsize=2)
    fj = R / "faiss_integrity.json"
    if fj.exists():
        Fz = _rj(fj)["indexes"]
        fmap = {"sq8": "IndexScalarQuantizer(SQ8)", "pq": "IndexPQ", "binary": "IndexBinaryFlat"}
        fx = [i for i, s in enumerate(schemes) if s in fmap and fmap[s] in Fz]
        ax.plot(fx, [Fz[fmap[schemes[i]]]["tolerance_hijack"][0] for i in fx], "D", ms=4, color="#c0392b", label="FAISS indexes, FiQA")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of queries hijackable")
    ax.set_title("(a) Tolerance-based audit of stored vectors")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    gb = R / "guard_budget.json"
    ax = axes[1]
    if gb.exists():
        G = _rj(gb)
        sch = [("SQ8", "sq8"), ("SQ4", "sq4"), ("PQ", "pq")]
        tol = [V.get("squad/bge_m3", {}).get(k, {}).get("hijack_at_max_tolerance", [np.nan])[0] for _, k in sch]
        cod = [G["bge_m3"][f"{n}_eps1e-05"]["hijack"][0] for n, _ in sch]
        x = np.arange(len(sch))
        ax.bar(x - 0.18, np.maximum(tol, 1e-4), 0.34, color="#aab7c4", label="tolerance-based audit")
        ax.bar(x + 0.18, np.maximum(cod, 1e-4), 0.34, color="#1b4f72", label=r"code-level, guard band $10^{-5}$")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.5)
        ax.set_xticks(x, [n for n, _ in sch])
        ax.set_title("(b) SQuAD, BGE-M3: before and after the defence")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    fig.tight_layout()
    fig.savefig(OUT / "fig_vdb.pdf")
