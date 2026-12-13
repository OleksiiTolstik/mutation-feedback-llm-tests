"""Column-width (3.5 in) figures for the IEEE version of the article.

Usage:
    python analysis/ieee_plots.py results/gpt-oss-20b results/qwen-14b results/figures_ieee

Figures (as numbered in the article):
  fig_per_function.png - Fig. 1, defect-locking tests per function (gpt-oss-20b)
  fig1_rounds.png      - Fig. 2, share of defect-locking tests and mutation score by round
  fig2_bug_types.png   - Fig. 4, defect-locking tests by bug type
  fig3_models.png      - Fig. 5, test classes for both models
"""
import json, os, sys
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

if len(sys.argv) != 4:
    sys.exit("Usage: python analysis/ieee_plots.py <gpt-oss results> <qwen results> <output folder>")
GPT, QWEN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
COLOR = {"plain": "#2a78d6", "mutation": "#eb6834"}
HATCH = {"plain": "", "mutation": "///"}
LABEL = {"plain": "Control", "mutation": "Mutation feedback"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
names = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": "Times New Roman" if "Times New Roman" in names else "DejaVu Serif",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "hatch.color": "white", "hatch.linewidth": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight"})

def rj(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
gt, gr = rj(f"{GPT}/tests.jsonl"), rj(f"{GPT}/rounds.jsonl")
qt = rj(f"{QWEN}/tests.jsonl")

# Fig. 1: rounds (gpt-oss)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.9))
for c in ("plain", "mutation"):
    share, score = [], []
    for r in range(3):
        cnt = Counter(t["cls"] for t in gt if t["condition"] == c and t["round"] == r)
        share.append(100 * cnt["locks"] / sum(cnt.values()))
        s = [x["mutation_score"] for x in gr if x["condition"] == c and x["round"] == r
             and x["mutation_score"] is not None]
        score.append(sum(s) / len(s))
    st = dict(color=COLOR[c], lw=1.4, marker="o" if c == "plain" else "s", ms=4, label=LABEL[c])
    a1.plot(range(3), share, **st); a2.plot(range(3), score, **st)
    print(c, [round(x, 1) for x in share], [round(x, 3) for x in score])
a1.set_title("(a) Defect-locking tests", loc="left"); a1.set_ylabel("Share of tests, %"); a1.set_ylim(0, 45)
a2.set_title("(b) Mutation score", loc="left"); a2.set_ylabel("Mean over functions"); a2.set_ylim(0.5, 0.9)
for a in (a1, a2):
    a.set_xticks(range(3), ["0", "1", "2"]); a.set_xlabel("Round"); a.grid(axis="x", visible=False)
h, l = a1.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout(w_pad=1.2)
fig.savefig(f"{OUT}/fig1_rounds.png"); plt.close(fig)

# Fig. 2: bug types (gpt-oss, rounds 1-2)
fb = [t for t in gt if t["round"] >= 1 and t["cls"] == "locks"]
bugs = sorted({t["bug_type"] for t in gt}, key=lambda b: (-sum(1 for t in fb if t["bug_type"] == b), b))
fig, ax = plt.subplots(figsize=(3.5, 2.3))
h = 0.38
for k, c in enumerate(("plain", "mutation")):
    vals = [sum(1 for t in fb if t["bug_type"] == b and t["condition"] == c) for b in bugs]
    ys = [i + (k - 0.5) * (h + 0.02) for i in range(len(bugs))]
    ax.barh(ys, vals, h, color=COLOR[c], hatch=HATCH[c], linewidth=0, label=LABEL[c])
    for y, v in zip(ys, vals): ax.text(v + 0.3, y, str(v), va="center", fontsize=7, color=INK)
ax.set_yticks(range(len(bugs)), [b.capitalize() for b in bugs]); ax.invert_yaxis()
ax.set_xlabel("Defect-locking tests, rounds 1–2"); ax.set_xlim(0, 27)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2)
fig.savefig(f"{OUT}/fig2_bug_types.png"); plt.close(fig)

# Fig. 3: classes by model, rounds 1-2
CL = ("detects", "locks", "neutral", "broken")
CN = ["Detects", "Locks in", "Neutral", "Broken"]
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=True)
for ax, (name, tt) in zip(axes, (("(a) gpt-oss-20b", gt), ("(b) qwen:14b", qt))):
    w = 0.4
    for k, c in enumerate(("plain", "mutation")):
        cnt = Counter(t["cls"] for t in tt if t["round"] >= 1 and t["condition"] == c)
        tot = sum(cnt.values())
        vals = [100 * cnt[x] / tot for x in CL]
        xs = [i + (k - 0.5) * (w + 0.02) for i in range(4)]
        ax.bar(xs, vals, w, color=COLOR[c], hatch=HATCH[c], linewidth=0, label=LABEL[c])
        print(name, c, tot, [round(v, 1) for v in vals])
    ax.set_xticks(range(4), CN, rotation=35, ha="right", rotation_mode="anchor", fontsize=7)
    ax.set_title(name, loc="left"); ax.grid(axis="x", visible=False); ax.set_ylim(0, 65)
axes[0].set_ylabel("Share of tests, %")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(w_pad=0.8)
fig.savefig(f"{OUT}/fig3_models.png"); plt.close(fig)

# Fig: per-function paired comparison (gpt-oss, rounds 1-2)
keys = sorted({(r["task_id"], r["repeat"]) for r in gr})
cnt = {k: {"plain": 0, "mutation": 0} for k in keys}
for t in gt:
    if t["round"] >= 1 and t["cls"] == "locks":
        cnt[(t["task_id"], t["repeat"])][t["condition"]] += 1
pts = Counter((v["plain"], v["mutation"]) for v in cnt.values())
m = max(max(p) for p in pts) + 1
fig, ax = plt.subplots(figsize=(3.0, 2.9))
ax.plot([-0.5, m], [-0.5, m], color=MUTED, lw=0.8, ls="--", zorder=1)
for (x, y), n in pts.items():
    ax.scatter(x, y, s=28 + 34 * (n - 1), color=COLOR["mutation"] if y > x else
               (COLOR["plain"] if x > y else MUTED), edgecolor="white", linewidth=1, zorder=3)
    if n > 1:
        ax.text(x, y, str(n), ha="center", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=4)
above = sum(1 for v in cnt.values() if v["mutation"] > v["plain"])
below = sum(1 for v in cnt.values() if v["mutation"] < v["plain"])
print("per-function above/below/equal", above, below, len(cnt) - above - below)
ax.set_xlim(-0.6, m); ax.set_ylim(-0.6, m)
ax.set_xticks(range(0, m + 1, 2)); ax.set_yticks(range(0, m + 1, 2))
ax.set_xlabel("Control, defect-locking tests"); ax.set_ylabel("Mutation feedback, defect-locking tests")
ax.set_aspect("equal")
fig.savefig(f"{OUT}/fig_per_function.png"); plt.close(fig)
