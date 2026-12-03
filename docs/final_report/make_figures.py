"""Figures for the final report that are not in Workbook 1/2. Numbers come from results/final_v3.json (frozen test)
and docs/v3/README.md (dev). Run: .venv/bin/python docs/final_report/make_figures.py"""
import json
from datetime import date
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
INK, MUTED, GRID = "#1b2733", "#55657a", "#d9e1ea"
C = {"Rules": "#8a94a6", "Score-only": "#b9c2cf", "Llama v3": "#5b8fd6", "Llama dropout (final)": "#0b4fa8", "Gemma dropout": "#d9822b"}
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
NAMES = {"rules_test": "Rules", "score-only_test": "Score-only", "llama31-8b-v3_test": "Llama v3",
         "llama31-8b-v3-dropout_test": "Llama dropout (final)", "gemma4-31b-v3-dropout_test": "Gemma dropout"}
ORDER = list(C)

def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)

runs = {NAMES[r["name"]]: r["metrics"] for r in json.load(open(ROOT / "results/final_v3.json"))["runs"]}
v = lambda m, k: m[k]["value"] if isinstance(m[k], dict) else m[k]

# 1. Balanced accuracy with 95% CI, frozen test
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, n in enumerate(ORDER):
    m = runs[n]["balanced_accuracy"]
    ax.barh(i, m["value"], color=C[n], height=0.6)
    ax.errorbar(m["value"], i, xerr=[[m["value"] - m["ci_low"]], [m["ci_high"] - m["value"]]], fmt="none", ecolor=INK, capsize=4, lw=1.4)
    ax.text(m["ci_high"] + 0.01, i, f"{m['value']:.3f}  [{m['ci_low']:.3f}, {m['ci_high']:.3f}]", va="center", color=INK, fontsize=11)
ax.set_yticks(range(len(ORDER)), ORDER); ax.invert_yaxis(); ax.set_xlim(0.4, 1.0)
ax.axvline(0.5, color=GRID, lw=1, ls="--"); ax.text(0.505, 4.45, "chance", color=MUTED, fontsize=10)
ax.set_xlabel("Balanced accuracy on the frozen test set (500 alerts), 95% bootstrap CI")
ax.set_title("Investigators on the frozen test set", loc="left", fontsize=14, color=INK, fontweight="bold")
save(fig, "F1_test_balanced_accuracy.png")

# 2. Outcomes per investigator: laundering kept / FPs cleared / laundering dismissed
keys = [("laundering_kept_supported", "Laundering kept (SUPPORTED)"), ("false_positives_cleared", "False alerts cleared (NOT_SUPPORTED)"),
        ("laundering_dismissed_not_supported", "Laundering wrongly cleared")]
cols = ["#0b4fa8", "#2a9d6f", "#c8323c"]
fig, ax = plt.subplots(figsize=(11, 4.6)); w = 0.26
for j, (k, lab) in enumerate(keys):
    for i, n in enumerate(ORDER):
        val = v(runs[n], k); ax.bar(i + (j - 1) * w, val, w * 0.92, color=cols[j], label=lab if i == 0 else None)
        ax.text(i + (j - 1) * w, val + 0.015, f"{val:.2f}", ha="center", fontsize=9.5, color=INK)
ax.set_xticks(range(len(ORDER)), ORDER); ax.set_ylim(0, 1.05); ax.set_ylabel("Share of cases")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=10.5)
save(fig, "F2_test_outcomes.png")

# 3. Dev vs test balanced accuracy
dev = {"Rules": .681, "Score-only": .643, "Llama v3": .718, "Llama dropout (final)": .736, "Gemma dropout": .597}
fig, ax = plt.subplots(figsize=(9, 4))
for i, n in enumerate(ORDER):
    t = runs[n]["balanced_accuracy"]["value"]
    ax.bar(i - 0.18, dev[n], 0.34, color="#b9c2cf", label="Dev (400), used for every choice" if i == 0 else None)
    ax.bar(i + 0.18, t, 0.34, color=C[n] if n != "Score-only" else "#8a94a6", label="Frozen test (500), run once" if i == 0 else None)
    ax.text(i - 0.18, dev[n] + 0.01, f"{dev[n]:.3f}", ha="center", fontsize=9.5); ax.text(i + 0.18, t + 0.01, f"{t:.3f}", ha="center", fontsize=9.5)
ax.set_xticks(range(len(ORDER)), ORDER, fontsize=10.5); ax.set_ylim(0.4, 0.85); ax.set_ylabel("Balanced accuracy")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=10.5, loc="upper left")
save(fig, "F3_dev_vs_test.png")

# 4. Score shortcut test (dev): hide the detector score
views = ["Full case", "Score hidden", "Score + reasons hidden"]
sc = {"Llama v3": [.718, .626, .641], "Llama dropout (final)": [.736, .662, .688], "Gemma dropout": [.597, .615, .555]}
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, (n, vals) in enumerate(sc.items()):
    for j, val in enumerate(vals):
        x = j + (i - 1) * 0.26; ax.bar(x, val, 0.24, color=C[n], label=n if j == 0 else None); ax.text(x, val + 0.008, f"{val:.3f}", ha="center", fontsize=9)
ax.axhline(.681, color="#8a94a6", ls="--", lw=1.4); ax.text(2.45, .684, "rules 0.681", color=MUTED, fontsize=10, ha="right")
ax.set_xticks(range(3), views); ax.set_ylim(0.45, 0.8); ax.set_ylabel("Balanced accuracy (dev, 400)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=10.5, loc="upper right")
save(fig, "F4_score_shortcut_dev.png")

# 5. SFT training targets (2,400 cases)
tg = {"Laundering (1,400)": [1071, 0, 329], "Legitimate look-alikes (1,000)": [0, 830, 170]}
vc = {"SUPPORTED": "#c8323c", "NOT_SUPPORTED": "#2a9d6f", "INSUFFICIENT_EVIDENCE": "#d9a52b"}
fig, ax = plt.subplots(figsize=(9, 2.8))
for i, (lab, vals) in enumerate(tg.items()):
    left = 0
    for (vn, col), val in zip(vc.items(), vals):
        if val: ax.barh(i, val, left=left, color=col, height=0.55, label=vn if i == 0 or vn == "NOT_SUPPORTED" else None); ax.text(left + val / 2, i, f"{val:,}", ha="center", va="center", color="white", fontweight="bold")
        left += val
ax.set_yticks([0, 1], list(tg)); ax.invert_yaxis(); ax.set_xlabel("Training cases (target verdict from the evidence rubric)")
h, l = ax.get_legend_handles_labels(); d = dict(zip(l, h)); ax.legend([d[k] for k in vc], list(vc), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.3), fontsize=10)
save(fig, "F5_sft_targets.png")

# 6. Confusion of the final model on the frozen test
m = runs["Llama dropout (final)"]; verd = ["SUPPORTED", "INSUFFICIENT_EVIDENCE", "NOT_SUPPORTED"]
grid = [[v(m, f"confusion_{c}_{x}") for x in verd] for c in ("laundering", "legitimate")]
fig, ax = plt.subplots(figsize=(7.5, 3))
ax.imshow([[g / sum(r) for g in r] for r in grid], cmap="Blues", vmin=0, vmax=1)
for r in range(2):
    for c in range(3):
        frac = grid[r][c] / sum(grid[r]); ax.text(c, r, f"{grid[r][c]}\n({frac:.0%})", ha="center", va="center", color="white" if frac > .5 else INK, fontsize=12)
ax.set_xticks(range(3), ["SUPPORTED", "INSUFFICIENT", "NOT_SUPPORTED"]); ax.set_yticks([0, 1], ["Laundering (389)", "Legitimate (111)"])
ax.set_xlabel("Final investigator's verdict"); [s.set_visible(False) for s in ax.spines.values()]
save(fig, "F6_final_confusion.png")

# 7. Gantt chart, Jan-Dec 2026
D = lambda m, d: date(2026, m, d)
tasks = [  # (phase, task, owners, start, end)
 ("298A", "Topic, proposal, literature and tool survey", "Team", D(1, 20), D(2, 20)),
 ("298A", "Kaggle ingestion, cleaning, time split", "Prajwal", D(2, 10), D(3, 5)),
 ("298A", "Neo4j load, degree + Leiden features", "Prajwal", D(2, 25), D(3, 31)),
 ("298A", "XGBoost baseline + graph-enhanced model", "Keith, Om", D(3, 15), D(4, 20)),
 ("298A", "LLM investigator v1 (prompt variants)", "Aishwarya", D(3, 20), D(4, 25)),
 ("298A", "Streamlit dashboard, tests, 298A report", "Team", D(4, 15), D(5, 11)),
 ("298B", "Clean split, leak-free pattern features (M4)", "Prajwal", D(9, 1), D(10, 3)),
 ("298B", "Fine-tuned LLMs v2 (5 models), backend", "Keith", D(9, 1), D(10, 31)),
 ("298B", "React dashboard + live replay", "Keith, Aishwarya", D(9, 20), D(11, 2)),
 ("298B", "GNN, class-weight sweep, calibration, MLflow", "Prajwal", D(10, 20), D(11, 1)),
 ("298B", "v3 cases, retrieval, verifier, eval sets", "Prajwal", D(11, 28), D(11, 29)),
 ("298B", "SFT v3: Llama + Gemma on Modal", "Prajwal, Keith", D(11, 29), D(12, 1)),
 ("298B", "Frozen test run, docs, Drive, registry", "Prajwal", D(12, 1), D(12, 1)),
 ("298B", "Case workflow + live demo dashboard", "Prajwal, Keith, Aishwarya", D(12, 1), D(12, 4)),
 ("298B", "Final report, slides, poster, video", "Aishwarya, Team", D(12, 3), D(12, 5)),
]
miles = [("WB1 + Demo 1", D(10, 5)), ("WB2 + Demo 2", D(11, 2)), ("Final", D(12, 5))]
fig, ax = plt.subplots(figsize=(13, 7))
for i, (ph, t, who, s, e) in enumerate(tasks):
    col = "#5b8fd6" if ph == "298A" else "#0b4fa8"
    ax.barh(i, max((e - s).days, 2), left=s, color=col, height=0.6)
    ax.text(e if (e - s).days > 2 else s, i, f"  {who}", va="center", fontsize=9.5, color=MUTED)
ax.set_yticks(range(len(tasks)), [f"{t}" for _, t, *_ in tasks], fontsize=10); ax.invert_yaxis()
for k, (n, d) in enumerate(miles):
    ax.axvline(d, color="#c8323c", lw=1, ls=":"); ax.text(d, -0.7 - 0.6 * (k % 2), n, color="#c8323c", fontsize=9, ha="right" if k < 2 else "center")
ax.axvspan(D(5, 12), D(8, 18), color="#f1f4f8"); ax.text(D(6, 30), 7, "summer break", color=MUTED, ha="center")
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.set_xlim(D(1, 15), D(12, 20)); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Project schedule, Jan-Dec 2026 (light: DATA 298A, dark: DATA 298B; all tasks done except the final report)", loc="left", fontsize=12, color=INK)
save(fig, "F7_gantt.png")

# 8. PERT chart of the 298B critical path
nodes = {"A": ("A. Clean split +\nleak-free features", 0, 2), "B": ("B. Detector M4\n+ threshold", 1, 2), "C": ("C. Point-in-time\ncase builder", 2, 2),
         "D": ("D. Retrieval +\nverifier + rules", 3, 2.9), "E": ("E. Eval sets\n(dev 400 / test 500)", 3, 1.1), "F": ("F. OOF scores +\nSFT set (2,400)", 4, 2),
         "G": ("G. QLoRA training\n(Llama, Gemma)", 5, 2), "H": ("H. Dev evaluation\n+ model choice", 6, 2), "I": ("I. Frozen test\n(run once)", 7, 2.9),
         "J": ("J. Dashboard +\nlive serving", 7, 1.1), "K": ("K. Report, slides,\nposter, video", 8, 2)}
edges = ["AB", "BC", "CD", "CE", "DF", "EF", "FG", "GH", "HI", "HJ", "IK", "JK"]; crit = {"AB", "BC", "CD", "DF", "FG", "GH", "HI", "IK"}
fig, ax = plt.subplots(figsize=(16, 4.2)); ax.axis("off")
P = {k: (x * 2.05, y) for k, (_, x, y) in nodes.items()}
for a, b in edges:
    (x1, y1), (x2, y2) = P[a], P[b]
    ax.annotate("", xy=(x2 - 0.82, y2), xytext=(x1 + 0.82, y1), arrowprops=dict(arrowstyle="-|>", color="#c8323c" if a + b in crit else MUTED, lw=2 if a + b in crit else 1.2))
for k, (lab, _, _) in nodes.items():
    x, y = P[k]; on = any(k in e for e in crit)
    ax.add_patch(FancyBboxPatch((x - 0.8, y - 0.42), 1.6, 0.84, boxstyle="round,pad=0.02", fc="#eef4fc" if on else "white", ec="#c8323c" if on else MUTED, lw=1.5))
    ax.text(x, y, lab, ha="center", va="center", fontsize=9, color=INK)
ax.set_xlim(-1, 17.4); ax.set_ylim(0.4, 3.5)
ax.set_title("PERT chart, DATA 298B investigator work (red: critical path)", loc="left", fontsize=12, color=INK)
save(fig, "F8_pert.png")

# 9. v3 system architecture
boxes = [("IBM AML HI-Medium\n31.9M transactions", 0, 2), ("Leak-free features\n+ M4 XGBoost\n(threshold 0.773)", 1, 2), ("Point-in-time\ncase builder\n11 evidence items", 2, 2),
         ("Llama 3.1 8B\n+ score-dropout LoRA\n(vLLM on Modal, L40S)", 3, 2.9), ("Rules investigator\n(fallback + baseline)", 3, 1.1), ("Verifier\ncitations, numbers,\nschema; 1 retry", 4, 2),
         ("Case API\n(Python, :8765)", 5, 2), ("React dashboard\nqueue, case tabs,\nAsk, decisions", 6, 2), ("Base Llama 3.1 8B\n(Ask answers,\nchecked sentences)", 5, 3.3),
         ("MLflow, Drive v3_final,\nmodel registry (hashes)", 5, 0.7)]
fig, ax = plt.subplots(figsize=(16, 4.6)); ax.axis("off"); Q = {}
for lab, x, y in boxes:
    X = x * 2.45; Q[lab] = (X, y)
    ax.add_patch(FancyBboxPatch((X - 1.07, y - 0.48), 2.14, 0.96, boxstyle="round,pad=0.02", fc="#eef4fc", ec="#0b4fa8", lw=1.3)); ax.text(X, y, lab, ha="center", va="center", fontsize=9, color=INK)
L = [b[0] for b in boxes]
for a, b in [(0, 1), (1, 2), (2, 3), (2, 4), (3, 5), (4, 5), (5, 6), (6, 7), (8, 6), (6, 9)]:
    (x1, y1), (x2, y2) = Q[L[a]], Q[L[b]]
    if x1 == x2:
        sgn = 1 if y2 < y1 else -1
        start, end = (x1, y1 - sgn * 0.5), (x2, y2 + sgn * 0.5)
    else:
        start, end = (x1 + 1.09, y1), (x2 - 1.09, y2)
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.3))
ax.set_xlim(-1.2, 15.9); ax.set_ylim(0.1, 3.9)
ax.set_title("Final system: detect, build the case, investigate, verify, review", loc="left", fontsize=12, color=INK)
save(fig, "F9_architecture_v3.png")
