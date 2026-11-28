"""Step 8: draw the end-to-end architecture diagram (reports/figures/fig_architecture.png)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from config import FIG

INK, INK2 = "#0b0b0b", "#52514e"
C = {"data": "#d6e6f8", "proc": "#fde3cf", "model": "#d4f1e4", "out": "#fbeec2"}
E = {"data": "#2a78d6", "proc": "#eb6834", "model": "#1baf7a", "out": "#c99000"}

# (x, y, kind, title, detail)
BOX = [
    (0.0, 3, "data", "1  Data sources", "EBA transparency files (CSV)\nEurostat API (JSON-stat)\nECB data portal (MIR)"),
    (1.0, 3, "data", "2  Ingestion & storage", "01_extract.py, 02_build_panel.py\n00_build_db.py -> SQLite\n6 tables, 2 views"),
    (2.0, 3, "proc", "3  Preprocessing", "scope and EUR 1m filters\ncomplete cases, lags\nwinsorise 1st/99th pct"),
    (2.0, 1.75, "proc", "4  EDA", "04_clean_eda.py\ndistributions, trends,\ncorrelations, VIF"),
    (1.0, 1.75, "proc", "5  Feature engineering", "y/y unemployment change\nlog assets, class dummies\nDER state, cross-border"),
    (0.0, 1.75, "model", "6  Models", "FE panel (RQ1-2)\nOLS / XGBoost / RF / MLP (RQ3)\nlogit / XGBoost / RF / MLP (RQ4)"),
    (0.0, 0.5, "model", "7  Evaluation", "out-of-time test, rolling origin\nDiebold-Mariano, DeLong\nSHAP, calibration"),
    (1.0, 0.5, "out", "8  Deployment", "07_score_quarter.py (batch)\nsaved XGBoost model\nalert list + top-3 drivers"),
    (2.0, 0.5, "out", "9  Users", "dashboard.html, CSV\nrisk & validation teams\nsupervisors"),
]
W, H, SX, SY = 0.86, 0.95, 3.0, 1.0

fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=220)
pos = {}
for i, (x, y, k, t, d) in enumerate(BOX):
    X, Y = x * SX, y * SY
    ax.add_patch(FancyBboxPatch((X, Y), W * SX, H, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=C[k], ec=E[k], lw=1.4))
    ax.text(X + 0.12, Y + H - 0.17, t, fontsize=10.5, weight="bold", color=INK, va="top")
    ax.text(X + 0.12, Y + H - 0.42, d, fontsize=8.4, color=INK2, va="top", linespacing=1.3)
    pos[i] = (X, Y)


def arrow(a, b, side):
    (xa, ya), (xb, yb) = pos[a], pos[b]
    if side == "r":   s, e = (xa + W * SX, ya + H / 2), (xb, yb + H / 2)
    elif side == "l": s, e = (xa, ya + H / 2), (xb + W * SX, yb + H / 2)
    else:             s, e = (xa + W * SX / 2, ya), (xb + W * SX / 2, yb + H)
    ax.annotate("", xy=e, xytext=s, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4, mutation_scale=13))


for a, b, s in [(0, 1, "r"), (1, 2, "r"), (2, 3, "d"), (3, 4, "l"), (4, 5, "l"), (5, 6, "d"), (6, 7, "r"), (7, 8, "r")]:
    arrow(a, b, s)
ax.annotate("", xytext=(pos[6][0] - 0.12, pos[6][1] + 0.3), xy=(pos[6][0] - 0.12, pos[5][1] + 0.65),
            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0, ls="--", mutation_scale=10))
ax.text(pos[6][0] - 0.2, pos[6][1] + 1.0, "tuning\nloop", fontsize=7.5, color=INK2, ha="right", va="center")

ax.legend([Patch(fc=C[k], ec=E[k]) for k in C], ["Data layer", "Preparation and analysis", "Modelling and testing",
          "Output and users"], loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=False, fontsize=9)
ax.set_xlim(-0.6, 3 * SX - 0.3); ax.set_ylim(0.35, 4.05); ax.axis("off")
plt.tight_layout(); plt.savefig(FIG / "fig_architecture.png", facecolor="white", bbox_inches="tight", pad_inches=0.08)
print("saved fig_architecture.png")
