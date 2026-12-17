"""Figures 1 and 2 of Paper 1.

Figure 1 (figures/fig_window.pdf): systematic gain, noise cost and rejection rates by window length, with and
without a systematic gain, from results/fredmd/example71.json and example71_boundary.json
(written by run_example71.py and run_example71_boundary.py).
Figure 2 (figures/fig_fredmd_rows.pdf): squared norm of the standardised FRED-MD predictor rows and the
noise load ||a_t||^2 of the ridge forecasts (T = 120, z = 1), from results/fredmd/fredmd_rows.json.

Run from anywhere: python code/make_figures.py
"""
import json, datetime as dt
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "fredmd"
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
NAVY, ORANGE, GREY, TEAL = "#1f3a93", "#d95f02", "#8c8c8c", "#1b9e77"
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def letter(ax, s, dx=-0.2):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


# Figure 1
e = json.loads((RES / "example71.json").read_text())
eb = json.loads((RES / "example71_boundary.json").read_text())
cells = sorted([c for c in e["cells"] if c["innov"] == "normal"], key=lambda c: c["T"])
cb = sorted(eb["cells"], key=lambda c: c["T"])
T = np.array([c["T"] for c in cells]); mu = np.array([c["mubar"] for c in cells]); psi = np.array([c["Psi"] for c in cells])
rej = {k: np.array([c[k]["rej5"] for c in cells]) for k in ["DM", "CW", "CC"]}
rejb = {k: np.array([c[k]["rej5"] for c in cb]) for k in ["DM", "CW", "CC"]}
Ts = e["Tstar_closed_form"]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(6.5, 2.5), gridspec_kw=dict(wspace=0.45))
a1.axhline(0, color=GREY, lw=0.6)
a1.plot(T, mu, "-o", ms=2.5, color=NAVY, lw=1.4, label="systematic gain")
a1.plot(T, psi, "-o", ms=2.5, color=ORANGE, lw=1.4, label="noise cost")
a1.plot(T, mu - psi, "--", color="k", lw=1.0, label="MSE gain, fitted")
a1.axvline(Ts, color=GREY, lw=0.8, ls=":"); a1.text(Ts + 1, -0.31, "$T^\\ast$", color=GREY, fontsize=7)
a1.legend(loc="upper right", handlelength=1.4); a1.set_ylim(-0.35, 0.85)
a1.set_ylabel("Mean-square difference"); a1.set_title("Gain vs noise cost")
style = [("CC", NAVY, "NC", "-"), ("CW", TEAL, "Clark–West", ":"), ("DM", ORANGE, "Diebold–Mariano", "-")]
for ax, R, ttl in [(a2, rej, "Signal present"), (a3, rejb, "No systematic gain")]:
    for k, col, lab, ls in style:
        ax.plot(T, R[k], ls, marker="o", ms=2.5, color=col, lw=1.4, label=lab)
    ax.axhline(0.05, color=GREY, lw=0.6, ls="--"); ax.axvline(Ts, color=GREY, lw=0.8, ls=":")
    ax.set_ylim(-0.03, 1.05); ax.set_ylabel("Rejection rate"); ax.set_title(ttl)
a2.legend(loc="center left", bbox_to_anchor=(0.03, 0.55), handlelength=1.4)
for ax, L in zip((a1, a2, a3), "abc"):
    ax.set_xlim(10, 62); ax.set_xlabel("Window $T$ (months)"); letter(ax, L, -0.3)
fig.savefig(OUT / "fig_window.pdf"); plt.close(fig)
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})

# Figure 2
fd = json.loads((RES / "fredmd_rows.json").read_text())
d2 = lambda s: dt.date(int(s[:4]), int(s[5:7]), 15)
x = [d2(s) for s in fd["dates"]]; rn = np.array(fd["rownorm2"])
xo = [d2(s) for s in fd["psi_T120"]["origin_dates"]]; ps = np.array(fd["psi_T120"]["psi"])
fig, (b1, b2) = plt.subplots(2, 1, figsize=(6.5, 3.6), sharex=True, gridspec_kw=dict(hspace=0.45))
b1.plot(x, rn, color=NAVY, lw=0.7); b1.set_yscale("log"); b1.axhline(np.median(rn), color=GREY, lw=0.6, ls="--")
b1.set_ylabel("Squared row norm"); b1.set_title("One month of predictors lies far outside the rest (April 2020)")
i = int(rn.argmax()); b1.annotate("2020:04", (x[i], rn[i]), xytext=(-48, -6), textcoords="offset points", fontsize=8, ha="right", arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
b2.plot(xo, ps, color=ORANGE, lw=0.7); b2.set_yscale("log"); b2.axhline(np.median(ps), color=GREY, lw=0.6, ls="--")
b2.set_ylabel(r"Noise load $\|a_t\|^2$"); b2.set_title("The forecast made from it carries a hundred times the median noise load")
j = int(ps.argmax()); b2.annotate("2020:04", (xo[j], ps[j]), xytext=(-48, -6), textcoords="offset points", fontsize=8, ha="right", arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
b2.xaxis.set_major_locator(mdates.YearLocator(10)); b2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
for ax in (b1, b2):
    ax.margins(x=0.01)
letter(b1, "a", -0.13); letter(b2, "b", -0.13)
fig.savefig(OUT / "fig_fredmd_rows.pdf"); plt.close(fig)
print("wrote", OUT / "fig_window.pdf", OUT / "fig_fredmd_rows.pdf")
