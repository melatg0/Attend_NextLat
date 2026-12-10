"""
Figures for the detour breakdown and the proxy-head probe, in the paper-figure style
(one column wide, panels stacked, 8-9pt text at printed size; see make_paper_figures.py).

  paper_fig4_detour_breakdown.pdf   (a) how each model's paired detour trips end, 255k;
                                    (b) illegal-turn trips: while detours are forced vs after the trip is lost
  paper_fig5_backbone.pdf           (a) swap test: latent error vs rollout depth on detoured trips;
                                    (b) backbone probability on nonexistent turns, same detoured prefixes
  paper_figA1_detour_checkpoints.pdf illegal-turn trips and destination reached, 100k-255k
  paper_figA2_proxy_gap.pdf         proxy vs real heads (1 - R^2) by rollout depth

Inputs: output/results/detour_breakdown/<ckpt>/detour_breakdown.json (scripts/manhattan/analyze_detours.py)
        output/results/proxy_heads/255k/proxy_heads.json (scripts/manhattan/probe_proxy_heads.py)
Usage (repo root): python scripts/attend/make_extra_figures.py [--out figures/paper]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figures as mf  # noqa: E402
import make_paper_figures as pf  # noqa: E402  (rcParams, COL_W, save with font check)
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

KEYS = ["nextlat", "learned_share010", "learned", "learned_share050"]
NAMES = {"nextlat": "NextLat", "learned_share010": "Share 0.10", "learned": "Share 0.25",
         "learned_share050": "Share 0.50"}
JSON_NAME = {"nextlat": "NextLat", "learned_share010": "Share 0.10", "learned": "Share 0.25",
             "learned_share050": "Share 0.50"}
CKPTS = ["100k", "150k", "200k", "255k"]
INK, MUTED = "#222222", "#666666"
# Trip outcomes: legal outcomes in grays (darkest = best), illegal in red; illegal split by phase
OUTCOMES = [("reached", "Reached destination", "#4a4a4a"), ("wrong_end", "Legal, stopped elsewhere", "#9b9b9b"),
            ("no_end", "Legal, ran out of steps", "#cfcfcf"), ("illegal", "Illegal turn", "#d64545")]
ACTIVE, LOST = "#a32626", "#ef9a9a"


def load_breakdown(root, ck):
    return json.load(open(os.path.join(root, "detour_breakdown", ck, "detour_breakdown.json")))


def outcome_shares(rows):
    n = len(rows)
    return {k: 100 * sum(r["outcome"] == k for r in rows) / n for k, _, _ in OUTCOMES}


def illegal_split(rows):
    bad = [r for r in rows if r["outcome"] == "illegal"]
    active = sum(r["illegal_while_feasible"] for r in bad)
    return active, len(bad) - active


def model_axis(ax):
    y = list(range(len(KEYS)))[::-1]
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES[k] for k in KEYS])
    ax.tick_params(axis="y", length=0)
    for lab, k in zip(ax.get_yticklabels(), KEYS):
        lab.set_color(INK)
    return y


def fig4(root, out):
    d = load_breakdown(root, "255k")
    fig, (a, b) = plt.subplots(2, 1, figsize=(pf.COL_W, 3.55), gridspec_kw=dict(height_ratios=[1, 1]))
    y = model_axis(a)
    for yi, k in zip(y, KEYS):
        s = outcome_shares(d[JSON_NAME[k]]["rows"])
        left = 0
        for key, label, color in OUTCOMES:
            a.barh(yi, s[key], left=left, height=0.62, color=color, edgecolor="white", linewidth=0.8,
                   label=label if yi == y[0] else None)
            if key in ("reached", "illegal"):
                a.text(left + s[key] / 2, yi, f"{s[key]:.1f}", ha="center", va="center", fontsize=8,
                       color="white" if key == "reached" else INK)
            left += s[key]
    a.set_xlim(0, 100)
    a.set_xlabel("Share of 1,000 paired detour trips (%)")
    a.set_title("(a) How trips end (255k)", loc="left")
    a.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.42, 1.12), columnspacing=0.9, handlelength=1.0)

    y = model_axis(b)
    for yi, k in zip(y, KEYS):
        act, lost = illegal_split(d[JSON_NAME[k]]["rows"])
        b.barh(yi, act, height=0.62, color=ACTIVE, edgecolor="white", linewidth=0.8,
               label="Detours still forced" if yi == y[0] else None)
        b.barh(yi, lost, left=act, height=0.62, color=LOST, edgecolor="white", linewidth=0.8,
               label="Trip already lost" if yi == y[0] else None)
        b.text(act / 2, yi, str(act), ha="center", va="center", fontsize=8, color="white")
        b.text(act + lost / 2, yi, str(lost), ha="center", va="center", fontsize=8, color=INK)
    b.set_xlim(0, 200)
    b.set_xlabel("Trips with an illegal turn (of 1,000)")
    b.set_title("(b) When the first illegal turn happens", loc="left")
    handles, labels = b.get_legend_handles_labels()
    fig.tight_layout(h_pad=0.6, rect=(0, 0.06, 1, 0.94))
    fig.legend(handles, labels, ncol=2, loc="lower center", bbox_to_anchor=(0.55, 0.0), handlelength=1.0)
    pf.save(fig, out, "paper_fig4_detour_breakdown")


def fig5(root, out):
    p = json.load(open(os.path.join(root, "proxy_heads", "255k", "proxy_heads.json")))
    ks = [1, 2, 4, 8]
    fig, (a, b) = plt.subplots(2, 1, figsize=(pf.COL_W, 3.9), gridspec_kw=dict(height_ratios=[1.15, 1]))
    det = lambda m, mode, k: p[JSON_NAME[m]]["detoured"][f"{mode}/k{k}"]
    lines = [("nextlat", "trained", "-", "NextLat"),
             ("learned", "trained", "-", "Share 0.25, as trained"),
             ("learned", "all_proxy", ":", "Share 0.25, proxies every step"),
             ("learned", "real_heads", "--", "Share 0.25, real heads every step")]
    for m, mode, ls, label in lines:
        a.plot(ks, [det(m, mode, k)["nsl1"] for k in ks], ls=ls, color=mf.COLORS[m], marker=mf.MARKERS[m],
               markersize=4, label=label)
    a.set_yscale("log")
    a.set_ylim(0.008, 0.5)
    a.set_xscale("log", base=2)
    a.set_xticks(ks)
    a.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    a.yaxis.set_minor_formatter(mticker.NullFormatter())
    a.set_xlabel("Rollout depth k")
    a.set_ylabel("Latent error (log)")
    a.grid(axis="y", which="major", color="#e6e6e6")
    a.set_title("(a) Swap test on detoured trips", loc="left")
    a.legend(loc="upper left", handlelength=2.2)

    y = model_axis(b)
    h = 0.36
    for yi, k in zip(y, KEYS):
        r = det(k, "trained", 1)
        allp, late = 100 * (1 - r["legal_real"]), 100 * (1 - r["legal_real_late"])
        b.barh(yi + h / 2, allp, height=h, color=mf.COLORS[k], edgecolor="white", linewidth=0.6,
               label="All positions" if yi == y[0] else None)
        b.barh(yi - h / 2, late, height=h, color="white", edgecolor=mf.COLORS[k], hatch="/////", linewidth=0.8,
               label="Positions $\\geq$ 70" if yi == y[0] else None)
        b.text(allp + 0.03, yi + h / 2, f"{allp:.2f}", va="center", fontsize=8, color=INK)
        b.text(late + 0.03, yi - h / 2, f"{late:.2f}", va="center", fontsize=8, color=INK)
    b.set_xlim(0, 3.1)
    b.set_xlabel("Next-token probability on nonexistent turns (%)")
    b.set_title("(b) Backbone on the same detoured prefixes", loc="left")
    leg = b.legend(loc="upper right", handlelength=1.4)
    for hnd in leg.legend_handles if hasattr(leg, "legend_handles") else leg.legendHandles:
        hnd.set_edgecolor(MUTED)
        if hnd.get_hatch() is None:
            hnd.set_facecolor(MUTED)
    fig.tight_layout(h_pad=0.8)
    pf.save(fig, out, "paper_fig5_backbone")


def figA1(root, out):
    data = {ck: load_breakdown(root, ck) for ck in CKPTS}
    x = [100, 150, 200, 255]
    fig, (a, b) = plt.subplots(2, 1, figsize=(pf.COL_W, 3.5), sharex=True)
    for k in KEYS:
        ill = [outcome_shares(data[ck][JSON_NAME[k]]["rows"])["illegal"] for ck in CKPTS]
        reach = [outcome_shares(data[ck][JSON_NAME[k]]["rows"])["reached"] for ck in CKPTS]
        a.plot(x, ill, color=mf.COLORS[k], marker=mf.MARKERS[k], markersize=4, label=NAMES[k])
        b.plot(x, reach, color=mf.COLORS[k], marker=mf.MARKERS[k], markersize=4)
    a.set_ylabel("Illegal-turn trips (%)")
    a.set_title("(a) Trips with an illegal turn", loc="left")
    a.legend(ncol=2, loc="upper right", columnspacing=0.9)
    a.set_ylim(8, 30)
    b.set_ylabel("Reached destination (%)")
    b.set_title("(b) Trips that reach the destination", loc="left")
    b.set_ylim(40, 60)
    b.set_xticks(x)
    b.set_xticklabels([f"{v}k" for v in x])
    b.set_xlabel("Training step (1,000 paired detour trips per point)")
    for ax in (a, b):
        ax.grid(axis="y", color="#e6e6e6")
    fig.tight_layout(h_pad=0.6)
    pf.save(fig, out, "paper_figA1_detour_checkpoints")


def figA2(root, out):
    p = json.load(open(os.path.join(root, "proxy_heads", "255k", "proxy_heads.json")))
    ks = [1, 2, 4, 8]
    fig, (a, b) = plt.subplots(2, 1, figsize=(pf.COL_W, 3.4), sharex=True, sharey=True)
    for ax, s, title in ((a, "ordinary", "(a) Ordinary held-out trips"), (b, "detoured", "(b) Detoured trips")):
        for k in KEYS[1:]:
            ax.plot(ks, [p[JSON_NAME[k]][s][f"trained/k{d}"]["proxy_gap"] for d in ks], color=mf.COLORS[k],
                    marker=mf.MARKERS[k], markersize=4, label=NAMES[k])
        ax.set_title(title, loc="left")
        ax.set_ylabel("Proxy vs real heads\n(1 $-$ R$^2$)")
        ax.grid(axis="y", color="#e6e6e6")
    a.set_ylim(0, 0.22)
    a.legend(loc="upper left", ncol=3, columnspacing=0.9)
    b.set_xscale("log", base=2)
    b.set_xticks(ks)
    b.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    b.set_xlabel("Rollout depth k")
    fig.tight_layout(h_pad=0.6)
    pf.save(fig, out, "paper_figA2_proxy_gap")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="output/results")
    ap.add_argument("--out", default="figures/paper")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig4(args.results, args.out)
    fig5(args.results, args.out)
    figA1(args.results, args.out)
    figA2(args.results, args.out)


if __name__ == "__main__":
    main()
