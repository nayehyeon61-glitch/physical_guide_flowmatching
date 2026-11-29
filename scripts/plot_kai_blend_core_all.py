"""Every-parameter comparison against the original KAI: the best blend (++ blend) against KAI, and the core alone
against KAI, over all 65 forecast channels (z, q, t, u, v at 12 levels + t2m, msl, sp, skt, tcwv).

    python scripts/plot_kai_blend_core_all.py runs/kaiplus_1p5_daily_32y docs/kai_tendency_plusplus_1p5_daily_32y/figures/all 1980-2011

Reads <run>/score_pp.json; writes

  all1_heatmap_numbered.png      RMSE gain (%) of every channel x lead, with the numbers: ++ blend vs KAI | core vs KAI
  all2_heatmap_by_level.png      the same as variable x level grids, a dot where the 95 % interval contains zero
  all3_heatmap_by_group.png      the gain averaged over each variable group, with the numbers
  all4_heatmap_acc.png           ACC difference (x100) of every channel x lead: ++ blend - KAI | core - KAI
  all5_rmse_<group>.png          RMSE in physical units against lead, one panel per channel (z, q, t, u, v, surface)
  all6_acc_<group>.png           anomaly correlation against lead, one panel per channel
  all7_gain_profile.png          RMSE gain against pressure level at leads 1, 3, 5, 7, 10 (vertical profiles)
  all8_gain_vs_lead.png          RMSE gain against lead, one line per level, per variable group
  all9_skill_summary.png         65-channel nRMSE, mean ACC and their gains over KAI

Sign convention as everywhere in this project: a GAIN, + = better.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.plot_kai_plus_summary import (DIV, GRID, INK, LEVELS, LEVVARS, MUTED, SFC, SURFACE, base,  # noqa: E402
                                           groups_of, plt, save, setup)

BEST = "blend_core_plus_u64+core_plus_u64_s1@kai_ro"
CORE = "core_plus_u64"
MODELS = ["kai", BEST, CORE]
COL = {"kai": "#2a78d6", BEST: "#6250d6", CORE: "#1baf7a", "climatology": MUTED, "persistence": MUTED}
NAME = {"kai": "KAI (original)", BEST: "++ blend (fine-tuned KAI + two U-Net cores)", CORE: "core alone (U-Net u64)",
        "climatology": "climatology", "persistence": "persistence"}
SHORT = {"kai": "KAI", BEST: "++ blend", CORE: "core"}
CMP = [(BEST, "kai", "++ blend  against KAI"), (CORE, "kai", "core alone  against KAI")]
VARNAME = {"z": ("geopotential", "m²/s²", 1.0), "q": ("specific humidity", "g/kg", 1000.0),
           "t": ("temperature", "K", 1.0), "u": ("zonal wind", "m/s", 1.0), "v": ("meridional wind", "m/s", 1.0)}
SFCNAME = {"t2m": ("2 m temperature", "K", 1.0), "msl": ("mean sea level pressure", "hPa", 0.01),
           "sp": ("surface pressure", "hPa", 0.01), "skt": ("skin temperature", "K", 1.0),
           "tcwv": ("total column water vapour", "kg/m²", 1.0)}
GROUPS = LEVVARS + ["surface"]


def rows_all():
    """(row label, channel name) of the 65 forecast channels in group order."""
    r = [(f"{v}{q}", f"{v}{q}") for v in LEVVARS for q in LEVELS]
    return r + [(c, c) for c in SFC]


def unit(c):
    if c in SFCNAME:
        return SFCNAME[c]
    n, u, f = VARNAME[c[0]]
    return (f"{n} {c[1:]} hPa", u, f)


def pair(S, a, b):
    pr = S["pairs"][f"{a}/{b}"]
    sig = (np.array(pr["lo"]) > 0) | (np.array(pr["hi"]) < 0)
    return -100 * np.array(pr["rel"]), sig, pr


def heat(p, M, rows, L, vmax, first, fs=7.0, fmt="{:+.1f}", sig=None):
    im = p.pcolormesh(np.arange(L + 1) + 0.5, np.arange(len(rows) + 1), M, cmap=DIV, vmin=-vmax, vmax=vmax,
                      edgecolors=SURFACE, linewidth=1.0)
    for r in range(len(rows)):
        for d in range(L):
            v = M[r, d]
            t = fmt.format(v) + ("" if sig is None or sig[r, d] else "°")
            p.text(d + 1, r + 0.5, t, ha="center", va="center", fontsize=fs,
                   color="white" if abs(v) > 0.62 * vmax else INK)
    p.set_ylim(len(rows), 0)
    p.set_yticks(np.arange(len(rows)) + 0.5)
    p.set_yticklabels(rows if first else [], fontsize=fs + 1)
    p.set_xticks(np.arange(1, L + 1))
    p.set_xlabel("lead (days)")
    p.tick_params(length=0)
    for s in p.spines.values():
        s.set_visible(False)
    return im


def separators(p, L):
    for k in range(1, len(LEVVARS) + 1):
        p.axhline(12 * k, color=INK, lw=1.4)
    p.set_xlim(0.5, L + 0.5)


def all1(S, out, sub):
    L, ch = S["leads"], S["channels"]
    rows = rows_all()
    idx = [ch.index(c) for _, c in rows]
    vmax = 30.0
    fig, ax = plt.subplots(1, 2, figsize=(17, 26), gridspec_kw=dict(wspace=0.05, left=0.05, right=0.92, top=0.955,
                                                                     bottom=0.025))
    for i, (p, (a, b, ttl)) in enumerate(zip(ax, CMP)):
        g, sig, pr = pair(S, a, b)
        im = heat(p, g[:, idx].T, [r for r, _ in rows], L, vmax, i == 0, sig=sig[:, idx].T)
        separators(p, L)
        p.set_title(f"{ttl}    {pr['better_cells']} better / {pr['worse_cells']} worse of {65 * L} cells",
                    fontsize=11, loc="left")
    cb = fig.colorbar(im, cax=fig.add_axes([0.93, 0.025, 0.01, 0.93]), extend="both")
    cb.set_label(f"RMSE gain over KAI (%), colour clipped at +-{vmax:.0f}:  + (blue) = better,  - (red) = worse",
                 color=MUTED)
    cb.outline.set_visible(False)
    fig.suptitle("RMSE gain over the original KAI of every channel and lead (%; + = better; ° = 95 % interval "
                 "contains zero)\n" + sub, fontsize=11.5, x=0.05, ha="left", y=0.99)
    save(fig, out, "all1_heatmap_numbered.png")


def all2(S, out, sub):
    L = S["leads"]
    days = np.arange(1, L + 1)
    G = groups_of(S)
    vmax = 30.0
    fig = plt.figure(figsize=(19, 10.5))
    gs = fig.add_gridspec(2, 60, wspace=0.0, hspace=0.3, left=0.085, right=0.955, top=0.88, bottom=0.065)
    for r, (a, b, ttl) in enumerate(CMP):
        gain, sig, _ = pair(S, a, b)
        for i, g in enumerate(GROUPS):
            p = fig.add_subplot(gs[r, i * 9 + (1 if i else 0):i * 9 + 8 + (1 if i else 0)] if i < 5 else gs[r, 47:55])
            c = G[g]
            im = p.pcolormesh(np.arange(L + 1) + 0.5, np.arange(len(c) + 1), gain[:, c].T, cmap=DIV, vmin=-vmax,
                              vmax=vmax, edgecolors=SURFACE, linewidth=1.2)
            yy, xx = np.nonzero(~sig[:, c].T)
            p.scatter(xx + 1, yy + 0.5, s=6, color=MUTED, linewidths=0)
            p.set_ylim(len(c), 0)
            p.set_yticks(np.arange(len(c)) + 0.5)
            p.set_yticklabels([str(q) for q in LEVELS] if g != "surface" else SFC)
            if i not in (0, 5):
                p.set_yticklabels([])
            if i == 0:
                p.set_ylabel(ttl + "\n\nlevel (hPa)", color=INK)
            p.set_xticks(days)
            p.set_xlabel("lead (days)")
            nb, nw = int((sig[:, c] & (gain[:, c] > 0)).sum()), int((sig[:, c] & (gain[:, c] < 0)).sum())
            p.set_title(f"{g}   {nb} better / {nw} worse of {len(c) * L}", fontsize=10, loc="left")
            p.tick_params(length=0)
            for s in p.spines.values():
                s.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[:, 58:59]), extend="both")
    cb.set_label(f"RMSE gain over KAI (%), clipped at +-{vmax:.0f}:  + (blue) = better,  - (red) = worse", color=MUTED)
    cb.outline.set_visible(False)
    fig.suptitle("RMSE gain over the original KAI of every variable, level and lead: ++ blend (top), core alone "
                 "(bottom); a dot = the 95 % interval contains zero\n" + sub.replace("; ++", ";\n++"), fontsize=11.5, x=0.04, ha="left",
                 y=0.975)
    save(fig, out, "all2_heatmap_by_level.png")


def all3(S, out, sub):
    L = S["leads"]
    G = groups_of(S)
    vmax = 20.0
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(wspace=0.08, left=0.06, right=0.91, top=0.76,
                                                                      bottom=0.12))
    for i, (p, (a, b, ttl)) in enumerate(zip(ax, CMP)):
        gain = pair(S, a, b)[0]
        im = heat(p, np.array([[gain[d, G[g]].mean() for d in range(L)] for g in GROUPS]), GROUPS, L, vmax, i == 0,
                  9)
        p.set_title(ttl, fontsize=10.5, loc="left")
    cb = fig.colorbar(im, cax=fig.add_axes([0.92, 0.12, 0.01, 0.64]), extend="both")
    cb.set_label("RMSE gain over KAI (%)", color=MUTED)
    cb.outline.set_visible(False)
    fig.suptitle("RMSE gain over the original KAI by variable group and lead (%; + = better; mean over the 12 levels "
                 "or the 5 surface fields)\n" + sub, fontsize=11.5, x=0.06, ha="left", y=0.97)
    save(fig, out, "all3_heatmap_by_group.png")


def all4(S, out, sub):
    L, ch, A = S["leads"], S["channels"], S["arms"]
    rows = rows_all()
    idx = [ch.index(c) for _, c in rows]
    vmax = 8.0
    fig, ax = plt.subplots(1, 2, figsize=(17, 26), gridspec_kw=dict(wspace=0.05, left=0.05, right=0.92, top=0.955,
                                                                     bottom=0.025))
    k = np.array(A["kai"]["acc"])
    for i, (p, (a, b, ttl)) in enumerate(zip(ax, CMP)):
        d = 100 * (np.array(A[a]["acc"]) - k)
        im = heat(p, d[:, idx].T, [r for r, _ in rows], L, vmax, i == 0, fmt="{:+.1f}")
        separators(p, L)
        p.set_title(ttl.replace("against", "minus"), fontsize=11, loc="left")
    cb = fig.colorbar(im, cax=fig.add_axes([0.93, 0.025, 0.01, 0.93]), extend="both")
    cb.set_label(f"anomaly correlation difference x 100, clipped at +-{vmax:.0f}:  + (blue) = better", color=MUTED)
    cb.outline.set_visible(False)
    fig.suptitle("Anomaly correlation (ACC) difference to the original KAI of every channel and lead (x 100; "
                 "+ = better)\n" + sub, fontsize=11.5, x=0.05, ha="left", y=0.99)
    save(fig, out, "all4_heatmap_acc.png")


def per_channel(S, out, sub, key, stem):
    days = np.arange(1, S["leads"] + 1)
    ch, A = S["channels"], S["arms"]
    G = {g: [ch[i] for i in v] for g, v in groups_of(S).items()}
    refs = ["climatology", "persistence"] if key == "rmse" else []
    for g in GROUPS:
        cs = G[g]
        nr, nc = (3, 4) if len(cs) == 12 else (2, 3)
        fig, ax = plt.subplots(nr, nc, figsize=((4.6 if len(cs) == 12 else 6.6) * nc, 3.7 * nr + 0.8),
                               gridspec_kw=dict(wspace=0.25, hspace=0.55, left=0.05, right=0.99, top=0.8,
                                                bottom=0.07))
        ax = ax.ravel()
        for j, c in enumerate(cs):
            p = ax[j]
            n, u, f = unit(c)
            if key == "rmse":
                base(p, f"RMSE {c}  ({u})", days, xlabel=j >= len(cs) - nc)
            else:
                base(p, f"ACC {c}", days, xlabel=j >= len(cs) - nc)
            for m in refs + MODELS:
                y = np.array(A[m][key])[:, ch.index(c)] * (f if key == "rmse" else 1.0)
                p.plot(days, y, color=COL[m], lw=1.3 if m in refs else 2.1,
                       ls={"climatology": (0, (5, 3)), "persistence": (0, (1, 2))}.get(m, "-"),
                       marker=None if m in refs else "o", ms=3, label=NAME[m])
            if key == "rmse":
                kai_y = np.array(A["kai"]["rmse"])[:, ch.index(c)]
                top = 1.15 * max(np.array(A[m]["rmse"])[:, ch.index(c)].max() for m in MODELS) * f
                p.set_ylim(0, top)
                gb = -100 * (np.array(A[BEST]["rmse"])[:, ch.index(c)] / kai_y - 1)
                gc = -100 * (np.array(A[CORE]["rmse"])[:, ch.index(c)] / kai_y - 1)
                p.set_title(f"RMSE {c}  ({u})\ngain vs KAI d1/d5/d10:  blend {gb[0]:+.0f}/{gb[4]:+.0f}/{gb[-1]:+.0f} %,"
                            f"  core {gc[0]:+.0f}/{gc[4]:+.0f}/{gc[-1]:+.0f} %", fontsize=9, loc="left")
            else:
                p.axhline(0.6, color=GRID, lw=1.2, ls="--")
                p.set_ylim(None, 1.0)
        for p in ax[len(cs):]:
            p.set_visible(False)
        ttl = (f"{VARNAME[g][0]} ({VARNAME[g][1]})" if g in VARNAME else "surface fields")
        what = "RMSE in physical units (lower = better)" if key == "rmse" else "anomaly correlation (higher = better)"
        h, lab = ax[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.05, 0.905), ncol=len(lab), fontsize=9.5)
        fig.suptitle(f"KAI, ++ blend and core alone: {what}, {ttl}" + (", every level" if g != "surface" else "") + "\n" + sub.replace("; ++", ";\n++"), fontsize=11.5, x=0.05,
                     ha="left", y=0.975)
        save(fig, out, f"{stem}_{g}.png")


def all7(S, out, sub):
    G = groups_of(S)
    leads = [1, 3, 5, 7, 10]
    lc = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, len(leads)))
    fig, ax = plt.subplots(2, 5, figsize=(20, 10), sharey=True, gridspec_kw=dict(wspace=0.12, hspace=0.3, left=0.05,
                                                                                 right=0.99, top=0.84, bottom=0.07))
    y = np.arange(len(LEVELS))
    for r, (a, b, ttl) in enumerate(CMP):
        gain = pair(S, a, b)[0]
        for i, v in enumerate(LEVVARS):
            p = ax[r, i]
            p.axvline(0, color=INK, lw=0.8)
            for k, d in enumerate(leads):
                p.plot(gain[d - 1, G[v]], y, color=lc[k], lw=2, marker="o", ms=3.5, label=f"day {d}")
            p.set_yticks(y)
            p.set_yticklabels(LEVELS)
            p.set_ylim(len(LEVELS) - 0.5, -0.5)
            p.grid(color=GRID, lw=0.8)
            p.tick_params(length=0)
            for s in ("top", "right"):
                p.spines[s].set_visible(False)
            p.set_title(f"{ttl}:  {VARNAME[v][0]} ({v})", fontsize=10, loc="left")
            if r == 1:
                p.set_xlabel("RMSE gain over KAI (%; + = better)")
            if i == 0:
                p.set_ylabel("level (hPa)")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.05, 0.915), ncol=len(lab), fontsize=9.5)
    fig.suptitle("Vertical profile of the RMSE gain over the original KAI at leads 1, 3, 5, 7, 10 days "
                 "(top: ++ blend, bottom: core alone)\n" + sub, fontsize=11.5, x=0.05, ha="left", y=0.975)
    save(fig, out, "all7_gain_profile.png")


def all8(S, out, sub):
    days = np.arange(1, S["leads"] + 1)
    G = groups_of(S)
    fig, ax = plt.subplots(2, 6, figsize=(24, 9.5), sharey="row", gridspec_kw=dict(wspace=0.1, hspace=0.32,
                                                                                    left=0.04, right=0.99, top=0.84,
                                                                                    bottom=0.07))
    for r, (a, b, ttl) in enumerate(CMP):
        gain = pair(S, a, b)[0]
        for i, g in enumerate(GROUPS):
            p = ax[r, i]
            base(p, f"{ttl}:  {g}", days, zero=0.0, xlabel=r == 1)
            c = G[g]
            labels = [str(q) for q in LEVELS] if g != "surface" else SFC
            cm = plt.get_cmap("plasma" if g != "surface" else "tab10")(np.linspace(0, 0.85, len(c)) if g != "surface"
                                                                        else np.arange(len(c)))
            for k, j in enumerate(c):
                p.plot(days, gain[:, j], color=cm[k], lw=1.4, label=labels[k])
            p.plot(days, gain[:, c].mean(1), color=INK, lw=3, label="mean")
            if r == 1 and g == "surface":
                p.legend(fontsize=8, ncol=2, loc="lower right")
            if i == 0:
                p.set_ylabel("RMSE gain over KAI (%)")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, ["level (hPa):  " + lab[0]] + lab[1:], loc="upper left", bbox_to_anchor=(0.04, 0.925),
               ncol=len(lab), fontsize=9.5)
    fig.suptitle("RMSE gain over the original KAI against lead, one line per level (top: ++ blend, bottom: core "
                 "alone; + = better)\n" + sub, fontsize=11.5, x=0.04, ha="left", y=0.975)
    save(fig, out, "all8_gain_vs_lead.png")


def all9(S, out, sub):
    days = np.arange(1, S["leads"] + 1)
    A, P = S["arms"], S["paired_vs_kai"]
    fig, ax = plt.subplots(1, 4, figsize=(21, 5.8), gridspec_kw=dict(wspace=0.3, left=0.035, right=0.99, top=0.74,
                                                                      bottom=0.11))
    p = ax[0]
    base(p, "65-channel normalized RMSE (lower = better)", days)
    for m in ["climatology", "persistence"] + MODELS:
        p.plot(days, A[m]["nrmse"], color=COL[m], lw=2,
               ls={"climatology": (0, (5, 3)), "persistence": (0, (1, 2))}.get(m, "-"), label=NAME[m])
    p.set_ylim(0, 0.75)
    h, lab = p.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.035, 0.86), ncol=len(lab), fontsize=9.5)
    p = ax[1]
    base(p, "mean anomaly correlation (higher = better)", days)
    for m in MODELS:
        p.plot(days, A[m]["acc_mean"], color=COL[m], lw=2, marker="o", ms=3, label=SHORT[m])
    p.legend(fontsize=9, loc="lower left")
    p = ax[2]
    base(p, "nRMSE gain over KAI (%; + = better; band = 95 % interval)", days, zero=0.0)
    for m in (BEST, CORE):
        g, lo, hi = (-100 * np.array(P[m][k]) for k in ("nrmse_rel", "nrmse_hi", "nrmse_lo"))
        p.fill_between(days, lo, hi, color=COL[m], alpha=0.18, lw=0)
        p.plot(days, g, color=COL[m], lw=2, label=SHORT[m])
    p.legend(fontsize=9, loc="lower right")
    p = ax[3]
    base(p, "ACC gain over KAI (difference; + = better)", days, zero=0.0)
    for m in (BEST, CORE):
        p.plot(days, np.array(A[m]["acc_mean"]) - np.array(A["kai"]["acc_mean"]), color=COL[m], lw=2,
               label=SHORT[m])
    p.legend(fontsize=9, loc="lower right")
    fig.suptitle("KAI, ++ blend and core alone: overall skill against lead time\n" + sub, fontsize=11.5, x=0.035,
                 ha="left", y=0.97)
    save(fig, out, "all9_skill_summary.png")


def main():
    run, out = sys.argv[1], sys.argv[2]
    years = sys.argv[3] if len(sys.argv) > 3 else "2012-15"
    os.makedirs(out, exist_ok=True)
    S = json.load(open(os.path.join(run, "score_pp.json")))
    sub = (f"ERA5 daily means at 1.5 deg, trained on {years}, {S['ics']} initial conditions of 2017; "
           "++ blend = fine-tuned KAI blended with two U-Net cores (u64, seeds 0 and 1); core = one U-Net core alone")
    setup()
    all1(S, out, sub)
    all2(S, out, sub)
    all3(S, out, sub)
    all4(S, out, sub)
    per_channel(S, out, sub, "rmse", "all5_rmse")
    per_channel(S, out, sub, "acc", "all6_acc")
    all7(S, out, sub)
    all8(S, out, sub)
    all9(S, out, sub)


if __name__ == "__main__":
    main()
