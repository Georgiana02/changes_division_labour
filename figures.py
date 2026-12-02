import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import config as K

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "xtick.major.size": 3, "ytick.major.size": 3,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
YEARS, REF = K.YEARS, K.REF


# Output
def _notebook():
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False


def save(fig, folder, name, show=True):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", bbox_inches="tight")
    if show and _notebook():
        from IPython.display import display
        display(fig)
    plt.close(fig)
    print(f"saved {folder / name}.png / .pdf")


def _coef_table(est, st, group, outcomes, corpora=("plos", "nature"), scale=1.0):
    s = est[(est.set == st) & (est.group == group) & est.corpus.isin(corpora) & est.outcome.isin(outcomes)].copy()
    s[["b", "se", "trend"]] = s[["b", "se", "trend"]] * scale
    s["corpus"] = s["corpus"].map(K.CORPORA)
    t = s.pivot_table(index=["outcome", "year"], columns="corpus", values=["b", "se", "trend"])
    t = t.swaplevel(0, 1, axis=1).sort_index(axis=1, level=0)
    t = t.reindex(outcomes, level=0)
    return t.round(4)


# Figures 2 and 3
def _shade(ax, every=1):
    ax.axvspan(REF + 0.5, YEARS[-1] + 0.5, color=K.SHADE, lw=0, zorder=0)
    ax.yaxis.grid(True, color=K.GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0, color="0.35", lw=0.7, zorder=1)
    ax.set_xlim(YEARS[0] - 0.5, YEARS[-1] + 0.5)
    ax.set_xticks(YEARS[::every])


def _series(ax, est, st, group, outcome, scale=1.0, label_end=False):
    texts = []
    for corp in ["plos", "nature"]:
        s = est[(est.set == st) & (est.group == group) & (est.corpus == corp) & (est.outcome == outcome)]
        s = s.sort_values("year")
        x = s.year.values + (-0.08 if corp == "plos" else 0.08)
        ax.plot(s.year.values, s.trend.values * scale, ls=(0, (4, 2.5)), lw=0.9, color=K.COL[corp], alpha=0.8, zorder=2)
        ax.errorbar(x, s.b.values * scale, yerr=1.96 * s.se.values * scale, color=K.COL[corp], lw=1.3,
                    marker=K.MARK[corp], ms=3.4, mew=0, elinewidth=0.9, capsize=0, zorder=3)
        if label_end:
            texts.append(ax.annotate(K.CORPORA[corp], (YEARS[-1] + 0.45, s.b.values[-1] * scale), fontsize=7,
                                     color="0.15", va="center", annotation_clip=False))
    if len(texts) == 2:
        lo, hi = ax.get_ylim()
        gap = 0.06 * (hi - lo)
        y0, y1 = texts[0].xy[1], texts[1].xy[1]
        if abs(y0 - y1) < gap:
            mid = (y0 + y1) / 2
            up, dn = (texts[0], texts[1]) if y0 >= y1 else (texts[1], texts[0])
            up.xy, dn.xy = (up.xy[0], mid + gap / 2), (dn.xy[0], mid - gap / 2)


def _legend(fig, y=0.0):
    h = [Line2D([], [], color=K.COL["plos"], marker=K.MARK["plos"], ms=4, mew=0, lw=1.5, label="PLOS ONE"),
         Line2D([], [], color=K.COL["nature"], marker=K.MARK["nature"], ms=4, mew=0, lw=1.5, label="Nature Portfolio"),
         Line2D([], [], color="0.45", ls=(0, (4, 2.5)), lw=0.9, label="Linear 2018–2021 trend, extrapolated"),
         Patch(color=K.SHADE, label="After ChatGPT release (2023–2025)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, y),
               handlelength=2.4, columnspacing=2.2)


def _tag(ax, letter, title, x=-0.16):
    ax.set_title(title, loc="left", fontsize=8.5, pad=4)
    if letter:
        ax.text(x, 1.05, letter, transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="bottom")


def fig2(est, show=True):
    (_, l1), (_, l2) = K.METRICS
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for ax, lab, title, tag in [(axes[0], l1, "Breadth of individual task portfolios", "a"),
                                (axes[1], l2, "Overlap between co-authors’ portfolios", "b")]:
        _shade(ax)
        _series(ax, est, "metrics", "all", lab, label_end=True)
        _tag(ax, tag, title)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=5)
    _legend(fig)
    save(fig, K.OUT_MAIN, "fig2_breadth_overlap", show)
    return _coef_table(est, "metrics", "all", [l1, l2])


def fig3(est, show=True):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, (_, lab), tag in zip(axes.ravel(), K.STAGES, "abcdef"):
        _shade(ax, every=2)
        _series(ax, est, "shares", "all", lab, scale=100)
        _tag(ax, tag, lab, x=-0.17)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.8, w_pad=1.6)
    _legend(fig)
    save(fig, K.OUT_MAIN, "fig3_participation", show)
    return _coef_table(est, "shares", "all", [lab for _, lab in K.STAGES], scale=100)


# Figure 4
def fig4(summ, show=True):
    rows = [("metrics", lab) for _, lab in K.METRICS] + [("shares", lab) for _, lab in K.STAGES]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    lims = {}
    for ax, g, tag in [(axes[0], "new", "a"), (axes[1], "established", "b")]:
        lim = 0
        ax.xaxis.grid(True, color=K.GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(True)
        for corp, off in [("plos", -0.13), ("nature", 0.13)]:
            s = summ[(summ.group == g) & (summ.corpus == corp)].set_index(["set", "outcome"]).reindex(rows)
            ypos = np.arange(len(rows)) + off
            ax.errorbar(s.avg_dev_pct, ypos, xerr=1.96 * s.avg_dev_pct_se, fmt=K.MARK[corp], ms=3.6, mew=0,
                        color=K.COL[corp], elinewidth=1.1, capsize=0, zorder=3)
            lim = max(lim, float(np.nanmax(np.abs(s.avg_dev_pct) + 1.96 * s.avg_dev_pct_se)))
        ax.axvline(0, color="0.35", lw=0.8, zorder=2)
        ax.axhline(1.5, color="0.82", lw=0.7, zorder=1)
        ax.set_title(K.GROUP_LABEL[g], loc="left", fontsize=8.5, pad=4)
        ax.text(-0.42 if tag == "a" else -0.04, 1.03, tag, transform=ax.transAxes, fontweight="bold",
                fontsize=9.5, va="bottom")
        ax.set_xlabel("Departure from 2018–2021 trend, 2023–2025 average\n(% of 2018–2019 mean)")
        lims[ax] = lim
    for ax, lim in lims.items():
        step = next(st for st in [2, 5, 10, 20, 50, 100] if 1.05 * lim / st <= 3)
        top = np.ceil(1.05 * lim / step) * step
        ax.set_xlim(-top - step / 2, top + step / 2)
        ax.set_xticks(np.arange(-top, top + 0.1, step))
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([lab.capitalize() if i < 2 else lab for i, (_, lab) in enumerate(rows)])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    h = [Line2D([], [], color=K.COL[c], marker=K.MARK[c], lw=0, ms=4, mew=0, label=K.CORPORA[c]) for c in ["plos", "nature"]]
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2)
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=7, columnspacing=3)
    save(fig, K.OUT_MAIN, "fig4_team_types", show)
    t = summ[summ.group.isin(["new", "established"]) & summ.corpus.isin(["plos", "nature"])
             & summ.set.isin(["metrics", "shares"])].copy()
    t["group"] = t["group"].map(K.GROUP_LABEL)
    t["corpus"] = t["corpus"].map(K.CORPORA)
    t = t[["group", "corpus", "outcome", "avg_dev_pct", "avg_dev_pct_se", "avg_dev_p", "break_p", "N"]]
    return t.round(4).reset_index(drop=True)


# Extended Data Fig. 1
FS = dict(title=19, label=16, tick=14, legend=14, bar=11.5)
TS = [("all", None, "All teams", "#1f3b63"), ("existing", ["existing"], "Established teams", "#7f9db9"),
      ("new", ["new", "hybrid"], "Newly formed teams", "#b0452b")]


def _comp_numbers(df):
    pubs = df.groupby("year").size().reindex(YEARS, fill_value=0).astype(int)
    if "author_key" in df.columns and df["author_key"].notna().mean() >= 0.95:
        e = df[["year", "author_key"]].dropna().assign(a=lambda x: x["author_key"].str.split("|")).explode("a")
        auth = e.groupby("year")["a"].nunique().reindex(YEARS, fill_value=0).astype(int)
        lab = "Number of authors"
    else:
        auth = df.groupby("year")["team_size"].sum().reindex(YEARS, fill_value=0).astype(int)
        lab = "Number of author-paper assignments"
    return pubs, auth, lab


def _draw_comp(ax, df, title):
    pubs, auth, lab = _comp_numbers(df)
    x = np.arange(len(YEARS), dtype=float)
    ax2 = ax.twinx()
    ax.yaxis.grid(True, color="0.90", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    b1 = ax.bar(x - 0.19, pubs.values, 0.38, color="#7f7f7f", zorder=3, label="Number of publications")
    b2 = ax2.bar(x + 0.19, auth.values, 0.38, color="#5ba3d0", zorder=3, label=lab)
    for bars, vals, a in ((b1, pubs.values, ax), (b2, auth.values, ax2)):
        for rect, v in zip(bars, vals):
            a.annotate(f"{v:,}", (rect.get_x() + rect.get_width() / 2, rect.get_height()), xytext=(0, 3),
                       textcoords="offset points", ha="center", va="bottom", fontsize=FS["bar"], zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in YEARS])
    ax.set_xlim(-0.6, len(YEARS) - 0.4)
    lo, hi = pubs.min(), pubs.max()
    pad = 0.12 * (hi - lo if hi > lo else hi)
    ax.set_ylim(lo - 3.2 * pad, hi + 1.2 * pad)
    ax2.set_ylim(0, auth.max() * 1.12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax.set_ylabel("Number of publications", fontsize=FS["label"])
    ax2.set_ylabel(lab, fontsize=FS["label"])
    ax.legend(handles=[b1, b2], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False,
              fontsize=FS["legend"])
    ax.set_title(title, loc="left", fontweight="bold", fontsize=FS["title"])
    ax.tick_params(labelsize=FS["tick"])
    ax2.tick_params(labelsize=FS["tick"])
    return pd.DataFrame({"year": YEARS, "publications": pubs.values, "authors": auth.values})


def _draw_ts(ax, df, title, ma=2):
    ax.axvspan(REF + 0.5, YEARS[-1] + 0.4, color="#e9edf1", lw=0, zorder=0)
    ax.axvline(REF + 0.5, ls=(0, (2, 2)), color="0.55", lw=1.0, zorder=1)
    rows = []
    for tag, types, label, col in TS:
        sub = df if types is None else df[df["team_type"].isin(types)]
        g = sub.groupby("year")["team_size"]
        s = pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std()}).reindex(YEARS)
        s["se"] = s["sd"] / np.sqrt(s["n"])
        s["lo"], s["hi"] = s["mean"] - 1.96 * s["se"], s["mean"] + 1.96 * s["se"]
        s["ma"] = s["mean"].rolling(ma, min_periods=1).mean()
        ax.fill_between(YEARS, s["lo"], s["hi"], color=col, alpha=0.16, lw=0, zorder=2)
        ax.plot(YEARS, s["mean"], "-", lw=1.2, color=col, alpha=0.45, zorder=3)
        ax.plot(YEARS, s["mean"], "o", ms=5.5, color=col, alpha=0.45, zorder=4)
        ax.plot(YEARS, s["ma"], "-", lw=2.4, color=col, zorder=5, label=f"{label}  (n={int(s['n'].sum()):,})")
        rows.append(s.assign(group=tag).rename_axis("year").reset_index())
    ax.set_xticks(YEARS)
    ax.set_xlim(YEARS[0] - 0.4, YEARS[-1] + 0.4)
    ax.tick_params(axis="x", rotation=45, labelsize=FS["tick"])
    ax.tick_params(axis="y", labelsize=FS["tick"])
    ax.set_ylabel("Mean team size", fontsize=FS["label"])
    ax.set_title(title, loc="left", fontweight="bold", fontsize=FS["title"])
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color="0.45", lw=2.4), Line2D([], [], color="0.45", lw=1.2, marker="o", ms=5.5, alpha=0.45),
          Patch(color="#e9edf1")]
    l += [f"{ma}-year moving average", "Yearly mean", f"After ChatGPT release ({REF + 1}–{YEARS[-1]})"]
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=FS["legend"],
              columnspacing=1.2, handletextpad=0.5)
    return pd.concat(rows)


def ed_fig1(d, show=True):
    A, B = d[d.journal.eq(K.PLOS)], d[~d.journal.eq(K.PLOS)]
    fig, axes = plt.subplots(2, 1, figsize=(13, 12.5))
    comp = pd.concat([_draw_comp(axes[0], A, "PLOS ONE").assign(corpus="PLOS ONE"),
                      _draw_comp(axes[1], B, "Nature Portfolio").assign(corpus="Nature Portfolio")])
    fig.tight_layout(h_pad=3.0)
    save(fig, K.OUT_MAIN, "ed_fig1a_sample_composition", show)
    fig, axes = plt.subplots(2, 1, figsize=(13, 11.5))
    ts = pd.concat([_draw_ts(axes[0], A, "PLOS ONE").assign(corpus="PLOS ONE"),
                    _draw_ts(axes[1], B, "Nature Portfolio").assign(corpus="Nature Portfolio")])
    fig.tight_layout(h_pad=3.5)
    save(fig, K.OUT_MAIN, "ed_fig1b_team_size", show)
    comp.to_csv(K.OUT_MAIN / "ed_fig1a_sample_composition.csv", index=False)
    ts.to_csv(K.OUT_MAIN / "ed_fig1b_team_size.csv", index=False)
    comp = comp.pivot(index="year", columns="corpus", values=["publications", "authors"])
    ts = ts.pivot_table(index="year", columns=["corpus", "group"], values="mean").round(2)
    return comp, ts


# Pooled and corpus-specific event studies (Extended Data Figs 2-4, SI Section C)
ABCOL = dict(pool="#2f6fd0", band="#cfdcf3", trend="#e0703a", diff="#555555", post="#f2f2f2")
GROUP_TITLE = {"all": "All Teams", "new": "Newly Formed Teams", "established": "Established Teams"}


def _ab_panel(top, bot, est, st, group, lab):
    get = lambda c: est[(est.set == st) & (est.group == group) & (est.corpus == c) & (est.outcome == lab)].sort_values("year")
    P_, A_, B_ = get("pooled"), get("plos"), get("nature")
    x = np.array(YEARS)
    bP, sP, bA, sA, bB, sB = P_.b.values, P_.se.values, A_.b.values, A_.se.values, B_.b.values, B_.se.values
    for ax in (top, bot):
        ax.axvspan(REF + 0.5, YEARS[-1] + 0.5, color=ABCOL["post"], zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(YEARS[0] - 0.4, YEARS[-1] + 0.7)
    top.fill_between(x, np.minimum(bA, bB), np.maximum(bA, bB), color=ABCOL["band"], lw=0, zorder=1)
    top.plot(x, bA, color=ABCOL["pool"], lw=0.8, alpha=0.35, zorder=2)
    top.plot(x, bB, color=ABCOL["pool"], lw=0.8, alpha=0.35, ls=":", zorder=2)
    top.plot(x, P_.trend.values, color=ABCOL["trend"], ls="--", lw=1.4, zorder=3)
    top.axhline(0, color="0.45", lw=0.8, zorder=1)
    top.errorbar(x, bP, yerr=1.96 * sP, color=ABCOL["pool"], lw=2.2, marker="o", ms=6, elinewidth=1, capsize=0, zorder=4)
    lo, hi = top.get_ylim()
    yA, yB = bA[-1], bB[-1]
    if abs(yA - yB) < 0.06 * (hi - lo):
        mid, off = (yA + yB) / 2, 0.035 * (hi - lo)
        yA, yB = (mid + off, mid - off) if bA[-1] >= bB[-1] else (mid - off, mid + off)
    top.text(YEARS[-1] + 0.2, yA, "A", va="center", ha="left", fontsize=10, color="0.25")
    top.text(YEARS[-1] + 0.2, yB, "B", va="center", ha="left", fontsize=10, color="0.25")
    top.set_title(lab, loc="left", fontweight="bold", fontsize=12)
    r = P_.iloc[0]
    pf = lambda p: "p<0.001" if p < 0.001 else f"p={p:.3f}"
    top.text(0.02, 0.03, f"pooled: pre {pf(r.pre_p)} · post {pf(r.post_p)} · break {pf(r.break_p)}",
             transform=top.transAxes, fontsize=7.5, color="0.3")
    top.tick_params(labelbottom=False, labelsize=9)
    bot.axhline(0, color="0.45", lw=0.8)
    bot.errorbar(x, bA - bB, yerr=1.96 * np.sqrt(sA ** 2 + sB ** 2), fmt="o", color=ABCOL["diff"], ms=4.5,
                 elinewidth=1, capsize=0)
    bot.set_ylabel("A − B", fontsize=9, rotation=0, ha="right", va="center", labelpad=8)
    bot.set_xticks(YEARS)
    bot.tick_params(axis="x", labelsize=8.5, rotation=45)
    bot.tick_params(axis="y", labelsize=8.5)


def ab_figure(est, summ, st, group, folder, name, title=True, ncol=None, show=True):
    t = summ[["set", "group", "corpus", "outcome", "pre_p", "post_p", "break_p"]]
    ew = est.merge(t, on=["set", "group", "corpus", "outcome"], how="left")
    labs = list(dict.fromkeys(ew[(ew.set == st) & (ew.group == group)].outcome))
    ncol = ncol or (3 if len(labs) > 2 else len(labs))
    nrow = int(np.ceil(len(labs) / ncol))
    fh = 4.6 * nrow + 1.3
    fig = plt.figure(figsize=(5.2 * ncol, fh))
    outer = fig.add_gridspec(nrow, ncol, hspace=0.38, wspace=0.26, top=1 - 0.75 / fh, bottom=1.05 / fh,
                             left=0.10, right=0.97)
    for i, lab in enumerate(labs):
        sub = outer[i // ncol, i % ncol].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
        top = fig.add_subplot(sub[0])
        bot = fig.add_subplot(sub[1], sharex=top)
        _ab_panel(top, bot, ew, st, group, lab)
    h = [Line2D([], [], color=ABCOL["pool"], marker="o", lw=2.2, label="Pooled, 95% CI"),
         Patch(color=ABCOL["band"], label="Range between A (PLOS ONE) and B (Nature Portfolio)"),
         Line2D([], [], color=ABCOL["trend"], ls="--", lw=1.4, label="Linear pre-trend (2018–2021), extrapolated"),
         Line2D([], [], color=ABCOL["diff"], marker="o", lw=0, label="A − B difference, 95% CI"),
         Patch(color=ABCOL["post"], label="Post-LLM diffusion (2023–2025)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    if title:
        fig.suptitle(f"{GROUP_TITLE[group]}: pooled, PLOS ONE (A) and Nature Portfolio (B)", fontweight="bold", fontsize=13)
    save(fig, folder, name, show)
    s = summ[(summ.set == st) & (summ.group == group)].copy()
    s["corpus"] = s["corpus"].map(K.CORPORA)
    s = s.pivot_table(index="outcome", columns="corpus", values=["pre_p", "post_p", "break_p"], sort=False)
    s = s.swaplevel(0, 1, axis=1).reindex(columns=["PLOS ONE", "Nature Portfolio", "Pooled"], level=0)
    return s.reindex(labs).round(4)


def ed_pooled(est, summ, group, show=True):
    a = ab_figure(est, summ, "shares", group, K.OUT_MAIN, f"event_study_stages_AB_llm_final_{group}", show=show)
    b = ab_figure(est, summ, "metrics", group, K.OUT_MAIN, f"event_study_metrics_AB_llm_final_{group}", show=show)
    return pd.concat([a, b])


def si_counts(est, summ, group, show=True):
    return ab_figure(est, summ, "counts", group, K.OUT_SI, f"event_study_counts_AB_{group}", title=False, show=show)


def si_roles14(est, summ, group, show=True):
    return ab_figure(est, summ, "roles14", group, K.OUT_SI, f"event_study_roles14_AB_{group}", title=False, ncol=4,
                     show=show)


# CRediT-labelled versus narrative statements (Nature Portfolio)
FORMATS = [("CRediT-labelled", 1, "#7b3294", "D"), ("Narrative", 0, K.COL["nature"], "o")]


def format_split(coefs, show=True):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
    for ax, (_, lab), tag in zip(axes.ravel(), K.STAGES, "abcdef"):
        _shade(ax, every=2)
        for fmt, _, col, mk in FORMATS:
            g = coefs[(coefs.stage == lab) & (coefs.format == fmt)].sort_values("year")
            ax.plot(g.year, g.trend, ls=(0, (4, 2.5)), lw=0.9, color=col, alpha=0.8)
            ax.errorbar(g.year + (-0.08 if fmt == "Narrative" else 0.08), g.b, yerr=1.96 * g.se, color=col, lw=1.3,
                        marker=mk, ms=3.2, mew=0, elinewidth=0.9, capsize=0)
        _tag(ax, tag, lab, x=-0.17)
    h = [Line2D([], [], color=col, marker=mk, ms=4, mew=0, lw=1.5, label=f"{fmt} statements")
         for fmt, _, col, mk in FORMATS]
    h += [Line2D([], [], color="0.45", ls=(0, (4, 2.5)), lw=0.9, label="Linear 2018–2021 trend, extrapolated")]
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.8, w_pad=1.6)
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7)
    save(fig, K.OUT_SI, "si_participation_by_statement_format", show)
