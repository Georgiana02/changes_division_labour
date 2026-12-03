import numpy as np
import pandas as pd

import config as K

COLS = {"pre_slope": "Pre-2022 slope per year", "b_2025": "2025 vs 2022", "trend_2025": "Trend-implied 2025",
        "dev_2025": "2025 departure from trend", "avg_dev": "Average 2023-25 departure",
        "avg_dev_p": "Average departure p", "break_p": "Trend-departure test p"}


def _save(t, name):
    K.OUT_MAIN.mkdir(parents=True, exist_ok=True)
    t.to_csv(K.OUT_MAIN / f"{name}.csv")
    return t


def _results(summ, group, sets, scale_shares=True):
    s = summ[(summ.group == group) & summ.set.isin(sets)].copy()
    if scale_shares:
        sh = s.set == "shares"
        s.loc[sh, ["pre_slope", "b_2025", "trend_2025", "dev_2025", "avg_dev"]] *= 100
    s["corpus"] = pd.Categorical(s["corpus"].map(K.CORPORA), list(K.CORPORA.values()))
    order = [lab for _, lab in K.METRICS] + [lab for _, lab in K.STAGES]
    s["outcome"] = pd.Categorical(s["outcome"], [o for o in order if o in set(s.outcome)])
    t = s.set_index(["outcome", "corpus"]).sort_index()[list(COLS)].rename(columns=COLS)
    return t


def _diff(diff, st, outcome, scale=1.0):
    r = diff.set_index(["set", "group", "outcome", "year"]).loc[(st, "all", outcome, 2025)]
    return pd.Series({"PLOS ONE minus Nature Portfolio, 2025": scale * r["diff"],
                      "95% CI lower": scale * (r["diff"] - 1.96 * r.diff_se),
                      "95% CI upper": scale * (r["diff"] + 1.96 * r.diff_se), "p": r["p"]}, name=outcome)


# Samples
def samples(d):
    isA = d.journal.eq(K.PLOS)
    rows = {}
    for name, m in [("PLOS ONE", isA), ("Nature Portfolio", ~isA), ("Total", pd.Series(True, index=d.index))]:
        rows[name] = {"Papers": int(m.sum()),
                      "Newly formed teams": int((m & d.team_type.isin(K.GROUPS["new"])).sum()),
                      "Established teams": int((m & d.team_type.isin(K.GROUPS["established"])).sum()),
                      "Fields": d.loc[m, "field"].nunique()}
    return _save(pd.DataFrame(rows).T, "text_samples")


def nature_growth(d):
    n = d[~d.journal.eq(K.PLOS)]
    t = pd.crosstab(n.journal, n.year)
    t.loc["Nature Portfolio"] = t.sum()
    t["Change 2022-2025"] = t[2025] - t[2022]
    return _save(t, "text_nature_growth")


# Identical teams
def identical_teams(d):
    out = {}
    for corp, m in [("PLOS ONE", d.journal.eq(K.PLOS)), ("Nature Portfolio", ~d.journal.eq(K.PLOS))]:
        k = d.loc[m, ["author_key", "year"]].dropna()
        k = k[k.author_key.str.contains(r"\|", regex=True)]
        pre, post = set(k.loc[k.year <= K.REF, "author_key"]), set(k.loc[k.year > K.REF, "author_key"])
        both = pre & post
        out[corp] = {"Identical teams in both periods": len(both),
                     "Papers by these teams": int(k.author_key.isin(both).sum()),
                     "Papers with author IDs": int(d.loc[m, "author_key"].notna().sum()),
                     "All papers": int(m.sum())}
    return _save(pd.DataFrame(out).T, "text_identical_teams")


# Figure 2
def portfolio(summ, diff):
    t = _results(summ, "all", ["metrics"])
    dd = pd.DataFrame([_diff(diff, "metrics", lab) for _, lab in K.METRICS])
    return _save(t.round(4), "text_portfolio"), _save(dd.round(4), "text_portfolio_difference")


# Figure 3
def domains(summ, diff):
    t = _results(summ, "all", ["shares"])
    dd = pd.DataFrame([_diff(diff, "shares", lab, 100) for _, lab in K.STAGES])
    below_above = {}
    for corp in ["plos", "nature", "pooled"]:
        s = summ[(summ.set == "shares") & (summ.group == "all") & (summ.corpus == corp)]
        below_above[K.CORPORA[corp]] = {
            "Below trend (p < 0.05)": ", ".join(s[(s.avg_dev < 0) & (s.break_p < 0.05)].outcome),
            "Above trend (p < 0.05)": ", ".join(s[(s.avg_dev > 0) & (s.break_p < 0.05)].outcome)}
    return (_save(t.round(3), "text_domains"), _save(dd.round(3), "text_domains_difference"),
            _save(pd.DataFrame(below_above).T, "text_domains_direction"))


# CRediT-labelled statements
def credit_labelled(d):
    n = d[~d.journal.eq(K.PLOS)]
    t = n.pivot_table(index="year", columns="journal", values="credit_list", aggfunc="mean") * 100
    t["Nature Portfolio"] = n.groupby("year").credit_list.mean() * 100
    t.loc["All years"] = list(n.groupby("journal").credit_list.mean() * 100) + [n.credit_list.mean() * 100]
    t["Labelled papers"] = list(n.groupby("year").credit_list.sum()) + [n.credit_list.sum()]
    return _save(t.round(1), "text_credit_labelled")


# Figure 4
def team_types(summ):
    s = summ[summ.group.isin(["new", "established"]) & summ.set.isin(["metrics", "shares"])].copy()
    s["group"] = pd.Categorical(s.group.map(K.GROUP_LABEL), ["Newly formed teams", "Established teams"])
    s["corpus"] = pd.Categorical(s.corpus.map(K.CORPORA), list(K.CORPORA.values()))
    order = [lab for _, lab in K.METRICS] + [lab for _, lab in K.STAGES]
    s["outcome"] = pd.Categorical(s.outcome, order)
    s["Departure, % of 2018-19 mean"] = s.avg_dev_pct
    s["Trend-departure test p"] = s.break_p
    s["2025 vs 2022"] = np.where(s.set == "shares", 100 * s.b_2025, s.b_2025)
    s["2025 vs 2022, % of 2018-19 mean"] = 100 * s.b_2025 / s.base_mean_1819
    t = s.pivot_table(index=["group", "outcome"], columns="corpus", observed=True, sort=True,
                      values=["2025 vs 2022", "2025 vs 2022, % of 2018-19 mean", "Departure, % of 2018-19 mean",
                              "Trend-departure test p"])
    t = t.swaplevel(0, 1, axis=1).sort_index(axis=1, level=0, sort_remaining=False)
    return _save(t.round(3), "text_team_types")
