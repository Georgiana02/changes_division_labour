import re

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.stats import chi2, norm

import config as K


# Data
def load(path=None):
    d = pd.read_parquet(path or K.SAMPLE)
    d["year"] = d["year"].astype(int)
    for c, _ in K.STAGES:
        d["logcnt_" + c] = np.log1p(d[c])
    for r in K.ROLES14:
        t = "task_" + K.slug(r)
        if t in d.columns:
            d["share_" + t] = d[t] / d["team_size"]
    d["established"] = d["team_type"].isin(K.GROUPS["established"])
    return d


def subset(d, corpus=None, group="all"):
    m = pd.Series(True, index=d.index)
    if corpus == "plos":
        m &= d["journal"].eq(K.PLOS)
    elif corpus == "nature":
        m &= ~d["journal"].eq(K.PLOS)
    if K.GROUPS.get(group):
        m &= d["team_type"].isin(K.GROUPS[group])
    return d[m]


# Linear pre-trend and break test
def _pre_moments():
    t = np.asarray(K.PRE, float)
    return t.mean(), float(((t - t.mean()) ** 2).sum())


def proj_vec(idx, n, h):
    tbar, stt = _pre_moments()
    c = np.zeros(n)
    for y in K.PRE:
        c[idx[y]] += 1.0 / len(K.PRE) + (y - tbar) * (h - tbar) / stt
    return c


def slope_vec(idx, n):
    tbar, stt = _pre_moments()
    c = np.zeros(n)
    for y in K.PRE:
        c[idx[y]] += (y - tbar) / stt
    return c


def dev_vec(idx, n, h):
    c = -proj_vec(idx, n, h)
    if h in idx:
        c[idx[h]] += 1.0
    return c


def lin(c, b, V):
    e = float(c @ b)
    se = float(np.sqrt(max(c @ V @ c, 0.0)))
    return e, se, (2 * norm.sf(abs(e / se)) if se > 0 else np.nan)


def wald(R, b, V):
    Rb, Vs = R @ b, R @ V @ R.T
    try:
        W = float(Rb @ np.linalg.solve(Vs, Rb))
    except np.linalg.LinAlgError:
        W = float(Rb @ np.linalg.pinv(Vs) @ Rb)
    return float(chi2.sf(W, R.shape[0]))


# Event study
def fit_event(df, y, ctrl, fe):
    dd = df.dropna(subset=[y] + ctrl + fe)
    rhs = " + ".join([f"i(year, ref={K.REF})"] + ctrl)
    fml = f"{y} ~ {rhs}" + (f" | {' + '.join(fe)}" if fe else "")
    m = pf.feols(fml, data=dd, vcov="hetero")
    b = m.coef()
    idx = {}
    for i, name in enumerate(b.index):
        if "year" in name:
            yr = re.search(r"(\d{4})", name)
            if yr:
                idx[int(yr.group(1))] = i
    return b.values, np.asarray(m._vcov), idx, int(m._N), dd


def event_study(df, y, corpus, ctrl=None, fe=None):
    c0, f0 = K.spec(corpus)
    ctrl, fe = (ctrl if ctrl is not None else c0), (fe if fe is not None else f0)
    b, V, idx, N, used = fit_event(df, y, ctrl, fe)
    n = len(b)
    rows = []
    for yr in K.YEARS:
        if yr == K.REF:
            bb, se = 0.0, 0.0
        else:
            bb, se = float(b[idx[yr]]), float(np.sqrt(V[idx[yr], idx[yr]]))
        rows.append(dict(year=yr, b=bb, se=se, trend=float(proj_vec(idx, n, yr) @ b)))
    sel = lambda yrs: np.eye(n)[[idx[t] for t in yrs]]
    R = np.vstack([dev_vec(idx, n, h) for h in K.POST])
    slope, slope_se, _ = lin(slope_vec(idx, n), b, V)
    avg, avg_se, avg_p = lin(R.mean(axis=0), b, V)
    base = float(used.loc[used["year"].isin(K.BASE_YEARS), y].mean())
    s = dict(N=N, pre_p=wald(sel(K.PRE), b, V), post_p=wald(sel(K.POST), b, V), break_p=wald(R, b, V),
             pre_slope=slope, pre_slope_se=slope_se, avg_dev=avg, avg_dev_se=avg_se, avg_dev_p=avg_p,
             base_mean_1819=base, mean_2022=float(used.loc[used["year"] == K.REF, y].mean()),
             avg_dev_pct=100 * avg / base if base else np.nan, avg_dev_pct_se=100 * avg_se / base if base else np.nan)
    for h in K.POST:
        s[f"b_{h}"] = float(b[idx[h]])
        s[f"trend_{h}"] = float(proj_vec(idx, n, h) @ b)
        s[f"dev_{h}"], s[f"dev_se_{h}"], s[f"dev_p_{h}"] = lin(dev_vec(idx, n, h), b, V)
    return rows, s


# All event studies
def estimate_grid(d, sets=("metrics", "shares", "counts", "roles14"), groups=tuple(K.GROUPS),
                  corpora=tuple(K.CORPORA)):
    K.OUT_EST.mkdir(parents=True, exist_ok=True)
    allsets = K.outcome_sets()
    by_year, summ = [], []
    for st in sets:
        for g in groups:
            for corp in corpora:
                df = subset(d, None if corp == "pooled" else corp, g)
                for y, lab in allsets[st]:
                    if y not in df.columns or df[y].notna().sum() < 100:
                        print(f"  skip {st}/{g}/{corp}/{lab}: no data")
                        continue
                    rows, s = event_study(df, y, corp)
                    key = dict(set=st, group=g, corpus=corp, outcome=lab)
                    by_year += [{**key, **r} for r in rows]
                    summ.append({**key, **s})
                    print(f"  {st:8s} {g:12s} {corp:7s} {lab:30s} N {s['N']:>8,}  break p {s['break_p']:.3f}")
    by_year, summ = pd.DataFrame(by_year), pd.DataFrame(summ)
    w = by_year[by_year.corpus != "pooled"].pivot_table(index=["set", "group", "outcome", "year"],
                                                        columns="corpus", values=["b", "se"])
    diff = pd.DataFrame({"diff": w[("b", "plos")] - w[("b", "nature")],
                         "diff_se": np.sqrt(w[("se", "plos")] ** 2 + w[("se", "nature")] ** 2)}).reset_index()
    diff["p"] = 2 * norm.sf(np.abs(diff["diff"] / diff["diff_se"].replace(0, np.nan)))
    by_year.to_csv(K.OUT_EST / "by_year.csv", index=False)
    summ.to_csv(K.OUT_EST / "summary.csv", index=False)
    diff.to_csv(K.OUT_EST / "diff_plos_minus_nature.csv", index=False)
    return by_year, summ, diff


def read_estimates():
    e = K.OUT_EST
    return (pd.read_csv(e / "by_year.csv"), pd.read_csv(e / "summary.csv"),
            pd.read_csv(e / "diff_plos_minus_nature.csv"))


def estimates(d=None, force=False):
    if force or not (K.OUT_EST / "summary.csv").exists():
        return estimate_grid(d if d is not None else load())
    return read_estimates()


# Formatting
def stars(p):
    if pd.isna(p):
        return ""
    return "$^{***}$" if p < .001 else "$^{**}$" if p < .01 else "$^{*}$" if p < .05 else "$^{\\dagger}$" if p < .10 else ""


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
