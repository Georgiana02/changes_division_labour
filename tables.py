import numpy as np
import pandas as pd

import config as K
import core as C

YEARS = K.YEARS
DOMAIN_ORDER = ["Health Sciences", "Life Sciences", "Physical Sciences", "Social Sciences"]


def _n(x):
    return f"{int(x):,}"


def _esc(s):
    return str(s).replace("&", r"\&").replace("%", r"\%")


def _corpus(d):
    return np.where(d["journal"].eq(K.PLOS), "PLOS ONE", "Nature Portfolio")


def _write(lines, name, folder=None):
    folder = folder or K.OUT_SI
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {folder / name}")


# SI Table A.1
def tab_a1(d):
    d = d.assign(corpus=_corpus(d))
    est = d["team_type"].isin(K.GROUPS["established"])
    rows = [("PLOS ONE", d["journal"].eq(K.PLOS)), ("Nature Portfolio", d["corpus"].eq("Nature Portfolio"))]
    rows += [(f"\\quad {j}", d["journal"].eq(j)) for j in K.NATURE_JOURNALS if j in set(d["journal"])]
    rows += [("Pooled", pd.Series(True, index=d.index))]
    recs = []
    for lab, m in rows:
        yr = d.loc[m].groupby("year").size().reindex(YEARS).fillna(0)
        recs.append(dict(label=lab, **{str(y): int(v) for y, v in yr.items()}, Total=int(m.sum()),
                         Established=int((m & est).sum()), New=int((m & ~est).sum())))
    t = pd.DataFrame(recs)
    K.OUT_SI.mkdir(parents=True, exist_ok=True)
    t.to_csv(K.OUT_SI / "tabA1_sample_by_journal.csv", index=False)
    L = [r"\begin{table}[H]", r"\centering", r"\footnotesize",
         r"\caption{\textbf{Analytical sample by journal and year.}}", r"\label{tab:sample_by_journal}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "r" * len(YEARS) + "rrr}", r"\toprule",
         rf" & \multicolumn{{{len(YEARS)}}}{{c}}{{Papers per year}} & & \multicolumn{{2}}{{c}}{{Team type}} \\",
         rf"\cmidrule(lr){{2-{1 + len(YEARS)}}} \cmidrule(lr){{{3 + len(YEARS)}-{4 + len(YEARS)}}}",
         " & " + " & ".join(map(str, YEARS)) + r" & Total & Established & Newly formed \\", r"\midrule"]
    for _, r in t.iterrows():
        if r["label"] in ("Nature Portfolio", "Pooled"):
            L.append(r"\midrule")
        lab = r"\textbf{" + r["label"] + "}" if r["label"] in ("PLOS ONE", "Nature Portfolio", "Pooled") else r["label"]
        L.append(lab + " & " + " & ".join(_n(r[str(y)]) for y in YEARS)
                 + f" & {_n(r['Total'])} & {_n(r['Established'])} & {_n(r['New'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", "}", r"\vspace{0.2em}", r"{\footnotesize\justifying",
          r"\noindent\textit{Notes.} Established teams are those whose exact, complete set of co-authors appeared "
          r"together on an earlier paper; all other configurations are newly formed.\par}", r"\end{table}"]
    _write(L, "tabA1_sample_by_journal.tex")
    t["label"] = t["label"].str.replace(r"\quad ", "    ", regex=False)
    return t.set_index("label").rename(columns={"New": "Newly formed"})


# SI Table A.2
def tab_a2(d):
    if "domain" not in d.columns:
        print("no 'domain' column in the sample")
        return None
    d = d.assign(corpus=_corpus(d))
    panels = [("A", "PLOS ONE", d["corpus"].eq("PLOS ONE")),
              ("B", "Nature Portfolio", d["corpus"].eq("Nature Portfolio")),
              ("C", "Pooled", pd.Series(True, index=d.index))]
    doms = [x for x in DOMAIN_ORDER if x in set(d["domain"])] + sorted(set(d["domain"].dropna()) - set(DOMAIN_ORDER))
    out = []
    L = [r"\begin{table}[H]", r"\centering", r"\footnotesize",
         r"\caption{\textbf{Distribution of papers by primary domain and year.}}", r"\label{tab:domains_by_year}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "r" * len(YEARS) + "rr}", r"\toprule",
         rf" & \multicolumn{{{len(YEARS)}}}{{c}}{{Papers per year}} & & \\",
         rf"\cmidrule(lr){{2-{1 + len(YEARS)}}}",
         " & " + " & ".join(map(str, YEARS)) + r" & Total & Share (\%) \\"]
    for letter, name, m in panels:
        sub = d.loc[m]
        ct = pd.crosstab(sub["domain"], sub["year"]).reindex(index=doms, columns=YEARS).fillna(0).astype(int)
        ct["Total"] = ct.sum(axis=1)
        ct["Share (%)"] = (100 * ct["Total"] / ct["Total"].sum()).round(1)
        out.append(ct.assign(Panel=f"{letter}: {name}"))
        L += [r"\midrule", rf"\multicolumn{{{len(YEARS) + 3}}}{{l}}{{\textbf{{Panel {letter}: {name}}}}} \\", r"\midrule"]
        for dom, r in ct.iterrows():
            L.append(f"{_esc(dom)} & " + " & ".join(_n(r[y]) for y in YEARS)
                     + f" & {_n(r['Total'])} & {r['Share (%)']:.1f} \\\\")
        tot = ct[YEARS].sum()
        L.append(r"\addlinespace[0.2em]")
        L.append("Total & " + " & ".join(_n(v) for v in tot) + f" & {_n(ct['Total'].sum())} & 100.0 \\\\")
    L += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"]
    _write(L, "tabA2_domains_by_year.tex")
    res = pd.concat(out).rename_axis("Domain").reset_index().set_index(["Panel", "Domain"])
    res.to_csv(K.OUT_SI / "tabA2_domains_by_year.csv")
    return res


# SI Table A.3
def tab_a3(d):
    d = d.assign(corpus=_corpus(d))
    ct = pd.crosstab(d["field"], d["corpus"]).reindex(columns=["PLOS ONE", "Nature Portfolio"]).fillna(0).astype(int)
    ct["Pooled"] = ct.sum(axis=1)
    for c in ["PLOS ONE", "Nature Portfolio", "Pooled"]:
        ct[c + " %"] = (100 * ct[c] / ct[c].sum()).round(1)
    other = ct.loc[[i for i in ct.index if str(i) == "Other"]]
    ct = pd.concat([ct.drop(other.index).sort_values("Pooled", ascending=False), other])
    ct.to_csv(K.OUT_SI / "tabA3_fields.csv")
    L = [r"\begin{table}[H]", r"\centering", r"\footnotesize",
         r"\caption{\textbf{Distribution of papers by primary field.}}", r"\label{tab:fields_by_corpus}",
         r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{PLOS ONE} & \multicolumn{2}{c}{Nature Portfolio} & \multicolumn{2}{c}{Pooled} \\",
         r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
         r"Field & $N$ & \% & $N$ & \% & $N$ & \% \\", r"\midrule"]
    for f, r in ct.iterrows():
        L.append(f"{_esc(f)} & " + " & ".join(f"{_n(r[c])} & {r[c + ' %']:.1f}"
                                              for c in ["PLOS ONE", "Nature Portfolio", "Pooled"]) + r" \\")
    L += [r"\midrule", "Total & " + " & ".join(f"{_n(ct[c].sum())} & 100.0"
                                               for c in ["PLOS ONE", "Nature Portfolio", "Pooled"]) + r" \\",
          r"\bottomrule", r"\end{tabular}", r"\vspace{0.2em}", r"{\footnotesize\justifying",
          r"\noindent\textit{Notes.} Primary OpenAlex field of each paper. Within each corpus, fields with fewer than "
          r"50 papers are pooled into ``Other''; they are too thinly populated to support a separate field fixed effect."
          r"\par}", r"\end{table}"]
    _write(L, "tabA3_fields.tex")
    cols = ["PLOS ONE", "PLOS ONE %", "Nature Portfolio", "Nature Portfolio %", "Pooled", "Pooled %"]
    return ct[cols].rename_axis("Field")


# CRediT-labelled versus narrative statements (Nature Portfolio)
def format_split(d):
    n = d[~d.journal.eq(K.PLOS)]
    coefs, summ = [], []
    for fmt, val in [("CRediT-labelled", 1), ("Narrative", 0)]:
        sub = n[n.credit_list == val]
        for c, lab in K.STAGES:
            rows, s = C.event_study(sub, "share_" + c, "nature", ctrl=list(K.CONTROLS), fe=["field", "journal"])
            coefs += [dict(format=fmt, stage=lab, year=r["year"], b=100 * r["b"], se=100 * r["se"],
                           trend=100 * r["trend"]) for r in rows]
            summ.append(dict(format=fmt, stage=lab, N=s["N"], b_2025=100 * s["b_2025"],
                             pre_slope=100 * s["pre_slope"], avg_dev=100 * s["avg_dev"],
                             avg_dev_p=s["avg_dev_p"], break_p=s["break_p"]))
    coefs, summ = pd.DataFrame(coefs), pd.DataFrame(summ)
    K.OUT_SI.mkdir(parents=True, exist_ok=True)
    coefs.to_csv(K.OUT_SI / "format_split_by_year.csv", index=False)
    summ.to_csv(K.OUT_SI / "format_split_summary.csv", index=False)
    return coefs, summ


def format_shares(d):
    n = d[~d.journal.eq(K.PLOS)]
    t = (n.pivot_table(index="year", columns="journal", values="credit_list", aggfunc="mean") * 100)
    t["Nature Portfolio"] = n.groupby("year")["credit_list"].mean() * 100
    return t.round(1)


# SI Table D.1
PERIODS = [("Pre-LLM Baseline Period (2018--2019)", [2018, 2019]),
           ("Post-LLM Diffusion Period (2024--2025)", [2024, 2025])]
SUM_GROUPS = [("all", "All Teams"), ("est", "Established Teams"), ("new", "Newly Formed Teams")]
SUM_CONTROLS = [("team_size", "Team Size"), ("iic", "Intl. Collaboration"), ("avg_pubs_per_author", "Prior Pubs"),
                ("avg_academic_age_cap55", "Academic Age")]


def _ms(x, k):
    x = x.dropna()
    return "--" if x.empty else f"{x.mean():.{k}f} ({x.std():.{k}f})"


def _block(g):
    r = [("head", r"Task Participation Outcomes ($P_{kpt}$)")]
    for c, lab in K.STAGES:
        r.append((lab, _ms(g[c], 2), f"{g['share_' + c].mean():.3f}"))
    r.append(("head", "Portfolio Specialisation Outcomes"))
    r.append(("Portfolio breadth (tasks per author)", _ms(g["avg_tasks_per_author"], 3), "--"))
    r.append(("Task overlap", _ms(g["avg_jaccard"], 3), "--"))
    r.append(("head", r"Control Variables ($\mathbf{X}_{pt}$)"))
    for c, lab in SUM_CONTROLS:
        r.append((lab, _ms(g[c], 2), "--"))
    return r


def tab_d1(d):
    est = d["team_type"].isin(K.GROUPS["established"])
    head = [r"\toprule",
            " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{gl}}}" for _, gl in SUM_GROUPS) + r" \\",
            r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
            "Variable & " + " & ".join(["Mean (SD) & Share"] * 3) + r" \\", r"\midrule"]
    L = [r"\begingroup", r"\footnotesize", r"\setlength{\tabcolsep}{8pt}", r"\renewcommand{\arraystretch}{1.2}",
         r"\begin{longtable}{l cc cc cc}",
         r"\caption{\textbf{Summary statistics across team types and time periods, PLOS ONE and Nature "
         r"Portfolio.}}\label{tab:summary_stats_ab} \\"]
    L += head + [r"\endfirsthead", r"\multicolumn{7}{l}{\textit{Table \thetable{} continued}} \\"]
    L += head + [r"\endhead", r"\midrule", r"\multicolumn{7}{r}{\textit{Continued on next page}} \\",
                 r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    csv = []
    for i, (pname, msk) in enumerate([("Panel A: PLOS ONE", d.journal.eq(K.PLOS)),
                                      ("Panel B: Nature Portfolio", ~d.journal.eq(K.PLOS))]):
        if i:
            L.append(r"\pagebreak")
        L.append(rf"\multicolumn{{7}}{{l}}{{\textbf{{{pname}}}}} \\")
        for plab, yrs in PERIODS:
            L += [r"\addlinespace[0.8em]", rf"\multicolumn{{7}}{{l}}{{\textbf{{\textit{{{plab}}}}}}} \\"]
            sub = {"all": d[msk & d.year.isin(yrs)], "est": d[msk & est & d.year.isin(yrs)],
                   "new": d[msk & ~est & d.year.isin(yrs)]}
            blocks = {k: _block(v) for k, v in sub.items()}
            for j, row in enumerate(blocks["all"]):
                if row[0] == "head":
                    L += [r"\addlinespace[0.5em]", rf"\multicolumn{{7}}{{l}}{{\textit{{{row[1]}}}}} \\",
                          r"\addlinespace[0.2em]"]
                    continue
                cells = []
                for g, _ in SUM_GROUPS:
                    cells += list(blocks[g][j][1:])
                L.append(r"\quad " + row[0] + " & " + " & ".join(cells) + r" \\")
                csv.append(dict(panel=pname, period=plab.replace("--", "-"), variable=row[0],
                                **{f"{gl} {k}": v for g, gl in SUM_GROUPS
                                   for k, v in zip(["mean (SD)", "share"], blocks[g][j][1:])}))
            L += [r"\addlinespace[0.45em]",
                  r"\quad Observations ($N$) & " + " & ".join(f"{len(sub[g]):,} & " for g, _ in SUM_GROUPS) + r" \\"]
            csv.append(dict(panel=pname, period=plab.replace("--", "-"), variable="Observations (N)",
                            **{f"{gl} mean (SD)": f"{len(sub[g]):,}" for g, gl in SUM_GROUPS}))
    L += [r"\end{longtable}", r"\endgroup"]
    _write(L, "table1_summary_stats_AB.tex")
    t = pd.DataFrame(csv).fillna("")
    t.to_csv(K.OUT_SI / "table1_summary_stats_AB.csv", index=False)
    return t.set_index(["panel", "period", "variable"])


# SI Table D.2
MIN_PAPERS, MIN_PER_YEAR, P_DAGGER = 500, 10, 0.10
SAMPLES = [("A", "PLOS ONE"), ("N", "Nature Portfolio"), ("P", "Pooled")]
SHORT = {"Ideation": "Ideation", "Data and Coding": "Data", "Execution": "Exec.", "Writing": "Writing",
         "Coordination": "Coord.", "Funding and Resources": "Funding",
         "Tasks per author": "Breadth", "Task overlap": "Overlap"}


def _field_break(df, y, ctrl, fe):
    try:
        b, V, idx, _, _ = C.fit_event(df, y, ctrl, fe)
    except Exception:
        return np.nan
    if any(t not in idx for t in K.PRE + K.POST):
        return np.nan
    return C.wald(np.vstack([C.dev_vec(idx, len(b), h) for h in K.POST]), b, V)


def _keep_field(g):
    per_year = g.groupby("year").size().reindex(YEARS).fillna(0)
    return len(g) >= MIN_PAPERS and per_year.min() >= MIN_PER_YEAR


def _field_estimates(d):
    isA = d["journal"].eq(K.PLOS)
    ctrl = K.CONTROLS + [K.FORMAT_DUMMY]
    spec = {"A": (d[isA], list(K.CONTROLS), []), "N": (d[~isA], ctrl, ["journal"]), "P": (d, ctrl, ["journal"])}
    rows = []
    for s, (ds, c, fe) in spec.items():
        kept = [f for f, g in ds.groupby("field") if _keep_field(g)]
        print(f"{s}: {len(kept)} fields estimated")
        for f in kept:
            g = ds[ds["field"] == f]
            rec = dict(field=f, sample=s, N=len(g))
            for col, lab in K.STAGES:
                ps = [_field_break(g, "share_" + col, c, fe), _field_break(g, "logcnt_" + col, c, fe)]
                rec[f"{lab}|share_p"], rec[f"{lab}|count_p"] = ps
                rec[f"{lab}|p"] = np.nanmin(ps) if not all(pd.isna(ps)) else np.nan
            for col, lab in K.METRICS:
                rec[f"{lab}|p"] = _field_break(g, col, c, fe)
            rows.append(rec)
    return pd.DataFrame(rows)


def _mark(letter, p):
    if pd.isna(p):
        return None
    if p < 0.05:
        return letter
    if p < P_DAGGER:
        return letter + r"$^{\dagger}$"
    return None


def tab_d2(d):
    long = _field_estimates(d)
    K.OUT_SI.mkdir(parents=True, exist_ok=True)
    long.to_csv(K.OUT_SI / "table_field_breaks_joint.csv", index=False)
    outcomes = [lab for _, lab in K.STAGES] + [lab for _, lab in K.METRICS]
    nA = long[long["sample"] == "A"].set_index("field").N
    nN = long[long["sample"] == "N"].set_index("field").N
    nP = long[long["sample"] == "P"].set_index("field").N
    fields = nP.sort_values(ascending=False).index.tolist() + [f for f in set(long.field) if f not in nP.index]
    rows = []
    for f in fields:
        r = {"field": f, "N_A": nA.get(f, np.nan), "N_N": nN.get(f, np.nan)}
        for lab in outcomes:
            marks = []
            for s, _ in SAMPLES:
                x = long[(long.field == f) & (long["sample"] == s)]
                if len(x):
                    m = _mark(s, x.iloc[0][f"{lab}|p"])
                    if m:
                        marks.append(m)
            r[lab] = ", ".join(marks)
        rows.append(r)
    tab = pd.DataFrame(rows)
    ns, nm = len(K.STAGES), len(K.METRICS)
    fmt = lambda x: "--" if pd.isna(x) else f"{int(x):,}"
    L = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
         r"\renewcommand{\arraystretch}{1.15}",
         r"\begin{tabular}{lrr" + "c" * ns + " " + "c" * nm + "}", r"\toprule",
         rf" & \multicolumn{{2}}{{c}}{{$N$}} & \multicolumn{{{ns}}}{{c}}{{A. Within-stage participation}} & "
         rf"\multicolumn{{{nm}}}{{c}}{{B. Portfolio specialisation}} \\",
         rf"\cmidrule(lr){{2-3}} \cmidrule(lr){{4-{3 + ns}}} \cmidrule(lr){{{4 + ns}-{3 + ns + nm}}}",
         "Field & PLOS ONE & Nature Portf. & " + " & ".join(SHORT.get(o, o) for o in outcomes) + r" \\",
         r"\midrule"]
    for _, r in tab.iterrows():
        L.append(f"{_esc(r['field'])} & {fmt(r['N_A'])} & {fmt(r['N_N'])} & "
                 + " & ".join(r[o] for o in outcomes) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\textbf{Significant post-LLM trend departures by field: PLOS ONE, Nature Portfolio and pooled.} "
          r"Each cell lists the samples in which the joint null that the 2023--2025 estimates follow the extrapolated "
          r"linear 2018--2021 trend is rejected: A = PLOS ONE, N = Nature Portfolio, P = pooled. A letter alone "
          r"indicates rejection at the 5\% level; a letter with a dagger ($\dagger$) rejection at the 10\% level but "
          r"not at 5\%. Each field is estimated separately in each sample if it has at least 500 papers and at least "
          r"10 papers in every year; ``--'' in the $N$ columns indicates that the field does not meet this threshold in "
          r"that corpus. Within a field, PLOS ONE models include the team-level controls; Nature Portfolio and pooled "
          r"models add journal fixed effects and the CRediT-label indicator. In Panel A a mark requires a departure in "
          r"the contributor share or in the log contributor count; either one suffices. Tests are two-sided.}",
          r"\label{tab:field_breaks_joint}", r"\end{table}"]
    _write(L, "table_field_breaks_joint.tex")
    counts = pd.DataFrame({name: {SHORT.get(o, o): f"{int((long[long['sample'] == s][f'{o}|p'] < 0.05).sum())}"
                                  f"/{int((long['sample'] == s).sum())}" for o in outcomes}
                           for s, name in SAMPLES}).T
    show = tab.rename(columns={"N_A": "N PLOS ONE", "N_N": "N Nature Portfolio", **SHORT}).set_index("field")
    show = show.replace(r"\$\^\{\\dagger\}\$", "†", regex=True)
    return show, counts, long
