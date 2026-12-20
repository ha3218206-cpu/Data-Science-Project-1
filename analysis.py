"""
analysis.py
===========
Statistics, GroupBy, Crosstab/Pivot and the dashboard numbers.
Every number is calculated with Pandas from the dataset the user is working on.
Each function returns (payload_for_the_browser, DataFrame_for_CSV_export).
"""

from __future__ import annotations

import pandas as pd

from data_processor import (ApiError, find_col, frame_to_table, is_numeric, need_columns,
                            numeric_columns, py)

NUMERIC_ONLY = {"mean", "median", "sum", "std", "var"}
STAT_OPERATIONS = ["count", "mean", "median", "mode", "min", "max", "sum", "std", "var",
                   "describe", "value_counts", "unique", "nunique", "corr"]
AGGREGATIONS = ["mean", "median", "sum", "min", "max", "count"]
DISPLAY_LIMIT = 200


def _result(title, table_df, code, include_index=False, note=None, headline=None, decimals=4,
            index_label=None):
    if include_index and index_label and table_df.index.name is None:
        table_df = table_df.rename_axis(index_label)
    export_df = table_df.reset_index() if include_index else table_df
    payload = {"title": title, "code": code, "note": note, "headline": headline,
               "table": frame_to_table(table_df, include_index=include_index, decimals=decimals,
                                       max_rows=DISPLAY_LIMIT)}
    return payload, export_df


# --------------------------------------------------------------------------
# Statistical Analysis
# --------------------------------------------------------------------------
def run_stat(df: pd.DataFrame, op: str, columns: list[str]):
    if op not in STAT_OPERATIONS:
        raise ApiError("Unknown statistic.")
    if op == "corr":
        cols = [c for c in (columns or numeric_columns(df)) if c in df.columns]
        cols = [c for c in cols if is_numeric(df[c])]
        if len(cols) < 2:
            raise ApiError("Correlation needs at least two numeric columns.")
        m = df[cols].corr()
        return _result("Correlation matrix", m, f"df[{cols}].corr()", include_index=True, decimals=3, index_label="column",
                       note="Values run from -1 to 1. Correlation does not prove causation.")

    cols = need_columns(df, columns, "column")
    if op in NUMERIC_ONLY:
        bad = [c for c in cols if not is_numeric(df[c])]
        if bad:
            raise ApiError(f"{op}() needs numeric columns. Text column(s) selected: {', '.join(bad)}.")
    code_cols = repr(cols[0]) if len(cols) == 1 else repr(cols)
    target = f"df[{code_cols}]"

    if op in {"count", "mean", "median", "min", "max", "sum", "std", "var"}:
        series = getattr(df[cols], op)()
        out = series.rename("Result").rename_axis("Column").reset_index()
        headline = py(series.iloc[0], 4) if len(cols) == 1 else None
        note = {"count": "count() ignores missing values.",
                "std": "Sample standard deviation (ddof=1).",
                "var": "Sample variance (ddof=1)."}.get(op)
        return _result(f"{op}()", out, f"{target}.{op}()", headline=headline, note=note)

    if op == "mode":
        rows = []
        for c in cols:
            m = df[c].mode()
            freq = int((df[c] == m.iloc[0]).sum()) if len(m) else 0
            rows.append({"Column": c, "Mode": ", ".join(str(py(x)) for x in m.tolist()[:10]) or "-",
                         "Times it appears": freq})
        out = pd.DataFrame(rows)
        headline = out["Mode"].iloc[0] if len(cols) == 1 else None
        return _result("mode()", out, f"{target}.mode()", headline=headline,
                       note="If several values tie, all of them are listed.")

    if op == "describe":
        has_text = any(not is_numeric(df[c]) for c in cols)
        res = df[cols].describe(include="all") if has_text else df[cols].describe()
        arg = 'include="all"' if has_text else ""
        return _result("describe()", res, f"{target}.describe({arg})", include_index=True, decimals=3,
                       index_label="statistic")

    if op == "value_counts":
        frames = []
        for c in cols:
            vc = df[c].value_counts()
            f = pd.DataFrame({"Column": c, "Value": vc.index, "Count": vc.values,
                              "Percent": (vc.values / max(vc.sum(), 1) * 100).round(2)})
            frames.append(f)
        out = pd.concat(frames, ignore_index=True)
        out["Value"] = out["Value"].astype(str)
        if len(cols) == 1:
            out = out.drop(columns="Column")
        miss = int(df[cols].isna().sum().sum())
        note = f"Missing values are not counted ({miss} missing in the selected column(s))." if miss else None
        return _result("value_counts()", out, f"{target}.value_counts()", note=note, decimals=2)

    if op == "unique":
        if len(cols) == 1:
            u = df[cols[0]].unique()
            out = pd.DataFrame({cols[0]: [py(x) for x in u]})
            note = f"{len(u)} distinct value(s) (missing values count as one)."
        else:
            out = pd.DataFrame([{"Column": c, "Distinct values": df[c].nunique(),
                                 "Values (first 20)": ", ".join(str(py(x)) for x in df[c].dropna().unique()[:20])}
                                for c in cols])
            note = None
        return _result("unique()", out, f"{target}.unique()", note=note)

    # nunique
    s = df[cols].nunique()
    out = s.rename("Distinct values").rename_axis("Column").reset_index()
    headline = py(s.iloc[0]) if len(cols) == 1 else None
    return _result("nunique()", out, f"{target}.nunique()", headline=headline,
                   note="Counts distinct values, ignoring missing values.")


# --------------------------------------------------------------------------
# GroupBy and aggregation
# --------------------------------------------------------------------------
def run_groupby(df, by, values, aggs, sort_by=None, descending=True):
    by = need_columns(df, by, "column to group by")
    aggs = [a for a in (aggs or []) if a in AGGREGATIONS]
    if not aggs:
        raise ApiError("Select at least one aggregation.")
    values = [v for v in (values or []) if v in df.columns and v not in by]
    excluded = int(df[by].isna().any(axis=1).sum())

    if not values:
        if aggs != ["count"]:
            raise ApiError("Select at least one value column (or choose only 'count').")
        res = df.groupby(by).size().rename("count").reset_index()
        code = f"df.groupby({by}).size()"
    else:
        numeric_aggs = set(aggs) - {"count", "min", "max"}
        bad = [v for v in values if not is_numeric(df[v])]
        if numeric_aggs and bad:
            raise ApiError(f"{', '.join(sorted(numeric_aggs))} need numeric value columns. "
                           f"Text column(s) selected: {', '.join(bad)}.")
        g = df.groupby(by)[values].agg(aggs)
        g.columns = [f"{c}_{a}" for c, a in g.columns]
        res = g.reset_index()
        code = f"df.groupby({by})[{values}].agg({aggs})"
    if sort_by:
        if sort_by not in res.columns:
            raise ApiError("Cannot sort by that result column.")
        res = res.sort_values(sort_by, ascending=not descending).reset_index(drop=True)
    note = (f"{excluded} row(s) with a missing group value are left out of the groups."
            if excluded else None)
    return _result("groupby().agg()", res, code, note=note, decimals=2)


def notebook_department_summary(df):
    """Notebook section 13: 'Multiple aggregations by department' (named aggregation)."""
    dep = find_col(df, "Department")
    sid, fin, att = find_col(df, "Student_ID"), find_col(df, "Final_Marks"), find_col(df, "Attendance_Percent")
    if not all([dep, sid, fin, att]):
        raise ApiError("This preset needs Department, Student_ID, Final_Marks and Attendance_Percent columns.")
    res = df.groupby(dep).agg(Student_Count=(sid, "count"), Average_Final=(fin, "mean"),
                              Highest_Final=(fin, "max"), Average_Attendance=(att, "mean")).round(2).reset_index()
    code = (f"df.groupby('{dep}').agg(\n    Student_Count=('{sid}', 'count'),\n    Average_Final=('{fin}', 'mean'),\n"
            f"    Highest_Final=('{fin}', 'max'),\n    Average_Attendance=('{att}', 'mean')\n).round(2)")
    return _result("Notebook preset: multiple aggregations by department", res, code, decimals=2)


def run_crosstab(df, index, columns, normalize=None, margins=False):
    index = need_columns(df, index, "row column")[0]
    columns = need_columns(df, columns, "column field")[0]
    norm = normalize if normalize in ("index", "columns", "all") else False
    ct = pd.crosstab(df[index], df[columns], normalize=norm, margins=bool(margins))
    ct.columns = [str(c) for c in ct.columns]
    code = f"pd.crosstab(df['{index}'], df['{columns}'], normalize={norm!r}, margins={bool(margins)})"
    return _result("crosstab()", ct, code, include_index=True, decimals=3,
                   note="Counts how often each pair of values occurs together." if not norm
                   else "Values are proportions (0-1).")


def run_pivot(df, values, index, columns, aggfunc):
    index = need_columns(df, index, "row column")[0]
    values = need_columns(df, values, "value column")[0]
    if aggfunc not in AGGREGATIONS:
        raise ApiError("Choose an aggregation.")
    if aggfunc not in ("count", "min", "max") and not is_numeric(df[values]):
        raise ApiError(f"{aggfunc} needs a numeric value column.")
    cols = columns if columns and columns in df.columns else None
    pv = pd.pivot_table(df, values=values, index=index, columns=cols, aggfunc=aggfunc)
    if cols:
        pv.columns = [str(c) for c in pv.columns]
    code = (f"pd.pivot_table(df, values='{values}', index='{index}', "
            f"columns={cols!r}, aggfunc='{aggfunc}')")
    return _result("pivot_table()", pv, code, include_index=True, decimals=2)


# --------------------------------------------------------------------------
# Dashboard numbers (notebook section 19 'Final insights' + KPI cards)
# --------------------------------------------------------------------------
def _yes(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(["yes", "y", "true", "1", "pass", "passed"])


def dashboard(df: pd.DataFrame) -> dict:
    sid = find_col(df, "Student_ID")
    fin = find_col(df, "Final_Marks")
    att = find_col(df, "Attendance_Percent")
    pas = find_col(df, "Passed")
    name = find_col(df, "Name")
    dept = find_col(df, "Department")

    def who(col, idx):
        return str(df.loc[idx, name]) if name else None

    fin_ok = fin is not None and is_numeric(df[fin]) and df[fin].notna().any()
    att_ok = att is not None and is_numeric(df[att]) and df[att].notna().any()
    kpis = [
        {"key": "students", "label": "Total students",
         "value": int(df[sid].nunique()) if sid else int(len(df)),
         "hint": "unique Student_ID values" if sid else "Student_ID column not found - using row count"},
        {"key": "records", "label": "Dataset records", "value": int(len(df)),
         "hint": f"{df.shape[1]} columns"},
        {"key": "avg_final", "label": "Average final marks",
         "value": py(df[fin].mean(), 2) if fin_ok else None, "hint": "mean of Final_Marks" if fin_ok else "needs a numeric Final_Marks column"},
        {"key": "max_final", "label": "Highest marks",
         "value": py(df[fin].max()) if fin_ok else None,
         "hint": f"scored by {who(fin, df[fin].idxmax())}" if fin_ok and name else ("max of Final_Marks" if fin_ok else "needs Final_Marks")},
        {"key": "min_final", "label": "Lowest marks",
         "value": py(df[fin].min()) if fin_ok else None,
         "hint": f"scored by {who(fin, df[fin].idxmin())}" if fin_ok and name else ("min of Final_Marks" if fin_ok else "needs Final_Marks")},
        {"key": "pass_pct", "label": "Pass percentage",
         "value": py(_yes(df[pas].dropna()).mean() * 100, 1) if pas and df[pas].notna().any() else None,
         "suffix": "%", "hint": "share of Passed = Yes" if pas else "needs a Passed column"},
        {"key": "avg_att", "label": "Average attendance",
         "value": py(df[att].mean(), 1) if att_ok else None, "suffix": "%",
         "hint": "mean of Attendance_Percent" if att_ok else "needs Attendance_Percent"},
    ]

    insights = [f"{len(df)} records in the working dataset."]
    if fin_ok:
        insights.append(f"Average final marks are {df[fin].mean():.2f}; the median is {df[fin].median():.1f}.")
        top, low = df[fin].idxmax(), df[fin].idxmin()
        insights.append(f"Highest final mark: {py(df.loc[top, fin])}" + (f" ({who(fin, top)})." if name else "."))
        insights.append(f"Lowest final mark: {py(df.loc[low, fin])}" + (f" ({who(fin, low)})." if name else "."))
        if dept and df[dept].notna().any():
            best = df.groupby(dept)[fin].mean().idxmax()
            insights.append(f"{best} has the highest average final marks.")
    if att_ok:
        insights.append(f"Average attendance is {df[att].mean():.1f}%.")
    if pas:
        vc = df[pas].value_counts()
        insights.append("Pass / fail counts: " + ", ".join(f"{k} = {int(v)}" for k, v in vc.items()) + ".")

    missing = int(df.isna().sum().sum())
    dups = int(df.duplicated().sum())
    return {"kpis": kpis, "insights": insights,
            "quality": {"missing_cells": missing, "duplicate_rows": dups, "clean": missing == 0 and dups == 0}}
