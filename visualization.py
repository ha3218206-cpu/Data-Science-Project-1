"""
visualization.py
================
Builds Plotly chart definitions ({"data": [...], "layout": {...}}) from the user's
dataset with Pandas + NumPy. The browser draws them with Plotly.js
(plotly.js reads exactly this JSON format - the same one Python's plotly package
produces with fig.to_json()), so this module needs no extra Python package.

Colours: categorical colours are used in a fixed order (never cycled). More than
8 groups are folded into "Other" instead of inventing extra colours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_processor import ApiError, find_col, frame_to_table, is_numeric, need_columns, numeric_columns, py

# Validated dark-surface categorical palette: blue, orange, aqua, yellow, magenta, green, violet, red
COLORWAY = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
OTHER_GREY = "#6f819f"
TEXT, MUTED = "#d5e0f5", "#8da2c8"
GRID, AXIS = "rgba(141,162,200,0.16)", "rgba(141,162,200,0.35)"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"  # status colours (always paired with the Pass / Fail label)
MAX_BAR_CATEGORIES = 30
MAX_GROUPS = 8


def _vals(s: pd.Series) -> list:
    return [py(v) for v in s.tolist()]


def _layout(xtitle=None, ytitle=None, title=None, legend=False, **extra) -> dict:
    lay = {
        "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "DM Sans, system-ui, sans-serif", "color": TEXT, "size": 12},
        "margin": {"l": 56, "r": 18, "t": 44 if title else 18, "b": 52},
        "colorway": COLORWAY, "bargap": 0.28, "autosize": True,
        "xaxis": {"title": {"text": xtitle or "", "font": {"color": MUTED}}, "gridcolor": GRID,
                  "linecolor": AXIS, "zerolinecolor": AXIS, "automargin": True, "tickfont": {"color": MUTED}},
        "yaxis": {"title": {"text": ytitle or "", "font": {"color": MUTED}}, "gridcolor": GRID,
                  "linecolor": AXIS, "zerolinecolor": AXIS, "automargin": True, "tickfont": {"color": MUTED}},
        "showlegend": bool(legend),
        "legend": {"orientation": "h", "y": -0.28, "x": 0, "font": {"color": TEXT}},
        "hoverlabel": {"bgcolor": "#0b1630", "bordercolor": "#3b82f6", "font": {"color": "#eef3ff"}},
    }
    if title:
        lay["title"] = {"text": title, "font": {"size": 15, "color": TEXT}, "x": 0.02}
    lay.update(extra)
    return lay


def _fig(data, layout, table=None, summary=None, warnings=None) -> dict:
    return {"figure": {"data": data, "layout": layout}, "table": table, "summary": summary,
            "warnings": warnings or []}


def _need_numeric(df, col, role):
    if not is_numeric(df[col]):
        raise ApiError(f"{role} must be a numeric column, but {col} is text.")


def _fold_other(counts: pd.Series, keep: int):
    if len(counts) <= keep:
        return counts, False
    top = counts.iloc[:keep]
    other = counts.iloc[keep:].sum()
    return pd.concat([top, pd.Series({"Other": other})]), True


# --------------------------------------------------------------------------
# Individual chart types
# --------------------------------------------------------------------------
def bar_chart(df, x, y=None, agg="mean", color=None, title=None, horizontal=False):
    x = need_columns(df, x, "X column")[0]
    warnings = []
    if y:
        y = need_columns(df, y, "Y column")[0]
        _need_numeric(df, y, "Y")
        if agg not in ("mean", "median", "sum", "min", "max", "count"):
            raise ApiError("Unknown aggregation.")
    else:
        agg = "count"
    ylabel = f"{agg} of {y}" if y else "Number of rows"

    if color and color != x:
        color = need_columns(df, color, "Group column")[0]
        base = df[[x, color] + ([y] if y else [])].dropna(subset=[x, color])
        base[x], base[color] = base[x].astype(str), base[color].astype(str)
        g = (base.groupby([x, color])[y].agg(agg) if y else base.groupby([x, color]).size()).unstack(color)
        order = base[x].value_counts().index[:MAX_BAR_CATEGORIES]
        g = g.loc[[o for o in order if o in g.index]]
        cols = list(g.columns)[:MAX_GROUPS]
        if len(g.columns) > MAX_GROUPS:
            warnings.append(f"Only the first {MAX_GROUPS} groups are shown.")
        data = []
        for i, c in enumerate(cols):
            data.append({"type": "bar", "name": str(c), "x": _vals(g.index.to_series()) if not horizontal else _vals(g[c]),
                         "y": _vals(g[c]) if not horizontal else _vals(g.index.to_series()),
                         "orientation": "h" if horizontal else "v",
                         "marker": {"color": COLORWAY[i], "line": {"width": 0}},
                         "hovertemplate": f"{x}: %{{{'y' if horizontal else 'x'}}}<br>{c}: %{{{'x' if horizontal else 'y'}:.2f}}<extra></extra>"})
        lay = _layout(ylabel if horizontal else x, x if horizontal else ylabel, title, legend=True, barmode="group")
        tab = g.reset_index()
        tab.columns = [str(c) for c in tab.columns]
        return _fig(data, lay, frame_to_table(tab, decimals=2), f"{ylabel} by {x} and {color}", warnings)

    base = df[[x] + ([y] if y else [])].dropna(subset=[x])
    base[x] = base[x].astype(str)
    s = base.groupby(x)[y].agg(agg) if y else base[x].value_counts()
    s = s.sort_values(ascending=False)
    if len(s) > MAX_BAR_CATEGORIES:
        warnings.append(f"{len(s)} categories found; showing the top {MAX_BAR_CATEGORIES}.")
        s = s.iloc[:MAX_BAR_CATEGORIES]
    cats, vals = _vals(s.index.to_series()), _vals(s)
    bar = {"type": "bar", "x": vals if horizontal else cats, "y": cats if horizontal else vals,
           "orientation": "h" if horizontal else "v", "marker": {"color": COLORWAY[0], "line": {"width": 0}},
           "hovertemplate": ("%{y}: %{x:.2f}" if horizontal else "%{x}: %{y:.2f}") + "<extra></extra>"}
    lay = _layout(ylabel if horizontal else x, x if horizontal else ylabel, title)
    if horizontal:
        lay["yaxis"]["autorange"] = "reversed"
    tab = pd.DataFrame({x: cats, ylabel: vals})
    return _fig([bar], lay, frame_to_table(tab, decimals=2), f"{ylabel} for each {x}", warnings)


def histogram(df, x, bins=None, color=None, title=None):
    x = need_columns(df, x, "X column")[0]
    _need_numeric(df, x, "X")
    vals = df[x].dropna()
    if vals.empty:
        raise ApiError(f"{x} has no values to plot.")
    nb = int(bins) if bins else None
    if nb is not None and not 2 <= nb <= 100:
        raise ApiError("Number of bins must be between 2 and 100.")
    warnings = []
    if color and color != x:
        color = need_columns(df, color, "Group column")[0]
        sub = df[[x, color]].dropna()
        sub[color] = sub[color].astype(str)
        cats = list(sub[color].value_counts().index)[:MAX_GROUPS]
        data = []
        for i, c in enumerate(cats):
            t = {"type": "histogram", "name": c, "x": _vals(sub.loc[sub[color] == c, x]), "opacity": 0.75,
                 "marker": {"color": COLORWAY[i], "line": {"color": "#0a1226", "width": 1}}}
            if nb:
                t["nbinsx"] = nb
            data.append(t)
        if sub[color].nunique() > MAX_GROUPS:
            warnings.append(f"Only the {MAX_GROUPS} largest groups are shown.")
        lay = _layout(x, "Number of rows", title, legend=True, barmode="overlay")
    else:
        t = {"type": "histogram", "x": _vals(vals), "marker": {"color": COLORWAY[0], "line": {"color": "#0a1226", "width": 1}},
             "hovertemplate": "range %{x}<br>count %{y}<extra></extra>"}
        if nb:
            t["nbinsx"] = nb
        data, lay = [t], _layout(x, "Number of rows", title)
    return _fig(data, lay, None, f"Distribution of {x} ({len(vals)} values)", warnings)


def pie_chart(df, names, values=None, agg="sum", donut=False, title=None, label_map=None, color_map=None):
    names = need_columns(df, names, "Category column")[0]
    base = df[[names] + ([values] if values else [])].dropna(subset=[names])
    if values:
        values = need_columns(df, values, "Value column")[0]
        _need_numeric(df, values, "Values")
        s = base.groupby(names)[values].agg(agg if agg in ("sum", "mean", "median", "count", "min", "max") else "sum")
    else:
        s = base[names].value_counts()
    s = s[s > 0].sort_values(ascending=False)
    s.index = s.index.astype(str)
    warnings = []
    if not color_map:
        s, folded = _fold_other(s, MAX_GROUPS - 1)
        if folded:
            warnings.append(f"Smaller slices were combined into 'Other' (max {MAX_GROUPS} slices).")
    labels = [label_map.get(i, i) if label_map else i for i in s.index]
    if color_map:
        colors = [color_map.get(i, OTHER_GREY) for i in s.index]
    else:
        colors = [OTHER_GREY if i == "Other" else COLORWAY[k] for k, i in enumerate(s.index)]
    trace = {"type": "pie", "labels": labels, "values": _vals(s), "hole": 0.55 if donut else 0,
             "marker": {"colors": colors, "line": {"color": "#0a1226", "width": 2}},
             "textinfo": "label+percent", "textfont": {"color": "#ffffff"}, "sort": False,
             "hovertemplate": "%{label}<br>%{value} (%{percent})<extra></extra>"}
    lay = _layout(None, None, title, legend=True)
    lay["margin"] = {"l": 12, "r": 12, "t": 44 if title else 12, "b": 40}
    tab = pd.DataFrame({names: labels, "Value": _vals(s), "Percent": (s / s.sum() * 100).round(2).tolist()})
    return _fig([trace], lay, frame_to_table(tab, decimals=2), f"Share of each {names}", warnings)


def scatter_chart(df, x, y, color=None, trendline=False, title=None):
    x = need_columns(df, x, "X column")[0]
    y = need_columns(df, y, "Y column")[0]
    _need_numeric(df, x, "X")
    _need_numeric(df, y, "Y")
    cols = [x, y] + ([color] if color and color not in (x, y) else [])
    sub = df[cols].dropna()
    if sub.empty:
        raise ApiError("No rows have both X and Y values.")
    warnings, data = [], []
    marker_line = {"color": "#0a1226", "width": 1}
    if len(cols) == 3:
        color = cols[2]
        if is_numeric(sub[color]):
            data.append({"type": "scatter", "mode": "markers", "x": _vals(sub[x]), "y": _vals(sub[y]),
                         "marker": {"size": 9, "color": _vals(sub[color]), "colorscale": [[0, "#cce3fd"], [1, "#0f4a96"]],
                                    "showscale": True, "colorbar": {"title": {"text": color}, "tickfont": {"color": MUTED}},
                                    "line": marker_line}, "name": color,
                         "hovertemplate": f"{x}: %{{x}}<br>{y}: %{{y}}<br>{color}: %{{marker.color}}<extra></extra>"})
            legend = False
        else:
            cats = list(sub[color].astype(str).value_counts().index)
            if len(cats) > MAX_GROUPS:
                warnings.append(f"Only the {MAX_GROUPS} largest groups are shown.")
            for i, c in enumerate(cats[:MAX_GROUPS]):
                part = sub[sub[color].astype(str) == c]
                data.append({"type": "scatter", "mode": "markers", "name": c, "x": _vals(part[x]), "y": _vals(part[y]),
                             "marker": {"size": 9, "color": COLORWAY[i], "line": marker_line},
                             "hovertemplate": f"{c}<br>{x}: %{{x}}<br>{y}: %{{y}}<extra></extra>"})
            legend = True
    else:
        data.append({"type": "scatter", "mode": "markers", "x": _vals(sub[x]), "y": _vals(sub[y]),
                     "marker": {"size": 9, "color": COLORWAY[0], "line": marker_line}, "name": "rows",
                     "hovertemplate": f"{x}: %{{x}}<br>{y}: %{{y}}<extra></extra>"})
        legend = False
    summary = f"{len(sub)} points"
    if trendline and len(sub) >= 3 and sub[x].nunique() > 1:
        slope, intercept = np.polyfit(sub[x].astype(float), sub[y].astype(float), 1)
        r = float(np.corrcoef(sub[x].astype(float), sub[y].astype(float))[0, 1])
        xs = [float(sub[x].min()), float(sub[x].max())]
        data.append({"type": "scatter", "mode": "lines", "x": xs, "y": [slope * v + intercept for v in xs],
                     "name": "trend line", "line": {"color": "#eef3ff", "width": 2, "dash": "dot"},
                     "hoverinfo": "skip"})
        legend = True
        summary += f"; correlation r = {r:.2f} (correlation is not causation)"
    return _fig(data, _layout(x, y, title, legend=legend), None, summary, warnings)


def box_chart(df, y, x=None, title=None):
    y = need_columns(df, y, "Y column")[0]
    _need_numeric(df, y, "Y")
    warnings = []
    style = {"color": COLORWAY[0], "outliercolor": COLORWAY[1]}
    if x and x != y:
        x = need_columns(df, x, "Group column")[0]
        sub = df[[x, y]].dropna()
        sub[x] = sub[x].astype(str)
        cats = list(sub[x].value_counts().index)[:12]
        if sub[x].nunique() > 12:
            warnings.append("Only the 12 largest groups are shown.")
        data = [{"type": "box", "name": c, "y": _vals(sub.loc[sub[x] == c, y]), "boxpoints": "outliers",
                 "marker": {"color": COLORWAY[0], "size": 5}, "line": {"color": COLORWAY[0], "width": 1.5},
                 "fillcolor": "rgba(51,140,237,0.25)"} for c in cats]
        lay = _layout(x, y, title)
    else:
        v = df[y].dropna()
        if v.empty:
            raise ApiError(f"{y} has no values to plot.")
        data = [{"type": "box", "name": y, "y": _vals(v), "boxpoints": "outliers",
                 "marker": {"color": COLORWAY[0], "size": 5}, "line": {"color": COLORWAY[0], "width": 1.5},
                 "fillcolor": "rgba(51,140,237,0.25)"}]
        lay = _layout(None, y, title)
    lay["showlegend"] = False
    return _fig(data, lay, None, f"Spread of {y}: box = middle 50%, line = median, dots = outliers", warnings)


def heatmap_chart(df, columns=None, title=None):
    cols = columns or numeric_columns(df)
    cols = [c for c in cols if c in df.columns and is_numeric(df[c])]
    if len(cols) < 2:
        raise ApiError("A correlation heatmap needs at least two numeric columns.")
    corr = df[cols].corr()
    z = [[py(v, 3) for v in row] for row in corr.values.tolist()]
    text = [[("" if v is None else f"{v:.2f}") for v in row] for row in z]
    trace = {"type": "heatmap", "z": z, "x": cols, "y": cols, "zmin": -1, "zmax": 1, "text": text,
             "texttemplate": "%{text}", "textfont": {"size": 11, "color": "#ffffff"},
             # diverging: red (negative) - grey (zero) - blue (positive)
             "colorscale": [[0, "#eb6263"], [0.5, "#383838"], [1, "#338ced"]],
             "colorbar": {"tickfont": {"color": MUTED}, "outlinewidth": 0},
             "xgap": 2, "ygap": 2, "hovertemplate": "%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>"}
    lay = _layout(None, None, title)
    lay["margin"] = {"l": 120, "r": 18, "t": 44 if title else 18, "b": 110}
    lay["yaxis"]["autorange"] = "reversed"
    lay["xaxis"]["tickangle"] = -35
    tab = corr.round(3).reset_index().rename(columns={"index": ""})
    return _fig([trace], lay, frame_to_table(tab, decimals=3),
                "Pearson correlation between numeric columns (-1 to 1)")


def build_chart(df: pd.DataFrame, spec: dict) -> dict:
    kind = spec.get("type")
    title = (spec.get("title") or "").strip() or None
    if kind == "bar":
        return bar_chart(df, spec.get("x"), spec.get("y") or None, spec.get("agg") or "mean",
                         spec.get("color") or None, title, bool(spec.get("horizontal")))
    if kind == "histogram":
        return histogram(df, spec.get("x"), spec.get("bins") or None, spec.get("color") or None, title)
    if kind == "pie":
        return pie_chart(df, spec.get("x"), spec.get("y") or None, spec.get("agg") or "sum",
                         bool(spec.get("donut")), title)
    if kind == "scatter":
        return scatter_chart(df, spec.get("x"), spec.get("y"), spec.get("color") or None,
                             bool(spec.get("trendline")), title)
    if kind == "box":
        return box_chart(df, spec.get("y"), spec.get("x") or None, title)
    if kind == "heatmap":
        return heatmap_chart(df, spec.get("columns") or None, title)
    raise ApiError("Unknown chart type.")


# --------------------------------------------------------------------------
# Dashboard charts (use the columns of the notebook's dataset when present)
# --------------------------------------------------------------------------
def dashboard_charts(df: pd.DataFrame) -> list[dict]:
    charts = []

    def add(cid, title, subtitle, fn):
        try:
            r = fn()
            charts.append({"id": cid, "title": title, "subtitle": subtitle, "figure": r["figure"]})
        except ApiError:
            pass

    fin, dept = find_col(df, "Final_Marks"), find_col(df, "Department")
    att, gen = find_col(df, "Attendance_Percent"), find_col(df, "Gender")
    city, pas = find_col(df, "City"), find_col(df, "Passed")

    if fin:
        add("hist_final", "Distribution of final marks", "How many students fall in each marks range",
            lambda: histogram(df, fin, bins=10))
    if fin and dept:
        add("dept_avg", "Average final marks by department", "Mean Final_Marks per department",
            lambda: bar_chart(df, dept, fin, "mean"))
    if pas:
        add("pass_fail", "Pass vs fail", "Share of students by Passed",
            lambda: pie_chart(df, pas, donut=True, label_map={"Yes": "Pass", "No": "Fail"},
                              color_map={"Yes": GOOD, "No": CRITICAL}))
    if att and fin:
        add("att_scatter", "Attendance vs final marks", "Each dot is one student" + (", coloured by gender" if gen else ""),
            lambda: scatter_chart(df, att, fin, gen))
    if city:
        add("city_count", "Students by city", "Number of records per city",
            lambda: bar_chart(df, city, horizontal=True))
    marks = [find_col(df, c) for c in ("Assignment_Score", "Midterm_Marks", "Final_Marks")]
    if dept and all(marks):
        def grouped():
            g = df.groupby(dept)[marks].mean().round(2)
            data = [{"type": "bar", "name": m, "x": _vals(g.index.to_series().astype(str)), "y": _vals(g[m]),
                     "marker": {"color": COLORWAY[i]}, "hovertemplate": f"{m}<br>%{{x}}: %{{y:.2f}}<extra></extra>"}
                    for i, m in enumerate(marks)]
            return _fig(data, _layout(dept, "Average marks", None, legend=True, barmode="group"))
        add("dept_marks", "Average marks by department", "Assignment, midterm and final side by side", grouped)

    if not charts:  # generic fallback for any other uploaded CSV
        nums = numeric_columns(df)
        cats = [c for c in df.columns if c not in nums and 1 < df[c].nunique() <= 30]
        if nums:
            add("g_hist", f"Distribution of {nums[0]}", "First numeric column", lambda: histogram(df, nums[0]))
        if cats:
            add("g_bar", f"Rows per {cats[0]}", "First text column with few distinct values",
                lambda: bar_chart(df, cats[0]))
        if len(nums) >= 2:
            add("g_heat", "Correlation heatmap", "All numeric columns", lambda: heatmap_chart(df))
    return charts
