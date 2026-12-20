"""
app.py - Student Analytics Pro (Flask)
======================================
Run locally:   python app.py          -> http://127.0.0.1:5000
Run on Render: gunicorn app:app       (see render.yaml)

This file only handles web requests. The Pandas work is in:
    data_processor.py  (load, clean, filter, transform, combine, session state)
    analysis.py        (statistics, groupby, crosstab, dashboard numbers)
    visualization.py   (Plotly chart definitions)
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, g, jsonify, render_template, request, session
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from werkzeug.utils import secure_filename

import analysis
import data_processor as dp
import visualization as viz
from data_processor import ApiError, py

BASE_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_MB = 5

app = Flask(__name__)
# SECRET_KEY signs the session cookie. On Render it is generated for you (render.yaml).
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or os.urandom(32).hex()
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = bool(os.environ.get("RENDER"))  # HTTPS only when hosted
app.config["JSON_SORT_KEYS"] = False
logging.basicConfig(level=logging.INFO)

store = dp.SessionStore()


# --------------------------------------------------------------------------
# Per-user session handling (each browser gets its own dataset)
# --------------------------------------------------------------------------
@app.before_request
def load_session():
    if not request.path.startswith("/api/"):
        return
    sid, s = store.get(session.get("sid"))
    session["sid"] = sid
    session.permanent = False
    g.s = s
    s.lock.acquire()  # one request at a time per user keeps their data consistent
    g.locked = True


@app.teardown_request
def release_session(_exc):
    if g.pop("locked", False):
        g.s.lock.release()


@app.after_request
def no_cache_api(resp):
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


# --------------------------------------------------------------------------
# Helpers + error handling
# --------------------------------------------------------------------------
def ok(**payload):
    return jsonify(py({"ok": True, **payload}))


def body() -> dict:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def int_arg(data, key, default, lo=None, hi=None):
    try:
        v = int(data.get(key, default))
    except (TypeError, ValueError):
        raise ApiError(f"'{key}' must be a whole number.")
    if lo is not None and v < lo:
        raise ApiError(f"'{key}' must be at least {lo}.")
    if hi is not None and v > hi:
        raise ApiError(f"'{key}' must be at most {hi}.")
    return v


def source_df(data=None):
    """Which dataset to analyse: the working dataset (default) or the filtered one."""
    src = (data or {}).get("source") or request.args.get("source") or "working"
    return g.s.get_df("filtered" if src == "filtered" else "working")


def mutation_result(before_df, after_df, action, detail, code, **extra):
    """Commit a change to the working dataset and describe it (before / after)."""
    before, after = dp.snapshot(before_df), dp.snapshot(after_df)
    had_filters = bool(g.s.filters)
    g.s.commit(after_df, action, detail)
    changed_cols = [c for c in after_df.columns if c not in before_df.columns or
                    (c in before_df.columns and not before_df[c].equals(after_df[c]))] if len(before_df) == len(after_df) else []
    preview_cols = (changed_cols or list(after_df.columns))[:8]
    preview = dp.frame_to_table(after_df[preview_cols].head(8), include_index=True)
    preview["columns"][0] = "index"
    msg = detail + (" Active filters were cleared because the dataset changed." if had_filters else "")
    return ok(message=msg, before=before, after=after, code=code, preview=preview,
              columns_after=[str(c) for c in after_df.columns], **extra)


@app.errorhandler(ApiError)
def handle_api_error(e: ApiError):
    return jsonify({"ok": False, "error": e.message}), e.status


@app.errorhandler(RequestEntityTooLarge)
def handle_too_large(_e):
    return jsonify({"ok": False, "error": f"File is too large. The limit is {MAX_UPLOAD_MB} MB."}), 413


@app.errorhandler(HTTPException)
def handle_http(e: HTTPException):
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": e.description or e.name}), e.code
    return e


@app.errorhandler(Exception)
def handle_unexpected(e: Exception):
    app.logger.exception("Unexpected error")
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": "Something went wrong while processing that request. "
                                              "Check your inputs, or reset the dataset and try again."}), 500
    raise e


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
@app.route("/")
def index():
    local_plotly = (BASE_DIR / "static" / "js" / "vendor" / "plotly.min.js").exists()
    return render_template("index.html", local_plotly=local_plotly, max_upload_mb=MAX_UPLOAD_MB)


@app.route("/healthz")
def healthz():
    return "ok"


# --------------------------------------------------------------------------
# Dataset: info, upload, reset
# --------------------------------------------------------------------------
@app.get("/api/dataset/info")
def dataset_info():
    s, df = g.s, g.s.df
    notice, s.notice = s.notice, None
    try:
        filtered_rows = len(s.filtered()) if s.filters else None
    except ApiError:
        filtered_rows = None
    snap = dp.snapshot(df)
    return ok(
        name=s.source_name, source_kind=s.source_kind, rows=snap["rows"], columns=snap["columns"],
        column_names=[str(c) for c in df.columns],
        numeric_columns=dp.numeric_columns(df), categorical_columns=dp.categorical_columns(df),
        dtypes={str(c): str(t) for c, t in df.dtypes.items()},
        missing_total=snap["missing_total"], duplicates=snap["duplicates"],
        is_modified=not df.equals(s.original), original_shape=list(s.original.shape),
        filters=s.filters, filtered_rows=filtered_rows, history=s.history[::-1],
        operators=dp.OPERATORS, apply_functions=dp.apply_function_catalog(),
        stat_operations=analysis.STAT_OPERATIONS, aggregations=analysis.AGGREGATIONS, notice=notice,
    )


@app.post("/api/dataset/upload")
def dataset_upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        raise ApiError("Choose a CSV file to upload.")
    if not f.filename.lower().endswith(".csv"):
        raise ApiError("Only .csv files are supported.")
    df = dp.read_csv_bytes(f.read())
    name = secure_filename(f.filename) or "uploaded.csv"
    g.s.set_dataset(df, name, "upload")
    g.s.log("Upload", f"Loaded {name} ({df.shape[0]} rows x {df.shape[1]} columns)")
    return ok(message=f"Loaded {name}: {df.shape[0]:,} rows x {df.shape[1]} columns.")


@app.post("/api/dataset/use-default")
def dataset_use_default():
    g.s.use_default()
    g.s.log("Default dataset", "Loaded the student performance dataset")
    return ok(message="Default student performance dataset loaded.")


@app.post("/api/dataset/reset")
def dataset_reset():
    before = dp.snapshot(g.s.df)
    g.s.reset()
    return ok(message="Dataset reset to its original state.", before=before, after=dp.snapshot(g.s.df))


# --------------------------------------------------------------------------
# Dashboard
# --------------------------------------------------------------------------
@app.get("/api/dashboard")
def dashboard():
    df = g.s.df
    d = analysis.dashboard(df)
    return ok(**d, charts=viz.dashboard_charts(df), dataset=g.s.source_name)


# --------------------------------------------------------------------------
# Dataset Explorer
# --------------------------------------------------------------------------
@app.get("/api/dataset/table")
def dataset_table():
    a = request.args
    try:
        page, size = int(a.get("page", 1)), int(a.get("page_size", 15))
    except ValueError:
        raise ApiError("page and page_size must be numbers.")
    return ok(**dp.table_page(source_df(), page, size, a.get("search", ""), a.get("sort_by") or None,
                              a.get("sort_dir", "asc")))


@app.post("/api/dataset/view")
def dataset_view():
    d = body()
    seed = d.get("seed")
    return ok(**dp.quick_view(g.s.df, d.get("kind", "head"), int_arg(d, "n", 5, 1, 100),
                              int(seed) if str(seed or "").lstrip("-").isdigit() else None))


@app.get("/api/dataset/overview")
def dataset_overview():
    return ok(**dp.dataset_overview(g.s.df))


@app.post("/api/dataset/select")
def dataset_select():
    d = body()
    return ok(**dp.select_rows_columns(g.s.df, d.get("columns"), int_arg(d, "start", 0, 0),
                                       int_arg(d, "end", 5, 0), d.get("method", "iloc")))


@app.get("/api/column/values")
def column_values():
    col = request.args.get("column", "")
    df = g.s.df
    if col not in df.columns:
        raise ApiError("Column not found.")
    vals = df[col].dropna().astype(str).value_counts().head(40).index.tolist() if not dp.is_numeric(df[col]) else []
    return ok(values=vals, numeric=dp.is_numeric(df[col]))


# --------------------------------------------------------------------------
# Data Cleaning Studio
# --------------------------------------------------------------------------
@app.get("/api/clean/missing")
def clean_missing():
    return ok(**dp.missing_report(g.s.df))


@app.get("/api/clean/duplicates")
def clean_duplicates():
    return ok(**dp.duplicate_report(g.s.df))


def _summarize(details, singular):
    filled = sum(x.get("filled", 0) for x in details)
    cols = [x["column"] for x in details if "column" in x]
    if not details or (filled == 0 and not any("dropped_rows" in x for x in details)):
        return f"Nothing to change: no missing values found for {singular}."
    return f"Filled {filled} missing value(s) in {len(cols)} column(s): {', '.join(cols)}."


@app.post("/api/clean/<action>")
def clean_action(action):
    d = body()
    df = g.s.df
    cols = d.get("columns") or None
    if action == "fill-median":
        out, details, code = dp.fill_median(df, cols)
        msg = _summarize(details, "numeric columns")
    elif action == "fill-mode":
        out, details, code = dp.fill_mode(df, cols)
        msg = _summarize(details, "text columns")
    elif action == "drop-missing":
        out, details, code = dp.drop_missing(df, cols)
        n = details[0]["dropped_rows"]
        msg = f"Dropped {n} row(s) that had missing values." if n else "Nothing to drop: no rows have missing values."
    elif action == "remove-duplicates":
        out, details, code = dp.remove_duplicates(df)
        n = details[0]["dropped_rows"]
        msg = f"Removed {n} duplicate row(s)." if n else "Nothing to remove: no duplicate rows found."
    elif action == "notebook-pipeline":
        out, details, code = dp.notebook_cleaning_pipeline(df)
        filled = sum(x.get("filled", 0) for x in details)
        dropped = details[-1]["dropped_rows"]
        msg = f"Notebook cleaning pipeline finished: filled {filled} missing value(s) and removed {dropped} duplicate row(s)."
    else:
        raise ApiError("Unknown cleaning action.", 404)
    return mutation_result(df, out, "Cleaning", msg, code, details=details)


# --------------------------------------------------------------------------
# Data Filtering
# --------------------------------------------------------------------------
@app.post("/api/filter/apply")
def filter_apply():
    d = body()
    f = {"column": d.get("column"), "op": d.get("op"), "value": d.get("value")}
    if f["op"] in ("isnull", "notnull"):
        f["value"] = None
    dp.build_mask(g.s.filtered() if g.s.filters else g.s.df, f["column"], f["op"], f["value"])  # validate first
    g.s.filters.append(f)
    n = len(g.s.filtered())
    g.s.log("Filter", dp.filter_code(f))
    return ok(message=f"Filter applied: {n} of {len(g.s.df)} rows match.", matched=n, total=len(g.s.df),
              filters=g.s.filters, code=" then ".join(dp.filter_code(x) for x in g.s.filters))


@app.post("/api/filter/remove")
def filter_remove():
    i = int_arg(body(), "index", -1)
    if not 0 <= i < len(g.s.filters):
        raise ApiError("That filter no longer exists.")
    g.s.filters.pop(i)
    n = len(g.s.filtered()) if g.s.filters else len(g.s.df)
    return ok(message="Filter removed.", matched=n, total=len(g.s.df), filters=g.s.filters,
              code=" then ".join(dp.filter_code(x) for x in g.s.filters))


@app.post("/api/filter/reset")
def filter_reset():
    g.s.filters = []
    return ok(message="All filters cleared.", matched=len(g.s.df), total=len(g.s.df), filters=[])


# --------------------------------------------------------------------------
# Statistical Analysis + GroupBy
# --------------------------------------------------------------------------
@app.post("/api/stats")
def stats():
    d = body()
    payload, export_df = analysis.run_stat(source_df(d), d.get("operation"), d.get("columns") or [])
    g.s.last_analysis = (payload["title"], export_df)
    return ok(**payload)


@app.post("/api/groupby")
def groupby():
    d = body()
    payload, export_df = analysis.run_groupby(source_df(d), d.get("by"), d.get("values"), d.get("aggs"),
                                              d.get("sort_by") or None, d.get("direction", "desc") != "asc")
    g.s.last_analysis = (payload["title"], export_df)
    return ok(**payload)


@app.post("/api/groupby/notebook-preset")
def groupby_preset():
    payload, export_df = analysis.notebook_department_summary(source_df(body()))
    g.s.last_analysis = (payload["title"], export_df)
    return ok(**payload)


@app.post("/api/crosstab")
def crosstab():
    d = body()
    payload, export_df = analysis.run_crosstab(source_df(d), d.get("index"), d.get("columns"),
                                               d.get("normalize"), d.get("margins"))
    g.s.last_analysis = (payload["title"], export_df)
    return ok(**payload)


@app.post("/api/pivot")
def pivot():
    d = body()
    payload, export_df = analysis.run_pivot(source_df(d), d.get("values"), d.get("index"),
                                            d.get("columns") or None, d.get("aggfunc", "mean"))
    g.s.last_analysis = (payload["title"], export_df)
    return ok(**payload)


# --------------------------------------------------------------------------
# Visualization Studio
# --------------------------------------------------------------------------
@app.post("/api/chart")
def chart():
    d = body()
    result = viz.build_chart(source_df(d), d)
    return ok(**result)


# --------------------------------------------------------------------------
# Data Transformation
# --------------------------------------------------------------------------
@app.post("/api/transform/<action>")
def transform(action):
    d = body()
    df = g.s.df
    extra = {}
    if action == "rename":
        out, code = dp.transform_rename(df, {d.get("column"): d.get("new_name")} if d.get("column") else {})
        detail = f"Renamed column '{d.get('column')}' to '{str(d.get('new_name')).strip()}'."
    elif action == "drop":
        out, code = dp.transform_drop(df, d.get("kind"), d.get("columns"), d.get("rows", ""))
        detail = (f"Dropped {df.shape[1] - out.shape[1]} column(s)." if d.get("kind") == "columns"
                  else f"Dropped {df.shape[0] - out.shape[0]} row(s).")
    elif action == "replace":
        out, code, hits = dp.transform_replace(df, d.get("column"), d.get("old"), d.get("new"), bool(d.get("to_missing")))
        detail = f"Replaced {hits} value(s) in '{d.get('column')}'."
    elif action == "map":
        out, code, target = dp.transform_map(df, d.get("column"), d.get("pairs"), d.get("new_column"),
                                             bool(d.get("keep_unmapped", True)))
        detail = f"Mapped values of '{d.get('column')}' into column '{target}'."
    elif action == "apply":
        out, code, target = dp.transform_apply(df, d.get("column"), d.get("function"), d.get("new_column"))
        detail = f"Applied the function to '{d.get('column')}' and stored the result in '{target}'."
    elif action == "astype":
        out, code = dp.transform_astype(df, d.get("column"), d.get("dtype"))
        detail = f"Converted '{d.get('column')}' to {d.get('dtype')}."
    elif action == "sort":
        out, code = dp.transform_sort(df, d.get("by"), d.get("direction", "asc") != "desc", d.get("na_position", "last"))
        detail = f"Sorted rows by {', '.join(d.get('by') or [])}."
    elif action == "reset-index":
        out, code = dp.transform_reset_index(df, bool(d.get("drop", True)))
        detail = "Index reset to 0, 1, 2, ..."
    elif action == "notebook-features":
        out, steps, warnings = dp.notebook_feature_engineering(df)
        code = "# notebook sections 10-11\n" + "\n".join(steps)
        detail = "Notebook feature engineering applied: " + "; ".join(steps) + "."
        extra["warnings"] = warnings
    else:
        raise ApiError("Unknown transformation.", 404)
    return mutation_result(df, out, "Transform", detail, code, **extra)


# --------------------------------------------------------------------------
# Data Combining (demonstrations - they do not change the working dataset)
# --------------------------------------------------------------------------
@app.post("/api/combine/concat")
def combine_concat():
    d = body()
    n = len(g.s.df)
    axis = int_arg(d, "axis", 0, 0, 1)
    return ok(**dp.combine_concat(g.s.df, axis, int_arg(d, "a_start", 0, 0), int_arg(d, "a_end", min(5, n), 0),
                                  int_arg(d, "b_start", min(5, n), 0), int_arg(d, "b_end", min(10, n), 0),
                                  bool(d.get("ignore_index", True)), d.get("cols_a"), d.get("cols_b")))


@app.post("/api/combine/merge")
def combine_merge():
    d = body()
    rr = d.get("right_rows")
    return ok(**dp.combine_merge(g.s.df, d.get("key"), d.get("how", "left"), d.get("right_kind", "summary"),
                                 d.get("value_col") or None, int(rr) if str(rr or "").isdigit() else None))


# --------------------------------------------------------------------------
# Export Center
# --------------------------------------------------------------------------
def csv_response(df, label):
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    return Response(df.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="student_analytics_{label}_{stamp}.csv"'})


@app.get("/api/export/status")
def export_status():
    s = g.s
    try:
        filt = s.filtered() if s.filters else None
    except ApiError:
        filt = None
    return ok(
        cleaned={"rows": len(s.df), "columns": s.df.shape[1], "available": True},
        filtered={"rows": None if filt is None else len(filt), "columns": s.df.shape[1],
                  "available": filt is not None, "filters": [dp.filter_code(f) for f in s.filters]},
        analysis={"available": s.last_analysis is not None,
                  "title": s.last_analysis[0] if s.last_analysis else None,
                  "rows": len(s.last_analysis[1]) if s.last_analysis else None,
                  "columns": s.last_analysis[1].shape[1] if s.last_analysis else None},
        original={"rows": len(s.original), "columns": s.original.shape[1], "available": True},
    )


@app.get("/api/export/<kind>.csv")
def export_csv(kind):
    s = g.s
    if kind == "cleaned":
        return csv_response(s.df, "cleaned")
    if kind == "original":
        return csv_response(s.original, "original")
    if kind == "filtered":
        if not s.filters:
            raise ApiError("No filter is active. Apply a filter first.", 409)
        return csv_response(s.filtered(), "filtered")
    if kind == "analysis":
        if s.last_analysis is None:
            raise ApiError("No analysis results yet. Run a statistic, group-by, crosstab or pivot first.", 409)
        return csv_response(s.last_analysis[1], "analysis")
    raise ApiError("Unknown export.", 404)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1" if not os.environ.get("RENDER") else "0.0.0.0", port=port, debug=False)
