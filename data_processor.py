"""
data_processor.py
=================
Everything that LOADS, STORES and CHANGES the dataset lives here.

The Pandas logic is taken from the original notebook
(Student_Performance_Pandas_Project.ipynb) and wrapped in reusable functions:

    notebook section                 -> function in this file
    ------------------------------------------------------------------
    3/4  head, tail, sample, info    -> dataset_overview(), quick_view()
    5    loc / iloc selection         -> select_rows_columns()
    6    filtering                    -> build_mask(), apply_filters()
    8/9  missing values + cleaning    -> fill_median(), fill_mode(),
                                         drop_missing(), remove_duplicates(),
                                         notebook_cleaning_pipeline()
    10   astype, Total/Average marks  -> notebook_feature_engineering()
    11   map / replace / apply        -> transform_map(), transform_replace(),
                                         transform_apply(), performance_category()
    15   rename / drop                -> transform_rename(), transform_drop()
    16   concat / merge               -> combine_concat(), combine_merge()

Each user gets their own DatasetSession (see SessionStore at the bottom), so
one person's cleaning or upload can never change another person's data.
"""

from __future__ import annotations

import io
import math
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "data" / "student_performance_dataset.csv"
DEFAULT_NAME = "student_performance_dataset.csv"

MAX_UPLOAD_ROWS = 50_000
MAX_UPLOAD_COLUMNS = 100
MARK_COLS = ["Assignment_Score", "Midterm_Marks", "Final_Marks"]  # from the notebook


# --------------------------------------------------------------------------
# Errors + JSON-safe conversion
# --------------------------------------------------------------------------
class ApiError(Exception):
    """An error whose message is safe to show to the user."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def py(v, decimals: int | None = None):
    """Convert numpy / pandas values to plain JSON-safe Python.
    NaN, NaT, NA and infinity all become None (JSON null)."""
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, decimals) if decimals is not None else f
    if isinstance(v, str):
        return v
    if isinstance(v, (pd.Timestamp, datetime)):
        return str(v)
    if isinstance(v, np.ndarray):
        return [py(x, decimals) for x in v.tolist()]
    if isinstance(v, (list, tuple, set)):
        return [py(x, decimals) for x in v]
    if isinstance(v, dict):
        return {str(k): py(x, decimals) for k, x in v.items()}
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def _flat(c) -> str:
    return " · ".join(str(x) for x in c) if isinstance(c, tuple) else str(c)


def frame_to_table(df: pd.DataFrame, include_index: bool = False, decimals: int | None = None,
                   max_rows: int | None = None) -> dict:
    """DataFrame -> {columns, rows, row_count, truncated} that the browser can draw."""
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
        include_index = False
    total = len(df)
    truncated = False
    if max_rows is not None and total > max_rows:
        df = df.head(max_rows)
        truncated = True
    columns = [_flat(c) for c in df.columns]
    if include_index:
        columns = [str(df.index.name) if df.index.name is not None else "index"] + columns
    rows = [[py(v, decimals) for v in r] for r in df.itertuples(index=include_index, name=None)]
    return {"columns": columns, "rows": rows, "row_count": total, "truncated": truncated}


# --------------------------------------------------------------------------
# Column-type helpers (work on pandas 2.x AND 3.x, where text is "str" not "object")
# --------------------------------------------------------------------------
def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if is_numeric(df[c])]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not is_numeric(df[c])]


def find_col(df: pd.DataFrame, name: str) -> str | None:
    """Case-insensitive column lookup (returns the real column name or None)."""
    lower = {str(c).lower(): c for c in df.columns}
    return lower.get(name.lower())


def need_columns(df: pd.DataFrame, names, what: str = "column") -> list[str]:
    if isinstance(names, str):
        names = [names]
    names = list(names or [])
    if not names:
        raise ApiError(f"Select at least one {what}.")
    missing = [n for n in names if n not in df.columns]
    if missing:
        raise ApiError(f"Column not found: {', '.join(map(str, missing))}.")
    return names


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_default() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_CSV)


def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Validate and parse an uploaded CSV (kept in memory; never saved to disk)."""
    if not raw or not raw.strip():
        raise ApiError("The uploaded file is empty.")
    if b"\x00" in raw[:4096]:
        raise ApiError("This does not look like a text CSV file.")
    df = None
    last_error = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
            if df.shape[1] == 1:  # maybe ';' or tab separated
                df2 = pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=None, engine="python")
                if df2.shape[1] > 1:
                    df = df2
            break
        except UnicodeDecodeError as e:
            last_error = e
        except pd.errors.EmptyDataError:
            raise ApiError("The CSV has no columns or rows.")
        except (pd.errors.ParserError, ValueError) as e:
            raise ApiError(f"Could not read the CSV: {str(e)[:160]}")
    if df is None:
        raise ApiError(f"Could not decode the file as text: {last_error}")
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ApiError("The CSV has no data rows.")
    if df.shape[0] > MAX_UPLOAD_ROWS:
        raise ApiError(f"Too many rows ({df.shape[0]:,}). The limit is {MAX_UPLOAD_ROWS:,}.", 413)
    if df.shape[1] > MAX_UPLOAD_COLUMNS:
        raise ApiError(f"Too many columns ({df.shape[1]}). The limit is {MAX_UPLOAD_COLUMNS}.", 413)
    df.columns = [str(c).strip() or f"column_{i}" for i, c in enumerate(df.columns)]
    if df.columns.duplicated().any():
        raise ApiError("The CSV has duplicate column names. Please make column names unique.")
    return df


# --------------------------------------------------------------------------
# Snapshots (used for the before / after panels)
# --------------------------------------------------------------------------
def snapshot(df: pd.DataFrame) -> dict:
    miss = df.isna().sum()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_total": int(miss.sum()),
        "missing_by_column": {str(k): int(v) for k, v in miss.items() if v > 0},
        "duplicates": int(df.duplicated().sum()),
    }


def column_summary(df: pd.DataFrame) -> dict:
    rows = []
    for c in df.columns:
        s = df[c]
        rows.append([str(c), str(s.dtype), "numeric" if is_numeric(s) else "text",
                     int(s.notna().sum()), int(s.isna().sum()), int(s.nunique())])
    return {"columns": ["Column", "Data type", "Kind", "Non-null", "Missing", "Unique"], "rows": rows,
            "row_count": len(rows), "truncated": False}


# --------------------------------------------------------------------------
# Dataset Explorer (notebook sections 3, 4, 5)
# --------------------------------------------------------------------------
def table_page(df: pd.DataFrame, page: int = 1, page_size: int = 15, search: str = "",
               sort_by: str | None = None, sort_dir: str = "asc") -> dict:
    """Server-side search + sort + pagination (all done with Pandas)."""
    total = len(df)
    view = df
    search = (search or "").strip()
    if search:
        text = view.astype(str)
        mask = pd.Series(False, index=view.index)
        for c in text.columns:
            mask |= text[c].str.contains(search, case=False, regex=False, na=False) & view[c].notna()
        view = view[mask]
    if sort_by:
        ascending = sort_dir != "desc"
        if sort_by == "__index__":
            view = view.sort_index(ascending=ascending)
        elif sort_by in view.columns:
            view = view.sort_values(sort_by, ascending=ascending, na_position="last", kind="mergesort")
        else:
            raise ApiError(f"Cannot sort by unknown column '{sort_by}'.")
    matched = len(view)
    page_size = max(5, min(int(page_size), 200))
    pages = max(1, math.ceil(matched / page_size))
    page = max(1, min(int(page), pages))
    chunk = view.iloc[(page - 1) * page_size: page * page_size]
    t = frame_to_table(chunk, include_index=False)
    return {
        "columns": t["columns"], "rows": t["rows"],
        "index": [py(i) for i in chunk.index.tolist()],
        "dtypes": {str(c): ("numeric" if is_numeric(df[c]) else "text") for c in df.columns},
        "total": total, "matched": matched, "page": page, "pages": pages, "page_size": page_size,
    }


def quick_view(df: pd.DataFrame, kind: str, n: int = 5, seed: int | None = None) -> dict:
    n = max(1, min(int(n), 100))
    if kind == "head":
        out, code = df.head(n), f"df.head({n})"
    elif kind == "tail":
        out, code = df.tail(n), f"df.tail({n})"
    elif kind == "sample":
        n = min(n, len(df))
        out, code = df.sample(n, random_state=seed), f"df.sample({n}, random_state={seed})"
    else:
        raise ApiError("Unknown view type.")
    t = frame_to_table(out, include_index=True)
    t["columns"][0] = "index"
    return {"table": t, "code": code}


def dataset_overview(df: pd.DataFrame) -> dict:
    buf = io.StringIO()
    df.info(buf=buf)
    try:
        desc_num = frame_to_table(df.describe(), include_index=True, decimals=2)
        desc_num["columns"][0] = "stat"
    except ValueError:
        desc_num = None
    try:
        desc_all = frame_to_table(df.describe(include="all"), include_index=True, decimals=2)
        desc_all["columns"][0] = "stat"
    except ValueError:
        desc_all = None
    return {
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
        "column_summary": column_summary(df),
        "info_text": buf.getvalue(),
        "describe_numeric": desc_num,
        "describe_all": desc_all,
        "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024, 1),
    }


def select_rows_columns(df: pd.DataFrame, columns: list[str], start: int, end: int, method: str) -> dict:
    """Notebook section 5: select with loc (labels, end inclusive) or iloc (positions, end exclusive)."""
    columns = need_columns(df, columns)
    if method == "iloc":
        positions = [df.columns.get_loc(c) for c in columns]
        out = df.iloc[start:end, positions]
        code = f"df.iloc[{start}:{end}, {positions}]"
        note = (f"iloc selects by position. Rows {start} to {end - 1} (end is excluded) "
                f"and {len(columns)} column(s).")
    elif method == "loc":
        out = df.loc[start:end, columns]
        code = f"df.loc[{start}:{end}, {columns}]"
        note = (f"loc selects by label. Index labels {start} to {end} (end is included) "
                f"and {len(columns)} column(s).")
    else:
        raise ApiError("Method must be loc or iloc.")
    t = frame_to_table(out, include_index=True, max_rows=200)
    t["columns"][0] = "index"
    return {"table": t, "code": code, "note": note}


# --------------------------------------------------------------------------
# Data cleaning (notebook sections 8 and 9)
# --------------------------------------------------------------------------
def missing_report(df: pd.DataFrame) -> dict:
    counts = df.isna().sum()
    pct = (counts / max(len(df), 1) * 100).round(2)
    rows = [[str(c), int(counts[c]), float(pct[c])] for c in df.columns]
    rows_with_missing = df[df.isna().any(axis=1)]
    return {
        "total_missing": int(counts.sum()),
        "rows_with_missing_count": int(len(rows_with_missing)),
        "counts": {"columns": ["Column", "Missing values", "Missing %"], "rows": rows,
                   "row_count": len(rows), "truncated": False},
        "rows_with_missing": frame_to_table(rows_with_missing, include_index=True, max_rows=100),
    }


def duplicate_report(df: pd.DataFrame) -> dict:
    mask_all = df.duplicated(keep=False)
    dup_extra = int(df.duplicated().sum())
    t = frame_to_table(df[mask_all], include_index=True, max_rows=100)
    t["columns"][0] = "index"
    return {"duplicate_rows": dup_extra, "rows_involved": int(mask_all.sum()), "table": t}


def _scope_columns(df, columns, want_numeric: bool):
    pool = numeric_columns(df) if want_numeric else categorical_columns(df)
    if columns:
        need_columns(df, columns)
        pool = [c for c in pool if c in columns]
    return pool


def fill_median(df: pd.DataFrame, columns=None):
    out = df.copy()
    details = []
    for c in _scope_columns(out, columns, True):
        n = int(out[c].isna().sum())
        if n:
            med = out[c].median()
            if pd.isna(med):
                continue
            out[c] = out[c].fillna(med)
            details.append({"column": c, "filled": n, "value": py(med)})
    code = "for col in numeric_cols:\n    df[col] = df[col].fillna(df[col].median())"
    return out, details, code


def fill_mode(df: pd.DataFrame, columns=None):
    out = df.copy()
    details = []
    for c in _scope_columns(out, columns, False):
        n = int(out[c].isna().sum())
        if n:
            mode = out[c].mode()
            if mode.empty:
                continue
            out[c] = out[c].fillna(mode.iloc[0])
            details.append({"column": c, "filled": n, "value": py(mode.iloc[0])})
    code = "for col in categorical_cols:\n    df[col] = df[col].fillna(df[col].mode()[0])"
    return out, details, code


def drop_missing(df: pd.DataFrame, columns=None):
    if columns:
        need_columns(df, columns)
    out = df.dropna(subset=columns or None)
    code = f"df.dropna(subset={columns})" if columns else "df.dropna()"
    return out, [{"dropped_rows": int(len(df) - len(out))}], code


def remove_duplicates(df: pd.DataFrame):
    out = df.drop_duplicates()
    return out, [{"dropped_rows": int(len(df) - len(out))}], "df.drop_duplicates()"


def notebook_cleaning_pipeline(df: pd.DataFrame):
    """Exactly the notebook's section 9: median -> mode -> drop duplicates."""
    out, d1, _ = fill_median(df)
    out, d2, _ = fill_mode(out)
    before = len(out)
    out = out.drop_duplicates()
    details = d1 + d2 + [{"dropped_rows": before - len(out)}]
    code = ("# notebook section 9\nfill numeric NaN with median\nfill text NaN with mode\n"
            "df = df.drop_duplicates()")
    return out, details, code


# --------------------------------------------------------------------------
# Filtering (notebook section 6)
# --------------------------------------------------------------------------
OPERATORS = {
    "eq": "equals", "ne": "not equal to", "contains": "contains",
    "gt": "greater than", "lt": "less than", "gte": "greater than or equal to",
    "lte": "less than or equal to", "in": "is one of (comma separated)",
    "isnull": "is missing", "notnull": "is not missing",
}


def build_mask(df: pd.DataFrame, column: str, op: str, value) -> pd.Series:
    if column not in df.columns:
        raise ApiError(f"Column not found: {column}.")
    if op not in OPERATORS:
        raise ApiError("Unknown filter condition.")
    s = df[column]
    if op == "isnull":
        return s.isna()
    if op == "notnull":
        return s.notna()
    value = "" if value is None else str(value).strip()
    if value == "":
        raise ApiError("Enter a filter value.")
    numeric = is_numeric(s)

    if op in ("gt", "lt", "gte", "lte"):
        if not numeric:
            raise ApiError(f"'{OPERATORS[op]}' only works on numeric columns, and {column} is text. "
                           "Use equals, contains or is one of instead.")
        try:
            v = float(value)
        except ValueError:
            raise ApiError(f"'{value}' is not a number, but {column} is numeric.")
        return {"gt": s > v, "lt": s < v, "gte": s >= v, "lte": s <= v}[op]

    if op in ("eq", "ne"):
        if numeric:
            try:
                m = s == float(value)
            except ValueError:
                raise ApiError(f"'{value}' is not a number, but {column} is numeric.")
        else:
            m = s.astype(str).str.strip().str.lower().eq(value.lower()) & s.notna()
        return m if op == "eq" else ~m

    if op == "in":
        items = [x.strip() for x in value.split(",") if x.strip()]
        if not items:
            raise ApiError("Enter one or more values separated by commas.")
        if numeric:
            try:
                nums = [float(x) for x in items]
            except ValueError:
                raise ApiError(f"All values must be numbers because {column} is numeric.")
            return s.isin(nums)
        lowered = {x.lower() for x in items}
        return s.astype(str).str.strip().str.lower().isin(lowered) & s.notna()

    # contains
    return s.astype(str).str.contains(value, case=False, regex=False, na=False) & s.notna()


def apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    out = df
    for f in filters:
        out = out[build_mask(out, f["column"], f["op"], f.get("value"))]
    return out


def filter_code(f: dict) -> str:
    c, op, v = f["column"], f["op"], f.get("value")
    sym = {"eq": "==", "ne": "!=", "gt": ">", "lt": "<", "gte": ">=", "lte": "<="}
    if op in sym:
        return f"df[df['{c}'] {sym[op]} {v!r}]"
    if op == "contains":
        return f"df[df['{c}'].str.contains({v!r}, na=False)]"
    if op == "in":
        return f"df[df['{c}'].isin([{v}])]"
    return f"df[df['{c}'].{'isna' if op == 'isnull' else 'notna'}()]"


# --------------------------------------------------------------------------
# Transformations (notebook sections 10, 11, 15)
# --------------------------------------------------------------------------
def performance_category(mark):
    """Notebook section 11 - unchanged logic."""
    if mark >= 80:
        return "Excellent"
    elif mark >= 65:
        return "Good"
    elif mark >= 50:
        return "Average"
    return "Needs Improvement"


def _na_safe(fn):
    return lambda x: fn(x) if pd.notna(x) else x


# name -> (label, which columns, factory(series) -> function, code shown to the user)
APPLY_FUNCTIONS = {
    "upper": ("UPPERCASE text", "text", lambda s: _na_safe(lambda x: str(x).upper()), "lambda x: str(x).upper()"),
    "lower": ("lowercase text", "text", lambda s: _na_safe(lambda x: str(x).lower()), "lambda x: str(x).lower()"),
    "title": ("Title Case text", "text", lambda s: _na_safe(lambda x: str(x).title()), "lambda x: str(x).title()"),
    "strip": ("Trim spaces", "text", lambda s: _na_safe(lambda x: str(x).strip()), "lambda x: str(x).strip()"),
    "length": ("Text length", "text", lambda s: _na_safe(lambda x: len(str(x))), "lambda x: len(str(x))"),
    "round": ("Round to whole number", "numeric", lambda s: _na_safe(lambda x: round(x)), "lambda x: round(x)"),
    "abs": ("Absolute value", "numeric", lambda s: _na_safe(abs), "abs"),
    "square": ("Square", "numeric", lambda s: _na_safe(lambda x: x ** 2), "lambda x: x ** 2"),
    "log1p": ("Log (1 + x)", "numeric", lambda s: _na_safe(lambda x: float(np.log1p(x))), "np.log1p"),
    "minmax": ("Scale to 0-1 (min-max)", "numeric",
               lambda s: _na_safe(lambda x, lo=s.min(), hi=s.max(): (x - lo) / (hi - lo) if hi != lo else 0.0),
               "lambda x: (x - min) / (max - min)"),
    "zscore": ("Z-score", "numeric",
               lambda s: _na_safe(lambda x, m=s.mean(), sd=s.std(): (x - m) / sd if sd else 0.0),
               "lambda x: (x - mean) / std"),
    "performance_category": ("Performance category (notebook)", "numeric",
                             lambda s: _na_safe(performance_category),
                             "performance_category  # >=80 Excellent, >=65 Good, >=50 Average"),
}


def apply_function_catalog() -> list[dict]:
    return [{"key": k, "label": v[0], "kind": v[1]} for k, v in APPLY_FUNCTIONS.items()]


def _target(df: pd.DataFrame, column: str, new_column: str | None) -> str:
    """Where the result goes: a new column, or (when blank) the same column."""
    new_column = (new_column or "").strip()
    if not new_column or new_column == column:
        return column
    if new_column in df.columns:
        raise ApiError(f"A column named '{new_column}' already exists. Pick another name, "
                       "or leave the box empty to overwrite the selected column.")
    return new_column


def _coerce_like(series: pd.Series, text: str):
    """Turn the typed text into the same kind of value as the column holds."""
    if is_numeric(series):
        try:
            f = float(text)
        except ValueError:
            raise ApiError(f"'{text}' is not a number, but this column is numeric.")
        return int(f) if f.is_integer() and pd.api.types.is_integer_dtype(series) else f
    return text


def transform_rename(df, mapping: dict):
    if not mapping:
        raise ApiError("Choose a column and enter its new name.")
    need_columns(df, list(mapping.keys()))
    new_names = {k: str(v).strip() for k, v in mapping.items()}
    if any(not v for v in new_names.values()):
        raise ApiError("The new column name cannot be empty.")
    final = [new_names.get(c, c) for c in df.columns]
    if len(set(final)) != len(final):
        raise ApiError("That would create two columns with the same name.")
    return df.rename(columns=new_names), f"df.rename(columns={new_names})"


def parse_index_labels(text: str, index: pd.Index) -> list:
    labels = []
    for token in (text or "").replace(" ", "").split(","):
        if not token:
            continue
        try:
            if "-" in token[1:]:
                a, b = token.split("-", 1)
                labels.extend(range(int(a), int(b) + 1))
            else:
                labels.append(int(token))
        except ValueError:
            raise ApiError(f"'{token}' is not a valid row index. Use numbers like 0, 3, 7-9.")
    found = [x for x in labels if x in index]
    if not found:
        raise ApiError("None of those row indexes exist in the current dataset.")
    return found


def transform_drop(df, kind: str, columns=None, rows_text: str = ""):
    if kind == "columns":
        cols = need_columns(df, columns, "column to drop")
        if len(cols) >= df.shape[1]:
            raise ApiError("You cannot drop every column.")
        return df.drop(columns=cols), f"df.drop(columns={cols})"
    if kind == "rows":
        labels = parse_index_labels(rows_text, df.index)
        return df.drop(index=labels), f"df.drop(index={labels})"
    raise ApiError("Choose whether to drop columns or rows.")


def transform_replace(df, column, old, new, to_missing=False):
    need_columns(df, column)
    s = df[column]
    old = "" if old is None else str(old).strip()
    if old == "":
        raise ApiError("Enter the value to replace.")
    old_v = _coerce_like(s, old)
    if to_missing:
        new_v = np.nan
    else:
        if new is None or str(new).strip() == "":
            raise ApiError("Enter the replacement value, or tick 'replace with missing'.")
        new_v = _coerce_like(s, str(new).strip())
    hits = int((s == old_v).sum())
    if hits == 0:
        raise ApiError(f"The value {old!r} was not found in {column}.")
    out = df.copy()
    out[column] = s.replace({old_v: new_v})
    return out, f"df['{column}'].replace({{{old_v!r}: {new_v!r}}})", hits


def transform_map(df, column, pairs: list[dict], new_column=None, keep_unmapped=True):
    need_columns(df, column)
    s = df[column]
    mapping = {}
    for p in pairs or []:
        k = str(p.get("from", "")).strip()
        if k == "":
            continue
        mapping[_coerce_like(s, k)] = str(p.get("to", "")).strip()
    if not mapping:
        raise ApiError("Add at least one 'from -> to' pair.")
    target = _target(df, column, new_column)
    out = df.copy()
    if keep_unmapped:
        out[target] = s.map(lambda v: mapping.get(v, v) if pd.notna(v) else v)
    else:
        out[target] = s.map(mapping)
    return out, f"df['{target}'] = df['{column}'].map({mapping!r})", target


def transform_apply(df, column, func_key, new_column=None):
    need_columns(df, column)
    if func_key not in APPLY_FUNCTIONS:
        raise ApiError("Choose a function.")
    label, kind, factory, code = APPLY_FUNCTIONS[func_key]
    s = df[column]
    if kind == "numeric" and not is_numeric(s):
        raise ApiError(f"'{label}' needs a numeric column, and {column} is text.")
    target = _target(df, column, new_column)
    out = df.copy()
    out[target] = s.apply(factory(s))
    return out, f"df['{target}'] = df['{column}'].apply({code})", target


DTYPES = {"int": "int", "float": "float", "str": "str", "category": "category", "Int64": "Int64"}


def transform_astype(df, column, dtype):
    need_columns(df, column)
    if dtype not in DTYPES:
        raise ApiError("Choose a target data type.")
    out = df.copy()
    try:
        out[column] = df[column].astype(DTYPES[dtype])
    except (ValueError, TypeError) as e:
        hint = ""
        if df[column].isna().any() and dtype == "int":
            hint = " This column has missing values - fill or drop them first, or use Int64."
        raise ApiError(f"Cannot convert {column} to {dtype}: {str(e)[:120]}.{hint}")
    return out, f"df['{column}'] = df['{column}'].astype('{DTYPES[dtype]}')"


def transform_sort(df, by, ascending=True, na_position="last"):
    by = need_columns(df, by, "column to sort by")
    if na_position not in ("first", "last"):
        na_position = "last"
    out = df.sort_values(by, ascending=ascending, na_position=na_position, kind="mergesort")
    return out, f"df.sort_values({by}, ascending={ascending}, na_position='{na_position}')"


def transform_reset_index(df, drop=True):
    if not drop and "index" in df.columns:
        raise ApiError("A column named 'index' already exists, so the old index cannot be kept as a column.")
    return df.reset_index(drop=drop), f"df.reset_index(drop={drop})"


def notebook_feature_engineering(df: pd.DataFrame):
    """Notebook sections 10 + 11 in one click (only the steps whose columns exist)."""
    out = df.copy()
    steps, warnings = [], []

    for col in ("Age", "Attendance_Percent"):
        real = find_col(out, col)
        if real is None:
            continue
        if out[real].isna().any():
            warnings.append(f"{real} still has missing values, so it was not converted to int. Clean first.")
        elif out[real].dtype != "int64" and is_numeric(out[real]):
            out[real] = out[real].astype(int)
            steps.append(f"astype(int) on {real}")

    marks = [find_col(out, c) for c in MARK_COLS]
    if all(marks):
        for m in marks:
            if out[m].isna().any():
                warnings.append(f"{m} has missing values; Total_Marks treats them as 0. Clean first for accurate totals.")
        out["Total_Marks"] = out[marks].sum(axis=1)
        out["Average_Marks"] = out[marks].mean(axis=1).round(2)
        steps.append("Total_Marks = sum(Assignment, Midterm, Final)")
        steps.append("Average_Marks = mean(Assignment, Midterm, Final)")
        out["Performance"] = out["Average_Marks"].apply(performance_category)
        steps.append("Performance = apply(performance_category) on Average_Marks")
    else:
        warnings.append("Assignment_Score, Midterm_Marks and Final_Marks were not all found, "
                        "so Total/Average marks and Performance were skipped.")

    ia = find_col(out, "Internet_Access")
    if ia:
        out["Internet_Status"] = out[ia].map({"Yes": "Available", "No": "Not Available"})
        steps.append("Internet_Status = Internet_Access.map(Yes/No)")
    pa = find_col(out, "Passed")
    if pa:
        out["Passed_Label"] = out[pa].replace({"Yes": "Pass", "No": "Fail"})
        steps.append("Passed_Label = Passed.replace(Yes/No)")

    if not steps:
        raise ApiError("This dataset does not have the student columns the notebook steps need.")
    return out, steps, warnings


# --------------------------------------------------------------------------
# Combining (notebook section 16)
# --------------------------------------------------------------------------
def combine_concat(df, axis, a_start, a_end, b_start, b_end, ignore_index, cols_a=None, cols_b=None):
    n = len(df)
    if axis == 0:
        for v in (a_start, a_end, b_start, b_end):
            if v < 0 or v > n:
                raise ApiError(f"Row positions must be between 0 and {n}.")
        if a_end <= a_start or b_end <= b_start:
            raise ApiError("Each part needs at least one row (end must be larger than start).")
        a, b = df.iloc[a_start:a_end], df.iloc[b_start:b_end]
        res = pd.concat([a, b], axis=0, ignore_index=ignore_index)
        code = (f"part_one = df.iloc[{a_start}:{a_end}]\npart_two = df.iloc[{b_start}:{b_end}]\n"
                f"pd.concat([part_one, part_two], ignore_index={ignore_index})")
        explain = (f"concat() stacked the two parts on top of each other (axis=0). "
                   f"Part one has {len(a)} rows and part two has {len(b)} rows, so the result has "
                   f"{len(res)} rows and the same {res.shape[1]} columns. "
                   + ("ignore_index=True renumbered the rows 0, 1, 2, ..."
                      if ignore_index else "ignore_index=False kept each row's original index label."))
    else:
        cols_a = need_columns(df, cols_a, "column for the left part")
        cols_b = need_columns(df, cols_b, "column for the right part")
        if set(cols_a) & set(cols_b):
            raise ApiError("Pick different columns for the left and right parts.")
        res = pd.concat([df[cols_a], df[cols_b]], axis=1)
        code = f"pd.concat([df[{cols_a}], df[{cols_b}]], axis=1)"
        explain = (f"concat() placed the two column groups side by side (axis=1), matching rows by index. "
                   f"Result: {res.shape[0]} rows and {res.shape[1]} columns "
                   f"({len(cols_a)} + {len(cols_b)}).")
    t = frame_to_table(res, include_index=True, max_rows=15)
    t["columns"][0] = "index"
    return {"table": t, "shape": [int(res.shape[0]), int(res.shape[1])], "code": code, "explanation": explain}


def combine_merge(df, key, how, right_kind, value_col=None, right_rows=None):
    if how not in ("left", "right", "inner", "outer"):
        raise ApiError("Join type must be left, right, inner or outer.")
    key = need_columns(df, key, "key column")[0]
    if right_kind == "notebook_lookup":
        # exactly the notebook's department_info table
        right = pd.DataFrame({key: df[key].drop_duplicates().dropna()})
        right["Program_Type"] = "Computing"
        right_code = (f"right = pd.DataFrame({{'{key}': df['{key}'].drop_duplicates(), "
                      f"'Program_Type': ['Computing'] * df['{key}'].nunique()}})")
    elif right_kind == "summary":
        if value_col:
            need_columns(df, value_col)
            if not is_numeric(df[value_col]):
                raise ApiError("The summary value column must be numeric.")
            right = df.groupby(key).agg(Group_Size=(key, "size"), **{f"Avg_{value_col}": (value_col, "mean")})
            right[f"Avg_{value_col}"] = right[f"Avg_{value_col}"].round(2)
            right_code = (f"right = df.groupby('{key}').agg(Group_Size=('{key}', 'size'), "
                          f"Avg_{value_col}=('{value_col}', 'mean')).reset_index()")
        else:
            right = df.groupby(key).agg(Group_Size=(key, "size"))
            right_code = f"right = df.groupby('{key}').agg(Group_Size=('{key}', 'size')).reset_index()"
        right = right.reset_index()
    else:
        raise ApiError("Choose a right-hand table.")
    if right_rows:
        right_rows = max(1, int(right_rows))
        right = right.head(right_rows)
        right_code += f"\nright = right.head({right_rows})"
    merged = df.merge(right, on=key, how=how, indicator=True)
    counts = merged["_merge"].value_counts()
    both = int(counts.get("both", 0))
    left_only = int(counts.get("left_only", 0))
    right_only = int(counts.get("right_only", 0))
    merged = merged.drop(columns="_merge")
    explain = (f"merge() joined the dataset ({len(df)} rows) with the lookup table ({len(right)} rows) on "
               f"'{key}' using how='{how}'. {both} result rows found a match in both tables"
               + (f", {left_only} rows exist only in the dataset (the new columns are empty)" if left_only else "")
               + (f", {right_only} rows exist only in the lookup table" if right_only else "")
               + f". The result has {len(merged)} rows and {merged.shape[1]} columns.")
    tr = frame_to_table(right, include_index=False, max_rows=15)
    tm = frame_to_table(merged, include_index=False, max_rows=15)
    return {"right_table": tr, "table": tm, "shape": [int(merged.shape[0]), int(merged.shape[1])],
            "code": f"{right_code}\ndf.merge(right, on='{key}', how='{how}')", "explanation": explain}


# --------------------------------------------------------------------------
# Per-user session state
# --------------------------------------------------------------------------
class DatasetSession:
    """All of ONE user's data. original is never modified; df is the working copy."""

    def __init__(self):
        self.lock = threading.RLock()
        self.touched = time.time()
        self.notice: str | None = None
        self.use_default()

    def use_default(self):
        self.set_dataset(load_default(), DEFAULT_NAME, "default")

    def set_dataset(self, df: pd.DataFrame, name: str, kind: str):
        self.source_name = name
        self.source_kind = kind
        self.original = df
        self.df = df.copy()
        self.filters: list[dict] = []
        self.last_analysis: tuple[str, pd.DataFrame] | None = None
        self.history: list[dict] = []

    def reset(self):
        self.df = self.original.copy()
        self.filters = []
        self.last_analysis = None
        self.log("Reset", "Working dataset restored to the original")

    def log(self, action: str, detail: str):
        self.history.append({"time": datetime.now().strftime("%H:%M:%S"), "action": action, "detail": detail})
        self.history = self.history[-30:]

    def commit(self, new_df: pd.DataFrame, action: str, detail: str):
        """Replace the working dataset (filters are cleared because they may no longer apply)."""
        self.df = new_df
        self.filters = []
        self.log(action, detail)

    def filtered(self) -> pd.DataFrame:
        return apply_filters(self.df, self.filters)

    def get_df(self, source: str = "working") -> pd.DataFrame:
        if source == "filtered":
            if not self.filters:
                raise ApiError("No filter is active. Apply a filter first, or use the working dataset.", 409)
            return self.filtered()
        return self.df


class SessionStore:
    """In-memory sessions with a size cap and idle timeout (simple, no database)."""

    def __init__(self, max_sessions: int = 200, ttl_seconds: int = 4 * 3600):
        self._sessions: dict[str, DatasetSession] = {}
        self._lock = threading.Lock()
        self.max_sessions = max_sessions
        self.ttl = ttl_seconds

    def get(self, sid: str | None) -> tuple[str, DatasetSession]:
        now = time.time()
        with self._lock:
            for k in [k for k, v in self._sessions.items() if now - v.touched > self.ttl]:
                del self._sessions[k]
            had_cookie = bool(sid)
            s = self._sessions.get(sid) if sid else None
            if s is None:
                if len(self._sessions) >= self.max_sessions:
                    oldest = min(self._sessions, key=lambda k: self._sessions[k].touched)
                    del self._sessions[oldest]
                sid = uuid.uuid4().hex
                s = DatasetSession()
                if had_cookie:
                    s.notice = ("Your previous session expired (the server restarted or was idle), "
                                "so the default dataset was loaded again.")
                self._sessions[sid] = s
            s.touched = now
            return sid, s
