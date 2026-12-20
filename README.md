# Student Analytics Pro

A dark-themed data analytics web app built from your **Student Performance Pandas Project** notebook.
Flask + Pandas/NumPy do all the calculations on the server. The browser (HTML, CSS, JavaScript) shows
the results and draws the charts with Plotly.js.

Your dataset (`data/student_performance_dataset.csv`, 102 rows × 13 columns) loads by default. You can
also upload another CSV (max 5 MB).

## Run it on your computer

You need Python 3.11 or newer.

```bash
cd student_analytics_pro
python -m venv .venv
# Windows:  .venv\Scripts\activate        Mac/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser. The charts need an internet connection the first time
(see `static/js/vendor/README.md` for an offline option).

## Pages

| Page | What you can do |
|---|---|
| Dashboard | 7 live KPIs, key findings and 6 charts, all calculated with Pandas |
| Dataset Explorer | Searchable, sortable, paged table; head / tail / sample; shape, columns, dtypes, `info()`, `describe()`; `loc` / `iloc` selection |
| Cleaning Studio | Detect and fix missing values and duplicates, with before/after numbers, confirmations and a reset |
| Filtering | Column + condition + value; stack filters; notebook presets |
| Transformation | `rename`, `drop`, `replace`, `map`, `apply`, `astype`, `sort_values`, `reset_index`, plus the notebook's feature columns |
| Combining | Working `concat()` and `merge()` demonstrations with plain-language explanations |
| Statistics | `count mean median mode min max sum std var describe value_counts unique nunique` (and `corr`) |
| GroupBy and pivot | `groupby().agg()`, crosstab, pivot table, and the notebook's department summary |
| Visualization Studio | Bar, histogram, pie, scatter, box plot, correlation heatmap |
| Export Center | Download cleaned, filtered, analysis-result and original data as CSV |

## How your notebook became this app

| Notebook section | Where it lives now |
|---|---|
| 3-5 explore, info, loc/iloc | `data_processor.py`: `table_page`, `quick_view`, `dataset_overview`, `select_rows_columns` |
| 6 filtering | `data_processor.py`: `build_mask`, `apply_filters` (+ presets on the Filtering page) |
| 8-9 missing values, cleaning | `data_processor.py`: `fill_median`, `fill_mode`, `drop_missing`, `remove_duplicates`, `notebook_cleaning_pipeline` |
| 10-11 astype, Total/Average marks, map/replace/apply | `data_processor.py`: `notebook_feature_engineering`, `performance_category`, `transform_*` |
| 12-14 stats, groupby, crosstab, pivot | `analysis.py` |
| 15-16 rename/drop, concat/merge | `data_processor.py`: `transform_rename`, `transform_drop`, `combine_concat`, `combine_merge` |
| 17-18 charts, correlation | `visualization.py` |
| 19 final insights | `analysis.py`: `dashboard()` |
| 20 export | `app.py`: `/api/export/<kind>.csv` |

The tests check the app against numbers printed in your notebook (for example average final marks
65.73, Data Science 74.65, Computer Science female/male 52.67 / 67.69 after cleaning).

## Project structure

```
app.py              Flask routes (web requests only)
data_processor.py   loading, cleaning, filtering, transforming, combining, per-user session state
analysis.py         statistics, groupby, crosstab, pivot, dashboard numbers
visualization.py    Plotly chart definitions built with Pandas/NumPy
templates/index.html   the single page of the app
static/css/style.css   dark theme
static/js/core.js      helpers: API calls, toasts, dialogs, tables, charts
static/js/app.js       logic for every page
data/               your dataset
notebook/           your original notebook (kept unchanged)
tests/test_app.py   tests for every route
render.yaml, Procfile, requirements.txt   deployment files
```

## How data is kept safe

- The CSV in `data/` is never modified. Every visitor works on an in-memory copy.
- Each browser gets its own session (a signed cookie), so one person's cleaning or upload never
  affects another person.
- Uploads are validated (.csv only, max 5 MB, max 50,000 rows and 100 columns) and are kept in memory,
  not saved to disk.
- Cell values from uploaded files are escaped before display.
- Sessions live in memory and expire after 4 hours idle or when the server restarts. The app then
  reloads the default dataset and tells you.
- Because of that, run **one** gunicorn worker (already set in `render.yaml` and `Procfile`).

## Run the tests

```bash
pip install pytest
python -m pytest -q
```

## A note on Plotly

Charts are drawn by **Plotly.js** in the browser. The Python side builds the chart definitions
(`{"data": ..., "layout": ...}`, the same format Plotly itself uses) with Pandas and NumPy, so the
Python `plotly` package is not needed.

## Troubleshooting

- *Charts show "could not be loaded"*: the browser could not reach the Plotly CDN. Check your internet
  connection, or use the offline option in `static/js/vendor/README.md`.
- *"Your previous session expired"*: the server restarted. Your changes were reset; the default dataset was reloaded.
- *`pip install` fails*: make sure you are using Python 3.11 or newer.
