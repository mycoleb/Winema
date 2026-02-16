#!/usr/bin/env python3
"""
WinemaOld movie list visualizer (upgraded)

What it does
- Reads your CSV where:
  - col0 = Title
  - col1 = Year or "YEAR, DIRECTOR"
  - col2 = Director (optional; often empty in your file)
- Enriches metadata via APIs (optional):
  1) OMDb (free key) for IMDb/Rotten Tomatoes/Metacritic + BoxOffice, votes, genres, runtime
     - Set OMDB_API_KEY and run with --enrich-omdb
  2) TMDB (free key) for Budget/Revenue (so we can do Budget vs rating)
     - Set TMDB_API_KEY and run with --enrich-tmdb

Outputs
- Saves publication-style PNG charts into ./outputs
- Writes ./outputs/cleaned_films.csv with all parsed/enriched fields
- Caches API lookups locally so reruns are fast

Get free keys
- OMDb:  https://www.omdbapi.com/apikey.aspx
- TMDB:  https://www.themoviedb.org/settings/api

Examples
  python p.py "Old Winema'd - Winema'd.csv"
  $env:OMDB_API_KEY="..."; python p.py "Old Winema'd - Winema'd.csv" --enrich-omdb
  $env:TMDB_API_KEY="..."; python p.py "Old Winema'd - Winema'd.csv" --enrich-tmdb
  $env:OMDB_API_KEY="..."; $env:TMDB_API_KEY="..."; python p.py "Old Winema'd - Winema'd.csv" --enrich-omdb --enrich-tmdb --show

Notes
- OMDb often includes Rotten Tomatoes in the "Ratings" list. If it’s missing for some films,
  the RT chart will just use what’s available.
- Budget comes from TMDB (OMDb does not provide it).
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import requests
except Exception:
    requests = None


# ----------------------------
# Parsing helpers
# ----------------------------

COMMON_IMDB_COLS = [
    "imdb", "imdb_score", "imdb_rating", "imdb rate", "imdb rating",
    "rating", "score", "imdbscore", "imdbrating", "imdb_rating/10"
]

def _clean_str(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()

def _to_year(x) -> Optional[int]:
    if pd.isna(x):
        return None
    s = str(x).strip()
    m = re.search(r"\b(18\d{2}|19\d{2}|20\d{2})\b", s)
    if not m:
        return None
    try:
        y = int(m.group(1))
        if 1800 <= y <= 2100:
            return y
    except ValueError:
        return None
    return None

def _to_float_0_10(x) -> Optional[float]:
    if pd.isna(x):
        return None
    s = str(x).strip().replace(",", ".")
    m = re.search(r"(\d{1,2}(?:\.\d+)?)", s)
    if not m:
        return None
    try:
        v = float(m.group(1))
        if 0.0 <= v <= 10.0:
            return v
    except ValueError:
        return None
    return None

def _to_int(x) -> Optional[int]:
    if pd.isna(x):
        return None
    s = str(x)
    m = re.search(r"(\d[\d,]*)", s)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except Exception:
        return None

def _parse_minutes(runtime: Any) -> Optional[int]:
    # "142 min"
    if pd.isna(runtime):
        return None
    s = str(runtime)
    m = re.search(r"(\d+)\s*min", s, flags=re.I)
    if m:
        return int(m.group(1))
    return _to_int(s)

def _parse_money_usd(x: Any) -> Optional[float]:
    # "$1,234,567" or "N/A"
    if pd.isna(x):
        return None
    s = str(x).strip()
    if not s or s.upper() == "N/A":
        return None
    m = re.search(r"\$\s*([\d,]+)", s)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except Exception:
        return None

def _parse_percent(x: Any) -> Optional[float]:
    # "96%" -> 96.0
    if pd.isna(x):
        return None
    s = str(x).strip()
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", s)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None

def _ensure_requests():
    if requests is None:
        raise SystemExit("This script needs 'requests'. Run: pip install -r requirements.txt")


# ----------------------------
# Load + normalize your CSV
# ----------------------------

def load_films(csv_path: Path) -> pd.DataFrame:
    df_raw = pd.read_csv(csv_path, header=None)
    df_raw = df_raw.dropna(axis=1, how="all")

    # Detect header row; if present, read with headers
    first_row = [str(x).strip().lower() for x in df_raw.iloc[0].tolist()]
    if any(any(k in cell for k in ["title", "year", "director", "imdb", "rating", "score"]) for cell in first_row):
        df = pd.read_csv(csv_path)
    else:
        df = df_raw.copy()
        df.columns = [f"col_{i}" for i in range(df.shape[1])]

    cols = list(df.columns)
    title_col = cols[0]
    year_col = cols[1] if len(cols) >= 2 else None
    director_col = cols[2] if len(cols) >= 3 else None

    out = pd.DataFrame()
    out["title"] = df[title_col].map(_clean_str)

    if year_col is not None:
        year_series = df[year_col]
        director_series = df[director_col] if (director_col is not None and director_col in df.columns) else None

        director_missing = True
        if director_series is not None:
            director_missing = director_series.isna().mean() > 0.80 or (director_series.map(_clean_str) == "").mean() > 0.80

        if director_missing:
            out["year"] = pd.Series(year_series.map(_to_year), dtype="Int64")
            out["director"] = year_series.map(lambda s: _clean_str(s).split(",", 1)[1].strip() if isinstance(s, str) and "," in s else "")
        else:
            out["year"] = pd.Series(year_series.map(_to_year), dtype="Int64")
            out["director"] = director_series.map(_clean_str)
    else:
        out["year"] = pd.Series([None] * len(df), dtype="Int64")
        out["director"] = ""

    # Optional: detect imdb column if the CSV already has it
    imdb_col = None
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for key in COMMON_IMDB_COLS:
        if key in lower_map:
            imdb_col = lower_map[key]
            break
    if imdb_col is not None:
        out["imdb"] = df[imdb_col].map(_to_float_0_10)

    out["title"] = out["title"].replace("", np.nan).fillna("Unknown title")
    out["director"] = out["director"].replace("", np.nan).fillna("Unknown director")
    out = out.drop_duplicates(subset=["title", "year", "director"]).reset_index(drop=True)
    return out


# ----------------------------
# OMDb enrichment (IMDb + RT + BoxOffice + Genre + Runtime)
# ----------------------------

def _omdb_fetch(title: str, year: Optional[int], api_key: str) -> Optional[Dict[str, Any]]:
    _ensure_requests()
    params = {"apikey": api_key, "t": title}
    if year is not None:
        params["y"] = int(year)
    r = requests.get("https://www.omdbapi.com/", params=params, timeout=25)
    r.raise_for_status()
    j = r.json()
    if j.get("Response") != "True":
        return None
    return j

def _extract_rating_from_list(ratings: Any, source_name: str) -> Optional[str]:
    # ratings = [{"Source":"Rotten Tomatoes","Value":"96%"}...]
    if not isinstance(ratings, list):
        return None
    for item in ratings:
        if isinstance(item, dict) and item.get("Source") == source_name:
            return item.get("Value")
    return None

def enrich_omdb(df: pd.DataFrame, cache_path: Path, api_key: str, sleep_s: float = 0.2) -> pd.DataFrame:
    """
    Adds columns:
      - imdb (0-10)
      - imdb_votes (int)
      - rt (0-100) Rotten Tomatoes % (if available)
      - metascore (0-100)
      - boxoffice_usd (float)
      - runtime_min (int)
      - genres (pipe-separated string)
      - rated (MPAA etc)
      - awards (string)
    """
    _ensure_requests()

    if cache_path.exists():
        cache = pd.read_csv(cache_path)
    else:
        cache = pd.DataFrame(columns=["title", "year", "payload_json"])

    # Build dict cache
    cache_map: Dict[Tuple[str, Optional[int]], Dict[str, Any]] = {}
    for _, r in cache.iterrows():
        t = _clean_str(r.get("title"))
        y = _to_year(r.get("year"))
        pj = r.get("payload_json")
        if isinstance(pj, str) and pj.strip():
            try:
                cache_map[(t.lower(), y)] = eval(pj)  # stored as repr for simplicity
            except Exception:
                pass

    rows = []
    new_cache_rows = []

    for _, row in df.iterrows():
        title = _clean_str(row["title"])
        year = int(row["year"]) if not pd.isna(row["year"]) else None
        key = (title.lower(), year)

        payload = cache_map.get(key)
        if payload is None:
            try:
                payload = _omdb_fetch(title, year, api_key)
            except Exception:
                payload = None
            new_cache_rows.append({"title": title, "year": year, "payload_json": repr(payload) if payload else ""})
            time.sleep(sleep_s)

        imdb = _to_float_0_10(payload.get("imdbRating")) if payload else None
        votes = _to_int(payload.get("imdbVotes")) if payload else None
        metascore = _to_int(payload.get("Metascore")) if payload else None
        rt_val = _extract_rating_from_list(payload.get("Ratings") if payload else None, "Rotten Tomatoes")
        rt = _parse_percent(rt_val) if rt_val else None
        boxoffice = _parse_money_usd(payload.get("BoxOffice")) if payload else None
        runtime_min = _parse_minutes(payload.get("Runtime")) if payload else None
        genres = _clean_str(payload.get("Genre")) if payload else ""
        rated = _clean_str(payload.get("Rated")) if payload else ""
        awards = _clean_str(payload.get("Awards")) if payload else ""

        rows.append({
            **row.to_dict(),
            "imdb": imdb if imdb is not None else np.nan,
            "imdb_votes": votes if votes is not None else np.nan,
            "rt": rt if rt is not None else np.nan,
            "metascore": metascore if metascore is not None else np.nan,
            "boxoffice_usd": boxoffice if boxoffice is not None else np.nan,
            "runtime_min": runtime_min if runtime_min is not None else np.nan,
            "genres": genres,
            "rated": rated,
            "awards": awards,
        })

    if new_cache_rows:
        cache2 = pd.concat([cache, pd.DataFrame(new_cache_rows)], ignore_index=True)
        cache2 = cache2.drop_duplicates(subset=["title", "year"], keep="last")
        cache2.to_csv(cache_path, index=False)

    return pd.DataFrame(rows)


# ----------------------------
# TMDB enrichment (Budget/Revenue)
# ----------------------------

TMDB_BASE = "https://api.themoviedb.org/3"

def _tmdb_search(title: str, year: Optional[int], api_key: str) -> Optional[int]:
    _ensure_requests()
    params = {"api_key": api_key, "query": title}
    if year is not None:
        params["year"] = int(year)
    r = requests.get(f"{TMDB_BASE}/search/movie", params=params, timeout=25)
    r.raise_for_status()
    j = r.json()
    results = j.get("results") or []
    if not results:
        return None
    # pick best match: highest popularity, but require title similarity somewhat
    best = results[0]
    return best.get("id")

def _tmdb_details(movie_id: int, api_key: str) -> Optional[Dict[str, Any]]:
    _ensure_requests()
    params = {"api_key": api_key}
    r = requests.get(f"{TMDB_BASE}/movie/{movie_id}", params=params, timeout=25)
    r.raise_for_status()
    return r.json()

def enrich_tmdb(df: pd.DataFrame, cache_path: Path, api_key: str, sleep_s: float = 0.2) -> pd.DataFrame:
    """
    Adds columns:
      - budget_usd (float)
      - revenue_usd (float)
      - tmdb_popularity (float)
      - tmdb_vote_average (0-10) [not used unless you want]
      - tmdb_vote_count (int)
    """
    _ensure_requests()

    if cache_path.exists():
        cache = pd.read_csv(cache_path)
    else:
        cache = pd.DataFrame(columns=["title", "year", "payload_json"])

    cache_map: Dict[Tuple[str, Optional[int]], Dict[str, Any]] = {}
    for _, r in cache.iterrows():
        t = _clean_str(r.get("title"))
        y = _to_year(r.get("year"))
        pj = r.get("payload_json")
        if isinstance(pj, str) and pj.strip():
            try:
                cache_map[(t.lower(), y)] = eval(pj)
            except Exception:
                pass

    rows = []
    new_cache_rows = []

    for _, row in df.iterrows():
        title = _clean_str(row["title"])
        year = int(row["year"]) if not pd.isna(row["year"]) else None
        key = (title.lower(), year)

        payload = cache_map.get(key)
        if payload is None:
            try:
                movie_id = _tmdb_search(title, year, api_key)
                payload = _tmdb_details(movie_id, api_key) if movie_id else None
            except Exception:
                payload = None
            new_cache_rows.append({"title": title, "year": year, "payload_json": repr(payload) if payload else ""})
            time.sleep(sleep_s)

        budget = payload.get("budget") if payload else None
        revenue = payload.get("revenue") if payload else None
        popularity = payload.get("popularity") if payload else None
        vote_avg = payload.get("vote_average") if payload else None
        vote_count = payload.get("vote_count") if payload else None

        rows.append({
            **row.to_dict(),
            "budget_usd": float(budget) if budget else np.nan,
            "revenue_usd": float(revenue) if revenue else np.nan,
            "tmdb_popularity": float(popularity) if popularity else np.nan,
            "tmdb_vote_average": float(vote_avg) if vote_avg else np.nan,
            "tmdb_vote_count": float(vote_count) if vote_count else np.nan,
        })

    if new_cache_rows:
        cache2 = pd.concat([cache, pd.DataFrame(new_cache_rows)], ignore_index=True)
        cache2 = cache2.drop_duplicates(subset=["title", "year"], keep="last")
        cache2.to_csv(cache_path, index=False)

    return pd.DataFrame(rows)


# ----------------------------
# r/dataisbeautiful-ish plotting style
# ----------------------------

def apply_style():
    # Clean “publication” defaults (no extra dependencies)
    plt.rcParams.update({
        "figure.figsize": (12.5, 7.5),
        "figure.dpi": 120,
        "savefig.dpi": 320,
        "font.size": 12,
        "axes.titlesize": 20,
        "axes.labelsize": 13,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.axisbelow": True,     # grid behind points/bars
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.frameon": False,
    })
def _ensure_outputs_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def _save_or_show(fig, outpath: Path, show: bool):
    fig.tight_layout(pad=1.2)
    fig.savefig(outpath, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)


# ----------------------------
# Visualizations
# ----------------------------

def viz_films_per_year(df: pd.DataFrame, outdir: Path, show: bool):
    d = df.dropna(subset=["year"]).copy()
    if d.empty:
        return
    g = d.groupby("year")["title"].count().sort_index()
    fig = plt.figure()
    plt.plot(g.index.astype(int), g.values, marker="o", linewidth=1)
    plt.title("Films per release year")
    plt.xlabel("Year")
    plt.ylabel("Count")
    _save_or_show(fig, outdir / "01_films_per_year.png", show)

def viz_imdb_hist(df: pd.DataFrame, outdir: Path, show: bool):
    if "imdb" not in df.columns or df["imdb"].notna().sum() == 0:
        return
    fig = plt.figure()
    s = df["imdb"].dropna()
    plt.hist(s, bins=16)
    plt.title("IMDb score distribution")
    plt.xlabel("IMDb (0–10)")
    plt.ylabel("Films")
    _save_or_show(fig, outdir / "02_imdb_hist.png", show)

def viz_rt_hist(df: pd.DataFrame, outdir: Path, show: bool):
    if "rt" not in df.columns or df["rt"].notna().sum() == 0:
        return
    fig = plt.figure()
    s = df["rt"].dropna()
    plt.hist(s, bins=16)
    plt.title("Rotten Tomatoes score distribution")
    plt.xlabel("Rotten Tomatoes (%)")
    plt.ylabel("Films")
    _save_or_show(fig, outdir / "03_rt_hist.png", show)

def viz_rt_vs_imdb(df: pd.DataFrame, outdir: Path, show: bool):
    if "rt" not in df.columns or "imdb" not in df.columns:
        return
    d = df.dropna(subset=["rt", "imdb"]).copy()
    if d.empty:
        return
    fig = plt.figure()
    plt.scatter(d["rt"], d["imdb"], alpha=0.75)
    plt.title("Rotten Tomatoes vs IMDb")
    plt.xlabel("Rotten Tomatoes (%)")
    plt.ylabel("IMDb (0–10)")
    # guide lines (quadrants)
    plt.axvline(60, linewidth=1)
    plt.axhline(7, linewidth=1)
    _save_or_show(fig, outdir / "04_rt_vs_imdb.png", show)

def viz_budget_vs_imdb(df: pd.DataFrame, outdir: Path, show: bool):
    if "budget_usd" not in df.columns or "imdb" not in df.columns:
        return
    d = df.dropna(subset=["budget_usd", "imdb"]).copy()
    d = d[d["budget_usd"] > 0]
    if d.empty:
        return

    fig = plt.figure()
    x = d["budget_usd"].astype(float)
    y = d["imdb"].astype(float)

    plt.scatter(x, y, alpha=0.75)
    plt.xscale("log")
    plt.title("Budget vs IMDb (TMDB budget)")
    plt.xlabel("Budget (USD, log scale)")
    plt.ylabel("IMDb (0–10)")

    # Label a few interesting points (highest budget, highest rating, lowest rating)
    candidates = pd.concat([
        d.nlargest(2, "budget_usd"),
        d.nlargest(2, "imdb"),
        d.nsmallest(2, "imdb"),
    ]).drop_duplicates(subset=["title"])

    for _, r in candidates.iterrows():
        plt.annotate(
            r["title"],
            (float(r["budget_usd"]), float(r["imdb"])),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=10,
        )

    _save_or_show(fig, outdir / "05_budget_vs_imdb.png", show)
def viz_boxoffice_vs_imdb(df: pd.DataFrame, outdir: Path, show: bool):
    if "boxoffice_usd" not in df.columns or "imdb" not in df.columns:
        return
    d = df.dropna(subset=["boxoffice_usd", "imdb"]).copy()
    d = d[d["boxoffice_usd"] > 0]
    if d.empty:
        return
    fig = plt.figure()
    plt.scatter(d["boxoffice_usd"].astype(float), d["imdb"].astype(float), alpha=0.75)
    plt.xscale("log")
    plt.title("Box office vs IMDb (OMDb BoxOffice)")
    plt.xlabel("Box office (USD, log scale)")
    plt.ylabel("IMDb (0–10)")
    _save_or_show(fig, outdir / "06_boxoffice_vs_imdb.png", show)

def viz_top_directors(df: pd.DataFrame, outdir: Path, show: bool, top_n: int = 15):
    g = df.groupby("director")["title"].count().sort_values(ascending=False).head(top_n)
    fig = plt.figure()
    plt.barh(g.index[::-1], g.values[::-1])
    plt.title(f"Top {top_n} directors by # of films in list")
    plt.xlabel("Film count")
    plt.ylabel("Director")
    _save_or_show(fig, outdir / "07_top_directors.png", show)

def viz_avg_imdb_by_decade(df: pd.DataFrame, outdir: Path, show: bool):
    if "imdb" not in df.columns:
        return
    d = df.dropna(subset=["year", "imdb"]).copy()
    if d.empty:
        return
    d["decade"] = (d["year"] // 10) * 10
    g = d.groupby("decade")["imdb"].mean().sort_index()
    fig = plt.figure()
    plt.bar(g.index.astype(int).astype(str), g.values)
    plt.title("Average IMDb by decade")
    plt.xlabel("Decade")
    plt.ylabel("Avg IMDb")
    plt.xticks(rotation=45, ha="right")
    _save_or_show(fig, outdir / "08_imdb_by_decade.png", show)

def viz_avg_rt_by_decade(df: pd.DataFrame, outdir: Path, show: bool):
    if "rt" not in df.columns:
        return
    d = df.dropna(subset=["year", "rt"]).copy()
    if d.empty:
        return
    d["decade"] = (d["year"] // 10) * 10
    g = d.groupby("decade")["rt"].mean().sort_index()
    fig = plt.figure()
    plt.bar(g.index.astype(int).astype(str), g.values)
    plt.title("Average Rotten Tomatoes by decade")
    plt.xlabel("Decade")
    plt.ylabel("Avg RT (%)")
    plt.xticks(rotation=45, ha="right")
    _save_or_show(fig, outdir / "09_rt_by_decade.png", show)


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=str, help="Path to the CSV")
    ap.add_argument("--outdir", type=str, default="outputs", help="Folder for output PNGs")
    ap.add_argument("--show", action="store_true", help="Show plots interactively (also still saves PNGs)")

    ap.add_argument("--enrich-omdb", action="store_true", help="Fetch IMDb/RT/etc via OMDb (requires OMDB_API_KEY)")
    ap.add_argument("--omdb-cache", type=str, default="omdb_cache.csv", help="Cache file for OMDb payloads")

    ap.add_argument("--enrich-tmdb", action="store_true", help="Fetch budget/revenue via TMDB (requires TMDB_API_KEY)")
    ap.add_argument("--tmdb-cache", type=str, default="tmdb_cache.csv", help="Cache file for TMDB payloads")

    args = ap.parse_args()

    apply_style()

    csv_path = Path(args.csv)
    outdir = Path(args.outdir)
    _ensure_outputs_dir(outdir)

    df = load_films(csv_path)

    if args.enrich_omdb:
        api_key = os.environ.get("OMDB_API_KEY", "").strip()
        if not api_key:
            raise SystemExit("Missing OMDB_API_KEY. Set it then rerun with --enrich-omdb.")
        df = enrich_omdb(df, cache_path=Path(args.omdb_cache), api_key=api_key)

    if args.enrich_tmdb:
        api_key = os.environ.get("TMDB_API_KEY", "").strip()
        if not api_key:
            raise SystemExit("Missing TMDB_API_KEY. Set it then rerun with --enrich-tmdb.")
        df = enrich_tmdb(df, cache_path=Path(args.tmdb_cache), api_key=api_key)

    # Summary
    print("\n== Summary ==")
    print(f"Rows: {len(df)}")
    print(f"Year parsed: {df['year'].notna().mean():.1%}")
    print(f"Unique directors: {df['director'].nunique()}")
    if "imdb" in df.columns:
        print(f"IMDb present: {df['imdb'].notna().mean():.1%}")
    if "rt" in df.columns:
        print(f"RT present:   {df['rt'].notna().mean():.1%}")
    if "budget_usd" in df.columns:
        print(f"Budget present: {df['budget_usd'].notna().mean():.1%}")

    # Charts
    viz_films_per_year(df, outdir, args.show)
    viz_top_directors(df, outdir, args.show, top_n=15)
    viz_imdb_hist(df, outdir, args.show)
    viz_avg_imdb_by_decade(df, outdir, args.show)
    viz_rt_hist(df, outdir, args.show)
    viz_avg_rt_by_decade(df, outdir, args.show)
    viz_rt_vs_imdb(df, outdir, args.show)
    viz_budget_vs_imdb(df, outdir, args.show)
    viz_boxoffice_vs_imdb(df, outdir, args.show)

    # Save cleaned + enriched
    cleaned_path = outdir / "cleaned_films.csv"
    df.to_csv(cleaned_path, index=False)
    print(f"\nSaved cleaned data: {cleaned_path}")
    print(f"Saved charts to:     {outdir.resolve()}")

if __name__ == "__main__":
    main()
