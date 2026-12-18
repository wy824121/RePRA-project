import os
import re
import glob
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


CITY_CONFIG = {
    "milan": {
        "display_name": "Milan",
        "tokens": ["-mi-", "_mi_", "milan"],
        "num_grids": 321,
    },
    "trentino": {
        "display_name": "Trentino",
        "tokens": ["-tn-", "_tn_", "trentino"],
        "num_grids": 136,
    },
}

SERVICES = ("call", "internet")

DATE_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _detect_format(file_path: str) -> Tuple[Optional[str], bool]:
    with open(file_path, "r", errors="ignore") as f:
        first_line = f.readline().strip()

    if "," in first_line:
        sep = ","
    elif ";" in first_line:
        sep = ";"
    else:
        sep = None

    first_token = re.split(r"[,;\s]+", first_line)[0]
    has_header = not re.match(r"^-?\d+(\.\d+)?$", first_token)
    return sep, has_header


def _normalize_columns(columns: List[str]) -> Dict[str, str]:
    mapping = {}
    for col in columns:
        key = col.strip().lower()
        if any(tok in key for tok in ("square", "cell", "grid")):
            mapping[col] = "square_id"
        elif "time" in key or "date" in key:
            mapping[col] = "time_interval"
        elif "country" in key:
            mapping[col] = "country_code"
        elif key in ("sms_in", "smsin"):
            mapping[col] = "sms_in"
        elif key in ("sms_out", "smsout"):
            mapping[col] = "sms_out"
        elif key in ("call_in", "callin"):
            mapping[col] = "call_in"
        elif key in ("call_out", "callout"):
            mapping[col] = "call_out"
        elif "internet" in key:
            mapping[col] = "internet"
    return mapping


def _canonical_names(num_cols: int) -> List[str]:
    if num_cols == 8:
        return [
            "square_id", "time_interval", "country_code",
            "sms_in", "sms_out", "call_in", "call_out", "internet",
        ]
    if num_cols == 7:
        return [
            "square_id", "time_interval",
            "sms_in", "sms_out", "call_in", "call_out", "internet",
        ]
    raise ValueError(f"Unsupported number of raw columns: {num_cols}")


def _find_city_files(
    raw_dir: str,
    city_key: str,
    start_date: str,
    end_date: str,
) -> List[str]:
    tokens = CITY_CONFIG[city_key]["tokens"]
    matched = []
    for path in glob.glob(os.path.join(raw_dir, "**", "*"), recursive=True):
        if not os.path.isfile(path):
            continue
        name = os.path.basename(path).lower()
        if not any(tok in name for tok in tokens):
            continue
        m = DATE_PATTERN.search(name)
        if m is None:
            continue
        day = m.group(1)
        if start_date <= day <= end_date:
            matched.append((day, path))
    matched.sort(key=lambda x: x[0])
    return [p for _, p in matched]


def _read_raw_chunked(
    file_path: str,
    country_code: Optional[int],
    chunk_size: int = 1_000_000,
) -> pd.DataFrame:
    sep, has_header = _detect_format(file_path)
    engine = "python" if sep is None else "c"
    wanted_canon = [
        "square_id", "time_interval", "country_code",
        "call_in", "call_out", "internet",
    ]

    if has_header:
        header_cols = pd.read_csv(
            file_path, sep=sep, header=0, nrows=0, engine=engine
        ).columns.tolist()
        mapping = _normalize_columns(header_cols)
        usecols = [raw for raw in header_cols if mapping.get(raw) in wanted_canon]
        rename = {raw: mapping[raw] for raw in usecols}
        reader = pd.read_csv(
            file_path,
            sep=sep,
            header=0,
            usecols=usecols,
            chunksize=chunk_size,
            engine=engine,
            on_bad_lines="skip",
        )
    else:
        with open(file_path, "r", errors="ignore") as f:
            first_row = f.readline().strip()
        first_tokens = re.split(r"[,;\s]+", first_row)
        canonical = _canonical_names(len(first_tokens))
        usecols = [c for c in canonical if c in wanted_canon]
        rename = None
        reader = pd.read_csv(
            file_path,
            sep=sep,
            header=None,
            names=canonical,
            usecols=usecols,
            chunksize=chunk_size,
            engine=engine,
            on_bad_lines="skip",
        )

    parts = []
    for chunk in reader:
        if rename is not None:
            chunk = chunk.rename(columns=rename)

        chunk["square_id"] = pd.to_numeric(chunk["square_id"], errors="coerce")
        chunk["time_interval"] = pd.to_numeric(
            chunk["time_interval"], errors="coerce"
        )
        chunk = chunk.dropna(subset=["square_id", "time_interval"])
        if len(chunk) == 0:
            continue
        chunk["square_id"] = chunk["square_id"].astype("int64")
        chunk["time_interval"] = chunk["time_interval"].astype("int64")

        if country_code is not None and "country_code" in chunk.columns:
            cc = pd.to_numeric(chunk["country_code"], errors="coerce")
            chunk = chunk[cc == country_code]
            if len(chunk) == 0:
                continue

        for col in ("call_in", "call_out", "internet"):
            if col not in chunk.columns:
                chunk[col] = 0.0
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0.0)

        t = chunk["time_interval"]
        if t.max() > 1e11:
            times = pd.to_datetime(t, unit="ms", utc=True)
        elif t.max() > 1e9:
            times = pd.to_datetime(t, unit="s", utc=True)
        else:
            times = pd.Timestamp("2013-11-01", tz="UTC") + pd.to_timedelta(
                t * 10, unit="min"
            )
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
        chunk["bin"] = times.dt.floor("20min").values

        tmp = pd.DataFrame({
            "bin": chunk["bin"].values,
            "square_id": chunk["square_id"].values,
            "call": (chunk["call_in"] + chunk["call_out"]).values,
            "internet": chunk["internet"].values,
        })
        tmp["count"] = 1
        parts.append(tmp.groupby(["bin", "square_id"], as_index=True)[
            ["call", "internet", "count"]
        ].sum())

    if not parts:
        return pd.DataFrame(columns=["call", "internet", "count"])

    return pd.concat(parts).groupby(level=[0, 1]).sum()


def _select_active_grids(
    call_wide: pd.DataFrame,
    internet_wide: pd.DataFrame,
    num_grids: int,
    min_active_ratio: float = 0.0,
) -> List[int]:
    active = (call_wide > 0) | (internet_wide > 0)
    active_ratio = active.mean(axis=0)
    total_volume = call_wide.sum(axis=0) + internet_wide.sum(axis=0)

    stats = pd.DataFrame({
        "grid": active_ratio.index.astype("int64"),
        "active_ratio": active_ratio.values,
        "total_volume": total_volume.values,
    })
    stats = stats[stats["active_ratio"] > 0]
    stats = stats[stats["active_ratio"] >= min_active_ratio]
    stats = stats.sort_values(
        by=["active_ratio", "total_volume", "grid"],
        ascending=[False, False, True],
    )
    if num_grids is not None and num_grids > 0:
        stats = stats.head(num_grids)
    return stats["grid"].tolist()


def _write_csv(
    wide: pd.DataFrame,
    grid_ids: List[int],
    output_path: str,
) -> None:
    out = pd.DataFrame({
        "date": wide.index.strftime("%Y-%m-%d %H:%M:%S"),
    })
    for grid in grid_ids:
        out[f"grid_{grid}"] = wide[grid].to_numpy(dtype=np.float64)
    out.to_csv(output_path, index=False)


def process_city(
    raw_dir: str,
    output_dir: str,
    city_key: str,
    start_date: str,
    end_date: str,
    num_grids: Optional[int] = None,
    agg: str = "sum",
    country_code: Optional[int] = None,
    interval_minutes: int = 20,
    min_active_ratio: float = 0.0,
    grid_ids_file: Optional[str] = None,
) -> Dict[str, str]:
    cfg = CITY_CONFIG[city_key]
    display_name = cfg["display_name"]
    if num_grids is None:
        num_grids = cfg["num_grids"]

    files = _find_city_files(raw_dir, city_key, start_date, end_date)
    if not files:
        raise FileNotFoundError(
            f"No raw files found for {display_name} in {raw_dir} "
            f"(date range {start_date} to {end_date}). Expected files such as "
            f"'sms-call-internet-mi-2013-11-01.txt' (Milan) or "
            f"'sms-call-internet-tn-2013-11-01.txt' (Trentino)."
        )

    print(f"[{display_name}] Reading {len(files)} daily raw files...")
    parts = []
    for i, path in enumerate(files, 1):
        print(f"  ({i}/{len(files)}) {os.path.basename(path)}")
        daily = _read_raw_chunked(path, country_code=country_code)
        if len(daily) > 0:
            parts.append(daily)

    if not parts:
        raise ValueError(f"No valid records found for {display_name}.")

    grouped = pd.concat(parts).groupby(level=[0, 1]).sum()
    if agg == "mean":
        count = grouped["count"].replace(0, np.nan)
        call_series = grouped["call"] / count
        internet_series = grouped["internet"] / count
    else:
        call_series = grouped["call"]
        internet_series = grouped["internet"]

    call_wide = call_series.unstack("square_id").sort_index()
    internet_wide = internet_series.unstack("square_id").sort_index()

    full_index = pd.date_range(
        start=f"{start_date} 00:00:00",
        end=f"{end_date} 23:59:59",
        freq=f"{interval_minutes}min",
    )
    all_grids = sorted(set(call_wide.columns) | set(internet_wide.columns))
    call_wide = call_wide.reindex(index=full_index, columns=all_grids, fill_value=0.0)
    internet_wide = internet_wide.reindex(
        index=full_index, columns=all_grids, fill_value=0.0
    )

    if grid_ids_file:
        resolved_grid_file = (
            grid_ids_file.format(city=city_key)
            if "{city}" in grid_ids_file
            else grid_ids_file
        )
        with open(resolved_grid_file, "r", encoding="utf-8") as f:
            tokens = re.split(r"[\s,;]+", f.read().strip())
        requested_ids = [int(tok) for tok in tokens if tok]
        missing_grids = [g for g in requested_ids if g not in call_wide.columns]
        if missing_grids:
            raise ValueError(
                f"Grid IDs not found in raw data for {display_name}: {missing_grids[:10]}"
            )
        grid_ids = list(dict.fromkeys(requested_ids))
        print(
            f"[{display_name}] Using {len(grid_ids)} grid IDs from {resolved_grid_file}"
        )
    else:
        grid_ids = _select_active_grids(
            call_wide,
            internet_wide,
            num_grids=num_grids,
            min_active_ratio=min_active_ratio,
        )
    if len(grid_ids) == 0:
        raise ValueError(f"No active grids found for {display_name}.")
    if not grid_ids_file and num_grids and len(grid_ids) < num_grids:
        print(
            f"[{display_name}] Warning: only {len(grid_ids)} active grids found "
            f"(requested {num_grids})."
        )

    call_wide = call_wide[grid_ids]
    internet_wide = internet_wide[grid_ids]

    os.makedirs(output_dir, exist_ok=True)
    paths = {}
    for service, wide in (("call", call_wide), ("internet", internet_wide)):
        filename = f"{display_name}_{service}.csv"
        out_path = os.path.join(output_dir, filename)
        _write_csv(wide, grid_ids, out_path)
        paths[service] = out_path
        print(
            f"[{display_name}] Saved {out_path}: "
            f"{wide.shape[0]} time steps x {wide.shape[1]} grids "
            f"(sampling={interval_minutes} min, scale=original)"
        )
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Milan/Trentino (2013) open-source mobile traffic datasets"
    )
    parser.add_argument(
        "--raw_dir", type=str, required=True,
        help="Directory containing the raw Telecom Italia 10-min .txt files",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./data",
        help="Output directory for the four processed CSVs",
    )
    parser.add_argument(
        "--cities", type=str, nargs="+", default=["milan", "trentino"],
        choices=list(CITY_CONFIG.keys()),
        help="Cities to process (default: milan trentino)",
    )
    parser.add_argument(
        "--start_date", type=str, default="2013-11-01",
        help="First date to include (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end_date", type=str, default="2013-12-31",
        help="Last date to include (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--num_grids", type=int, default=None,
        help="Number of active grids to keep (default: 321 for Milan, 136 for Trentino)",
    )
    parser.add_argument(
        "--agg", type=str, default="sum", choices=["sum", "mean"],
        help="How to aggregate two 10-min records into one 20-min record",
    )
    parser.add_argument(
        "--country_code", type=int, default=None,
        help="Optional country code filter (e.g., 39 for Italy); default uses all rows",
    )
    parser.add_argument(
        "--min_active_ratio", type=float, default=0.0,
        help="Minimum fraction of active intervals required to keep a grid",
    )
    parser.add_argument(
        "--grid_ids_file", type=str, default=None,
        help="Optional file listing exact grid IDs (supports a {city} placeholder)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Preparing Milan / Trentino open-source datasets")
    print("=" * 60)
    print(f"Raw directory : {args.raw_dir}")
    print(f"Output dir    : {args.output_dir}")
    print(f"Date range    : {args.start_date} to {args.end_date}")
    print(f"Aggregation   : {args.agg} (10-min -> 20-min)")
    print("=" * 60)

    for city_key in args.cities:
        process_city(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            city_key=city_key,
            start_date=args.start_date,
            end_date=args.end_date,
            num_grids=args.num_grids,
            agg=args.agg,
            country_code=args.country_code,
            min_active_ratio=args.min_active_ratio,
            grid_ids_file=args.grid_ids_file,
        )

    print("\nDone. Processed datasets:")
    for name in ("Milan_call.csv", "Milan_internet.csv",
                 "Trentino_call.csv", "Trentino_internet.csv"):
        path = os.path.join(args.output_dir, name)
        if os.path.exists(path):
            print(f"  {path}")


if __name__ == "__main__":
    main()
