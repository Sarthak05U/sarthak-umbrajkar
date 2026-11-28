import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def infer_station_id(path: Path, df: pd.DataFrame) -> tuple[str | None, pd.Series]:
    for c in df.columns:
        if any(k in c.lower() for k in ["station", "node", "site", "device", "stn"]):
            return c, df[c].astype(str)
    # Fallback: extract S01 / station_1 / etc. from filename stem
    stem = path.stem
    m = re.search(r"(s\d+|station[_-]?\d+)", stem, re.IGNORECASE)
    st_name = m.group(1).upper() if m else stem
    return None, pd.Series([st_name] * len(df), index=df.index)


def find_time_col(df: pd.DataFrame) -> str | None:
    priority = ["timestamp", "time_utc", "utc", "datetime", "date_time", "time", "date", "ts"]
    lower_map = {c.lower(): c for c in df.columns}
    for p in priority:
        if p in lower_map:
            return lower_map[p]
    for c in df.columns:
        if any(k in c.lower() for k in ["utc", "time", "date", "ts"]):
            return c
    return None


def scan_nmea_series(series: pd.Series) -> dict:
    sample = series.dropna().astype(str)
    nmea_lines = sample[sample.str.contains(r"\$[A-Z]{2,5}", regex=True)]
    if nmea_lines.empty:
        return {"nmea_rows": 0}

    types = nmea_lines.str.extract(r"\$([A-Z]{2,5})")[0].dropna().value_counts().head(8).to_dict()
    bad_cs = 0
    for s in nmea_lines.head(3000):
        m = re.search(r"\$([^*\r\n]+)\*([0-9A-Fa-f]{2})", s)
        if m:
            payload, expected = m.groups()
            calc = 0
            for ch in payload:
                calc ^= ord(ch)
            if f"{calc:02X}" != expected.upper():
                bad_cs += 1

    return {
        "nmea_rows": int(len(nmea_lines)),
        "sentence_types": types,
        "checksum_mismatches_sample3000": bad_cs,
        "examples": nmea_lines.head(3).tolist(),
    }


def inspect_companion_files(data_dir: Path) -> None:
    print("\n" + "=" * 72)
    print("COMPANION / NON-CSV FILES IN DATA FOLDER")
    print("=" * 72)
    found_any = False
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or path.suffix.lower() == ".csv":
            continue
        found_any = True
        try:
            lines = [ln.rstrip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            print(f"\n[{path.relative_to(data_dir)}] ({len(lines)} non-empty lines)")
            for ln in lines[:15]:
                print("  ", ln[:180])
            if len(lines) > 15:
                print(f"   ... ({len(lines) - 15} more lines)")
        except Exception as exc:
            print(f"[WARN] {path.name}: {exc}")
    if not found_any:
        print("No non-CSV files found inside data/ (check parent folder or subdirectories if notes are separate).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Station-wise CSV EDA for Aeron weather pack.")
    parser.add_argument("data_dir", type=Path, help="Path to data folder containing station CSVs")
    parser.add_argument("--out-dir", type=Path, default=Path("eda_out"), help="Output directory for EDA artifacts")
    args = parser.parse_args()

    if not args.data_dir.exists() or not args.data_dir.is_dir():
        raise SystemExit(f"Folder not found: {args.data_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(p for p in args.data_dir.rglob("*.csv") if p.is_file() and not p.name.startswith("."))
    print(f"Found {len(csv_files)} CSV file(s) in {args.data_dir}")

    combined_frames = []
    file_reports = []

    for p in csv_files:
        df = pd.read_csv(p, low_memory=False)
        st_col, st_series = infer_station_id(p, df)
        t_col = find_time_col(df)

        print("\n" + "=" * 72)
        print(f"FILE: {p.relative_to(args.data_dir)} | rows={len(df)} | station_col={st_col} | time_col={t_col}")
        print("=" * 72)
        for c in df.columns:
            nulls = int(df[c].isna().sum())
            print(f"  {c:<24} dtype={str(df[c].dtype):<12} nulls={nulls:<5} ({nulls/max(len(df),1)*100:5.1f}%)  uniq={df[c].nunique(dropna=True)}")

        work = df.copy()
        work["_station"] = st_series
        work["_source_file"] = p.name

        if t_col:
            dt = pd.to_datetime(work[t_col], errors="coerce", utc=True)
            unparsed = int(dt.isna().sum() - work[t_col].isna().sum())
            print(f"Time range (UTC): {dt.min()} -> {dt.max()} | unparsed_non_null={max(unparsed, 0)}")
            work["_dt"] = dt
            work = work.sort_values("_dt")

            dt_valid = work["_dt"].dropna()
            dups = int(dt_valid.duplicated().sum())
            gaps_min = dt_valid.diff().dropna().dt.total_seconds() / 60.0
            non_10 = int((gaps_min != 10.0).sum()) if not gaps_min.empty else 0
            med_gap = float(gaps_min.median()) if not gaps_min.empty else np.nan
            max_gap = float(gaps_min.max()) if not gaps_min.empty else np.nan
            print(f"Cadence: median={med_gap} min, max={max_gap} min, non_10min_gaps={non_10}, dup_timestamps={dups}")
        else:
            work["_dt"] = pd.NaT

        for c in work.select_dtypes(include=["object", "string"]).columns:
            if c.startswith("_"):
                continue
            nmea = scan_nmea_series(work[c])
            if nmea["nmea_rows"] > 0:
                print(f"  [NMEA in '{c}'] rows={nmea['nmea_rows']} types={nmea['sentence_types']} bad_cs={nmea['checksum_mismatches_sample3000']}")
                for ex in nmea["examples"]:
                    print("    ", ex[:130])

        num_cols = [c for c in work.select_dtypes(include=[np.number]).columns if not c.startswith("_")]
        col_summary = {}
        for nc in num_cols:
            s = pd.to_numeric(work[nc], errors="coerce")
            valid = s.dropna()
            if valid.empty:
                continue
            run_id = (s != s.shift()).cumsum()
            max_flat = int(s.groupby(run_id).transform("size")[s.notna()].max())
            mad = float(stats.median_abs_deviation(valid, scale="normal"))
            med = float(valid.median())
            # Count extreme points > 6 scaled MADs from median
            extreme_cnt = int(((valid - med).abs() > 6 * mad).sum()) if mad > 0 else 0

            col_summary[nc] = {
                "min": float(valid.min()),
                "p05": float(np.percentile(valid, 5)),
                "median": med,
                "p95": float(np.percentile(valid, 95)),
                "max": float(valid.max()),
                "mad": mad,
                "extreme_gt6mad": extreme_cnt,
                "max_flat_run": max_flat,
            }
            print(
                f"  {nc:<20} min={col_summary[nc]['min']:<9.3f} med={med:<9.3f} "
                f"max={col_summary[nc]['max']:<9.3f} mad={mad:<8.3f} >6MAD={extreme_cnt:<4} flat={max_flat}"
            )

        file_reports.append({
            "file": p.name,
            "station": st_series.iloc[0] if len(st_series) else None,
            "rows": int(len(df)),
            "time_col": t_col,
            "numeric": col_summary,
        })
        combined_frames.append(work)

    # Cross-station agreement check on shared numeric channels & timestamps
    if len(combined_frames) > 1:
        all_df = pd.concat(combined_frames, ignore_index=True)
        if all_df["_dt"].notna().any():
            all_df["_dt_10m"] = all_df["_dt"].dt.round("10min")
            shared_num = [
            c for c in all_df.select_dtypes(include=[np.number]).columns
            if not c.startswith("_") and all_df[c].notna().groupby(all_df["_station"]).any().sum() >= 2
            ]
            if shared_num:
                print("\n" + "=" * 72)
                print("CROSS-STATION DEVIATION VS. NETWORK MEDIAN (AT ROUNDED 10m)")
                print("=" * 72)
                for nc in shared_num:
                    net_med = all_df.groupby("_dt_10m")[nc].transform("median")
                    diff = (all_df[nc] - net_med).abs()
                    print(f"\nChannel [{nc}] |abs(station - network_median)|:")
                    by_st = diff.groupby(all_df["_station"]).agg(
                        median_diff="median",
                        p95_diff=lambda x: np.nanpercentile(x.dropna(), 95) if x.notna().any() else np.nan,
                        max_diff="max",
                    )
                    for st, row in by_st.iterrows():
                        print(f"  {st:<12} med_diff={row['median_diff']:<8.3f} p95_diff={row['p95_diff']:<8.3f} max_diff={row['max_diff']:<8.3f}")

    inspect_companion_files(args.data_dir)
    out_file = args.out_dir / "station_eda.json"
    out_file.write_text(json.dumps(file_reports, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_file}")


if __name__ == "__main__":
    main()