import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SENTENCE_RE = re.compile(r"(?P<sentence>\$[A-Z]{2,5},[^*\r\n]*)\*(?P<cs>[0-9A-Fa-f]{2})")

CANONICAL_CHANNELS = [
    "temp_c",
    "rh_pct",
    "pressure_hpa",
    "wind_kmh",
    "wind_dir_deg",
    "rain_mm",
    "ghi_wm2",
]

CHANNEL_ALIASES: dict[str, list[str]] = {
    "temp_c": ["temp_c", "temp", "temperature", "air_temp", "t_c"],
    "rh_pct": ["rh_pct", "rh", "humidity", "rel_hum", "hum"],
    "pressure_hpa": ["pressure_hpa", "pressure", "press_hpa", "press", "baro", "hpa", "mbar"],
    "wind_kmh": ["wind_kmh", "wind_speed", "wind_spd", "wspd", "ws", "wind"],
    "wind_dir_deg": ["wind_dir_deg", "wind_dir", "wdir", "wd", "dir", "bearing", "vane"],
    "rain_mm": ["rain_mm", "rainfall", "precip_mm", "precip", "rain"],
    "ghi_wm2": ["ghi_wm2", "ghi", "solar", "sunlight", "irradiance", "irr", "wm2"],
}

ID_LIKE_COLS = {
    "station_id", "station", "stn_id", "node_id", "site_id", "device_id",
    "id", "name", "label", "status", "notes", "note", "comment", "comments",
}


def verify_checksum(sentence: str, hex_cs: str) -> bool:
    calc = 0
    for ch in sentence[1:]:
        calc ^= ord(ch)
    return f"{calc:02X}" == hex_cs.upper()


def parse_nmea_coord(val: str, hemi: str) -> float | None:
    val_s = (val or "").strip()
    hemi_s = (hemi or "").strip().upper()
    if not val_s or hemi_s not in {"N", "S", "E", "W"}:
        return None
    try:
        raw = float(val_s)
    except ValueError:
        return None
    if not math.isfinite(raw):
        return None
    abs_raw = abs(raw)
    deg = int(abs_raw) // 100
    minutes = abs_raw - deg * 100.0
    if 0.0 <= minutes < 60.0:
        dec = deg + minutes / 60.0
    elif abs_raw <= (90.0 if hemi_s in {"N", "S"} else 180.0):
        dec = abs_raw
    else:
        return None
    if hemi_s in {"S", "W"}:
        dec = -dec
    return dec


def parse_gps_utc(hhmmss: str, ref_dt: datetime | None, ddmmyy: str | None = None) -> datetime | None:
    t_clean = (hhmmss or "").strip()
    if len(t_clean.split(".")[0]) < 6:
        return None
    try:
        hh, mm = int(t_clean[0:2]), int(t_clean[2:4])
        sec_f = float(t_clean[4:])
        sec = int(sec_f)
        micro = int(round((sec_f - sec) * 1_000_000))
        if micro == 1_000_000:
            sec += 1
            micro = 0
        if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= sec <= 59):
            return None
    except ValueError:
        return None

    ddmmyy = (ddmmyy or "").strip()
    if len(ddmmyy) == 6:
        try:
            return datetime(
                2000 + int(ddmmyy[4:6]),
                int(ddmmyy[2:4]),
                int(ddmmyy[0:2]),
                hh,
                mm,
                sec,
                micro,
                tzinfo=timezone.utc,
            )
        except ValueError:
            pass
    if ref_dt is not None:
        return datetime(ref_dt.year, ref_dt.month, ref_dt.day, hh, mm, sec, micro, tzinfo=timezone.utc)
    return None


def parse_utc_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.where(~series.isna() & (cleaned != "") & (cleaned.str.lower() != "nan"), np.nan)
    parsed = pd.to_datetime(cleaned, format="ISO8601", errors="coerce", utc=True)
    if parsed.isna().all() and cleaned.notna().any():
        parsed = pd.to_datetime(cleaned, errors="coerce", utc=True)
    return parsed


def normalize_station_id(raw_id: str) -> str:
    s = str(raw_id).strip()
    m = re.fullmatch(r"s0?(\d+)", s, re.IGNORECASE)
    if m:
        num = int(m.group(1))
        return f"S{num:02d}" if num < 100 else f"S{num}"
    return s.upper()


def infer_station_id(csv_path: Path, df: pd.DataFrame) -> str:
    for c in df.columns:
        cl = c.lower().strip()
        if cl in {"station_id", "station", "stn_id", "node_id", "site_id", "device_id"}:
            vals = df[c].dropna().astype(str).str.strip()
            vals = vals[vals != ""]
            if not vals.empty and vals.nunique() == 1:
                return normalize_station_id(vals.iloc[0])
    m = re.search(r"(s0?\d+|station[_-]?\d+)", csv_path.stem, re.IGNORECASE)
    return normalize_station_id(m.group(1) if m else csv_path.stem)


def resolve_time_col(df: pd.DataFrame) -> str | None:
    priority = [
        "timestamp_utc", "timestamp", "time_utc", "utc_time",
        "datetime_utc", "datetime", "date_time", "time", "ts", "utc",
    ]
    for c in priority:
        if c in df.columns and c.lower().strip() not in ID_LIKE_COLS:
            if parse_utc_series(df[c]).notna().sum() > 0:
                return c

    for c in df.columns:
        cl = c.lower().strip()
        if cl in ID_LIKE_COLS or any(k in cl for k in ["station", "stn", "site", "node", "device", "_id", "install"]):
            continue
        if any(k in cl for k in ["time", "utc", "date", "ts"]) and parse_utc_series(df[c]).notna().sum() > 0:
            return c

    for c in df.columns:
        cl = c.lower().strip()
        if cl in ID_LIKE_COLS or any(k in cl for k in ["station", "stn", "site", "node", "device", "install"]):
            continue
        parsed = parse_utc_series(df[c])
        non_null = df[c].notna().sum()
        if non_null > 0 and (parsed.notna().sum() / non_null) >= 0.5:
            return c

    return None


def resolve_channel_map(df: pd.DataFrame, time_col: str) -> dict[str, str]:
    col_map: dict[str, str] = {}
    lower_to_actual = {c.lower().strip(): c for c in df.columns if c != time_col}

    for ch in CANONICAL_CHANNELS:
        if ch in df.columns:
            col_map[ch] = ch
        elif ch in lower_to_actual:
            col_map[ch] = lower_to_actual[ch]

    used = set(col_map.values())
    for ch, aliases in CHANNEL_ALIASES.items():
        if ch in col_map:
            continue
        for alias in aliases:
            for c in df.columns:
                if c == time_col or c in used or c.startswith("_"):
                    continue
                cl = c.lower().strip()
                if cl == alias or re.search(rf"(^|[^a-z0-9]){re.escape(alias)}([^a-z0-9]|$)", cl):
                    col_map[ch] = c
                    used.add(c)
                    break
            if ch in col_map:
                break

    for c in df.columns:
        if c == time_col or c in used or c.startswith("_"):
            continue
        s_num = pd.to_numeric(df[c], errors="coerce")
        if s_num.notna().any():
            col_map[c] = c
            used.add(c)

    return col_map


def parse_nmea_file(nmea_path: Path) -> pd.DataFrame:
    records = []
    with nmea_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            m = SENTENCE_RE.search(line)
            if not m:
                records.append({
                    "line_no": line_no, "logger_dt": pd.NaT, "cs_ok": False,
                    "malformed": True, "fix_ok": False, "lat": np.nan, "lon": np.nan,
                    "alt_m": np.nan, "offset_s": np.nan, "raw": line[:120],
                })
                continue

            prefix = line[: m.start()].rstrip(",")
            logger_dt = pd.to_datetime(prefix, errors="coerce", utc=True) if prefix else pd.NaT
            sentence = m.group("sentence")
            hex_cs = m.group("cs")
            cs_ok = verify_checksum(sentence, hex_cs)
            parts = sentence.split(",")
            mtype = parts[0][-3:].upper()

            fix_ok = False
            lat = np.nan
            lon = np.nan
            alt_m = np.nan
            gps_dt = None
            malformed = False

            if cs_ok:
                ref_py = logger_dt.to_pydatetime() if pd.notna(logger_dt) else None
                if mtype == "RMC":
                    if len(parts) <= 9:
                        malformed = True
                    else:
                        status = parts[2].strip().upper()
                        plat = parse_nmea_coord(parts[3], parts[4])
                        plon = parse_nmea_coord(parts[5], parts[6])
                        gps_dt = parse_gps_utc(parts[1], ref_py, parts[9])
                        if status == "A" and plat is not None and plon is not None:
                            fix_ok = True
                            lat, lon = plat, plon
                elif mtype == "GGA":
                    if len(parts) <= 9:
                        malformed = True
                    else:
                        fq_s = parts[6].strip()
                        fix_q = int(fq_s) if fq_s.isdigit() else 0
                        plat = parse_nmea_coord(parts[2], parts[3])
                        plon = parse_nmea_coord(parts[4], parts[5])
                        gps_dt = parse_gps_utc(parts[1], ref_py, None)
                        try:
                            alt_m = float(parts[9]) if parts[9].strip() else np.nan
                        except ValueError:
                            alt_m = np.nan
                        if fix_q > 0 and plat is not None and plon is not None:
                            fix_ok = True
                            lat, lon = plat, plon

            offset_s = np.nan
            if pd.notna(logger_dt) and gps_dt is not None:
                diff = (logger_dt.to_pydatetime() - gps_dt).total_seconds()
                if diff > 43200:
                    diff -= 86400
                elif diff < -43200:
                    diff += 86400
                offset_s = diff

            records.append({
                "line_no": line_no, "logger_dt": logger_dt, "cs_ok": cs_ok,
                "malformed": malformed, "fix_ok": fix_ok, "lat": lat, "lon": lon,
                "alt_m": alt_m, "offset_s": offset_s, "raw": line[:120],
            })

    if not records:
        return pd.DataFrame(columns=[
            "line_no", "logger_dt", "cs_ok", "malformed", "fix_ok",
            "lat", "lon", "alt_m", "offset_s", "raw",
        ])
    return pd.DataFrame(records)


def contiguous_spans(mask: pd.Series, min_len: int = 1) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    if mask.empty or not mask.any():
        return []
    grp = (mask != mask.shift()).cumsum()
    spans = []
    for _, seg in mask.groupby(grp):
        if bool(seg.iloc[0]) and len(seg) >= min_len:
            spans.append((seg.index[0], seg.index[-1], int(len(seg))))
    return spans


def circular_diff_deg(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> pd.Series:
    idx = a.index if isinstance(a, pd.Series) else None
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    diff = (arr_a - arr_b + 180.0) % 360.0 - 180.0
    return pd.Series(diff, index=idx) if idx is not None else pd.Series(diff)


def analyze_duplicates(df_raw: pd.DataFrame, t_col: str, ch_cols: list[str], label: str) -> dict:
    dt = parse_utc_series(df_raw[t_col])
    dup_mask = dt.duplicated(keep=False) & dt.notna()
    dup_rows = df_raw[dup_mask].copy()
    dup_rows["_dt"] = dt[dup_mask]
    dup_unique = sorted(dt[dt.duplicated() & dt.notna()].unique())
    n_dup_ts = len(dup_unique)

    min_dup = pd.Timestamp(dup_unique[0]).strftime("%Y-%m-%d %H:%M") if dup_unique else None
    max_dup = pd.Timestamp(dup_unique[-1]).strftime("%Y-%m-%d %H:%M") if dup_unique else None

    identical_groups = 0
    different_groups = 0
    diff_examples = []
    valid_ch = [c for c in ch_cols if c in dup_rows.columns]

    for ts, grp in dup_rows.groupby("_dt"):
        sub = grp[valid_ch].apply(pd.to_numeric, errors="coerce")
        if len(sub) <= 1:
            continue
        row0 = sub.iloc[0]
        is_same = True
        for i in range(1, len(sub)):
            r = sub.iloc[i]
            both_na = row0.isna() & r.isna()
            close_vals = np.isclose(row0.fillna(0.0), r.fillna(0.0), rtol=0.0, atol=1e-6)
            if not (both_na | close_vals).all():
                is_same = False
                break
        if is_same:
            identical_groups += 1
        else:
            different_groups += 1
            if len(diff_examples) < 3:
                diff_examples.append((str(ts), sub.to_dict(orient="records")))

    print(
        f"  [{label}] dup_rows={len(dup_rows)} across {n_dup_ts} unique timestamps "
        f"({min_dup} -> {max_dup}) | identical_sets={identical_groups}, differing_sets={different_groups}"
    )
    for ts_s, recs in diff_examples:
        print(f"    diff @ {ts_s}: row0={recs[0]} vs row1={recs[1]}")

    return {
        "dup_rows": int(len(dup_rows)),
        "unique_dup_timestamps": n_dup_ts,
        "min_dup_utc": min_dup,
        "max_dup_utc": max_dup,
        "identical_sets": identical_groups,
        "differing_sets": different_groups,
    }


def save_channel_plots(panels: dict[str, pd.DataFrame], stations: list[str], out_dir: Path) -> None:
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, max(len(stations), 1)))

    for ch, df_ch in panels.items():
        if df_ch.dropna(how="all").empty:
            continue
        fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw={"height_ratios": [1.35, 1]})
        ax_top, ax_bot = axes

        for idx, st in enumerate(stations):
            ax_top.plot(df_ch.index, df_ch[st], label=st, color=colors[idx], linewidth=0.9, alpha=0.88)

        ax_top.set_title(f"{ch} — All Stations (Raw 10-min) & Residual vs Network Median")
        ax_top.set_ylabel(ch)
        ax_top.grid(True, alpha=0.25)
        ax_top.legend(loc="upper right", ncol=4, fontsize=8, frameon=True)

        net_med = df_ch.median(axis=1)
        for idx, st in enumerate(stations):
            if ch == "wind_dir_deg":
                resid = circular_diff_deg(df_ch[st], net_med)
            else:
                resid = df_ch[st] - net_med
            ax_bot.plot(df_ch.index, resid, label=st, color=colors[idx], linewidth=0.85, alpha=0.85)

        ax_bot.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        ax_bot.set_ylabel("circ_diff (deg)" if ch == "wind_dir_deg" else f"delta {ch}")
        ax_bot.set_xlabel("UTC Timestamp")
        ax_bot.grid(True, alpha=0.25)

        fig.tight_layout()
        fig.savefig(plots_dir / f"{ch}_stacked.png", dpi=140)
        plt.close(fig)


def discover_station_csvs(pack_dir: Path) -> list[Path]:
    data_dir = pack_dir / "data"
    candidates = sorted(data_dir.glob("*.csv")) if data_dir.is_dir() else sorted(pack_dir.rglob("*.csv"))
    return [
        p for p in candidates
        if p.is_file()
        and not p.name.startswith(".")
        and not any(k in p.stem.lower() for k in ["station", "note", "log", "maint", "flag", "meta"])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted forensic deep parsing + blind sweep for weather pack.")
    parser.add_argument("pack_dir", type=Path, help="Path to data pack root folder")
    parser.add_argument("--out-dir", type=Path, default=Path("deep_parse_out"), help="Output folder for JSON and plots")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    csv_files = discover_station_csvs(args.pack_dir)
    if not csv_files:
        raise SystemExit(f"No station CSV files found under {args.pack_dir}")

    raw_dfs: dict[str, pd.DataFrame] = {}
    t_cols: dict[str, str] = {}
    ch_maps: dict[str, dict[str, str]] = {}

    for p in csv_files:
        df = pd.read_csv(p, low_memory=False)
        t_col = resolve_time_col(df)
        if t_col is None:
            print(f"[SKIP] {p.name}: no parseable timestamp column found")
            continue
        st = infer_station_id(p, df)
        raw_dfs[st] = df
        t_cols[st] = t_col
        ch_maps[st] = resolve_channel_map(df, t_col)

    stations = sorted(raw_dfs.keys())
    indexed_dfs: dict[str, pd.DataFrame] = {}

    for st in stations:
        df = raw_dfs[st].copy()
        dt = parse_utc_series(df[t_cols[st]])
        n_total = len(df)
        n_valid = int(dt.notna().sum())
        if n_valid == 0:
            print(f"[WARN] Skipping {st} ({t_cols[st]}): 0/{n_total} timestamps parsed.")
            continue
        df["_dt"] = dt
        df = df.dropna(subset=["_dt"]).sort_values("_dt")
        df["_grid"] = df["_dt"].dt.round("10min")
        df = df.drop_duplicates(subset=["_grid"], keep="first").set_index("_grid")
        indexed_dfs[st] = df

    stations = sorted(indexed_dfs.keys())
    if not stations:
        raise SystemExit("No station CSVs had parseable timestamps.")
    print(f"Loaded {len(stations)} stations: {', '.join(stations)}")

    all_channels = sorted({ch for st in stations for ch in ch_maps[st]})
    start_grid = min(d.index.min() for d in indexed_dfs.values())
    end_grid = max(d.index.max() for d in indexed_dfs.values())
    full_grid = pd.date_range(start_grid, end_grid, freq="10min", tz="UTC")
    print(f"Grid: {start_grid.strftime('%Y-%m-%d %H:%M')} -> {end_grid.strftime('%Y-%m-%d %H:%M')} ({len(full_grid)} steps)")

    panels: dict[str, pd.DataFrame] = {}
    for ch in all_channels:
        col_series = {}
        for st in stations:
            actual_c = ch_maps[st].get(ch)
            if actual_c and actual_c in indexed_dfs[st].columns:
                col_series[st] = pd.to_numeric(indexed_dfs[st][actual_c].reindex(full_grid), errors="coerce")
            else:
                col_series[st] = pd.Series(np.nan, index=full_grid, dtype=float)
        panels[ch] = pd.DataFrame(col_series, index=full_grid)

    gps_dir = args.pack_dir / "gps"
    nmea_dfs: dict[str, pd.DataFrame] = {}
    for st in stations:
        np_path = gps_dir / f"{st}.nmea"
        if not np_path.exists() and gps_dir.exists():
            alt = list(gps_dir.glob(f"{st.lstrip('0')}*.nmea"))
            if alt:
                np_path = alt[0]
        nmea_dfs[st] = parse_nmea_file(np_path) if np_path.exists() else pd.DataFrame()

    # =========================================================================
    # 1. S06 CLOCK SHIFT (>60s) & DUPLICATE TIMESTAMPS
    # =========================================================================
    print("\n" + "=" * 78)
    print("1. S06 CLOCK SHIFT (>60s) & DUPLICATE TIMESTAMPS")
    print("=" * 78)
    s06_nmea = nmea_dfs.get("S06", pd.DataFrame())
    s06_clock_spans = []
    if not s06_nmea.empty and s06_nmea["offset_s"].notna().any():
        valid_off = s06_nmea.dropna(subset=["logger_dt", "offset_s"]).sort_values("logger_dt")
        flagged_pts = valid_off[valid_off["offset_s"].abs() > 60.0]
        if not flagged_pts.empty:
            grp_id = (flagged_pts["logger_dt"].diff() > pd.Timedelta(hours=6)).cumsum()
            for _, g in flagged_pts.groupby(grp_id):
                span = {
                    "start_utc": g["logger_dt"].iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
                    "end_utc": g["logger_dt"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
                    "count": int(len(g)),
                    "median_offset_s": float(g["offset_s"].median()),
                    "min_offset_s": float(g["offset_s"].min()),
                    "max_offset_s": float(g["offset_s"].max()),
                }
                s06_clock_spans.append(span)
                print(
                    f"  Clock shift | {span['start_utc']} -> {span['end_utc']} ({span['count']} GPS lines) | "
                    f"med={span['median_offset_s']:+.1f}s"
                )

    s06_dup_info = {}
    if "S06" in raw_dfs:
        s06_dup_info = analyze_duplicates(raw_dfs["S06"], t_cols["S06"], list(ch_maps["S06"].values()), "S06.csv")
    report["s06"] = {"clock_shifts_gt_60s": s06_clock_spans, "duplicates": s06_dup_info}

    # =========================================================================
    # 2. S08 OUTAGE (Mar 16-17) & EXACT DUPLICATE RANGE (~Apr 5)
    # =========================================================================
    print("\n" + "=" * 78)
    print("2. S08 OUTAGE (Mar 16-17) & DUPLICATES (~Apr 5)")
    print("=" * 78)
    s08_outages = []
    if "S08" in indexed_dfs:
        s08_cols = [c for c in ch_maps["S08"].values() if c in indexed_dfs["S08"].columns]
        num_s08 = indexed_dfs["S08"][s08_cols].apply(pd.to_numeric, errors="coerce")
        missing_10m = num_s08.isna().all(axis=1).reindex(full_grid, fill_value=True)
        for s_ts, e_ts, steps in contiguous_spans(missing_10m, min_len=3):
            s08_outages.append({
                "start_utc": s_ts.strftime("%Y-%m-%d %H:%M"),
                "end_utc": e_ts.strftime("%Y-%m-%d %H:%M"),
                "steps_10m": steps,
                "hours": round(steps / 6.0, 2),
            })
            print(
                f"  Outage | {s_ts.strftime('%Y-%m-%d %H:%M')} -> {e_ts.strftime('%Y-%m-%d %H:%M')} "
                f"({steps} steps = {steps / 6:.1f}h)"
            )

    s08_dup_info = {}
    if "S08" in raw_dfs:
        s08_dup_info = analyze_duplicates(raw_dfs["S08"], t_cols["S08"], list(ch_maps["S08"].values()), "S08.csv")
    report["s08"] = {"outages": s08_outages, "duplicates": s08_dup_info}

    # =========================================================================
    # 3. S02 PRESSURE BOARD SWAP & BAD NMEA COUNT
    # =========================================================================
    print("\n" + "=" * 78)
    print("3. S02 PRESSURE BOARD SWAP & NMEA CORRUPTION")
    print("=" * 78)
    s02_p_summary = {}
    if "pressure_hpa" in panels and "S02" in panels["pressure_hpa"]:
        p_panel = panels["pressure_hpa"].copy()
        w1_end = start_grid + pd.Timedelta(days=7)
        for st in stations:
            w1_med = p_panel.loc[p_panel.index < w1_end, st].median()
            p_panel[st] = p_panel[st] - w1_med

        net_p_anom = p_panel.drop(columns=["S02"]).median(axis=1)
        s02_diff = p_panel["S02"] - net_p_anom
        mar21 = s02_diff.loc["2025-03-21 00:00:00+00:00":"2025-03-21 23:59:59+00:00"].dropna()
        if not mar21.empty:
            step_jumps = mar21.diff().abs()
            max_jump_ts = step_jumps.idxmax()
            pre_med = float(s02_diff.loc[: max_jump_ts - pd.Timedelta(minutes=10)].median())
            post_med = float(s02_diff.loc[max_jump_ts:].median())
            print(
                f"  Mar 21 max 10-min step @ {max_jump_ts.strftime('%Y-%m-%d %H:%M UTC')}: "
                f"jump={step_jumps.loc[max_jump_ts]:+.3f} hPa | "
                f"full pre_med={pre_med:+.3f} -> full post_med={post_med:+.3f} hPa (shift={post_med - pre_med:+.3f})"
            )
            s02_p_summary = {
                "mar21_max_step_utc": max_jump_ts.strftime("%Y-%m-%d %H:%M"),
                "mar21_jump_hpa": round(float(step_jumps.loc[max_jump_ts]), 3),
                "full_pre_median_hpa": round(pre_med, 3),
                "full_post_median_hpa": round(post_med, 3),
                "net_shift_hpa": round(post_med - pre_med, 3),
            }

    s02_nmea = nmea_dfs.get("S02", pd.DataFrame())
    bad_nmea_count = int(((~s02_nmea["cs_ok"]) | s02_nmea["malformed"]).sum()) if not s02_nmea.empty else 0
    print(f"  S02 bad-checksum / malformed NMEA lines: {bad_nmea_count}/{len(s02_nmea)}")
    report["s02"] = {"pressure_swap": s02_p_summary, "bad_nmea_count": bad_nmea_count}

    # =========================================================================
    # 4. S03 TEMPERATURE GLITCHES
    # =========================================================================
    print("\n" + "=" * 78)
    print("4. S03 TEMPERATURE SPIKES & FLATLINES")
    print("=" * 78)
    s03_spikes = []
    s03_flats = []
    if "temp_c" in panels and "S03" in panels["temp_c"]:
        t_s03 = panels["temp_c"]["S03"]
        spk = t_s03[(t_s03 < -30.0) | (t_s03 > 50.0)].dropna()
        for ts_i, val_i in spk.items():
            s03_spikes.append({"utc": ts_i.strftime("%Y-%m-%d %H:%M"), "temp_c": float(val_i)})
            print(f"  Spike | {ts_i.strftime('%Y-%m-%d %H:%M')} UTC : {val_i:+.2f} C")

        is_flat_t = t_s03.notna() & (t_s03.diff().abs() < 1e-9)
        for s_ts, e_ts, run_diff in contiguous_spans(is_flat_t, min_len=11):
            real_s = s_ts - pd.Timedelta(minutes=10)
            steps = run_diff + 1
            val = float(t_s03.loc[real_s])
            s03_flats.append({
                "start_utc": real_s.strftime("%Y-%m-%d %H:%M"),
                "end_utc": e_ts.strftime("%Y-%m-%d %H:%M"),
                "steps": steps,
                "temp_c": val,
            })
            print(f"  Flatline | {real_s.strftime('%Y-%m-%d %H:%M')} -> {e_ts.strftime('%Y-%m-%d %H:%M')} ({steps} steps, val={val:.2f} C)")
    report["s03"] = {"spikes": s03_spikes, "flatlines_ge_12": s03_flats}

    # =========================================================================
    # 5. S04 SHIELD REPAINT & RAIN GAUGE
    # =========================================================================
    print("\n" + "=" * 78)
    print("5. S04 SHIELD REPAINT (PRE/POST MAR 15) & DAILY RAIN (ALL 8 STATIONS)")
    print("=" * 78)
    s04_temp_comp = {}
    if "temp_c" in panels and "ghi_wm2" in panels and "S04" in panels["temp_c"]:
        t_p = panels["temp_c"]
        ghi_p = panels["ghi_wm2"]
        # Exclude S01 (high altitude) and S04 from peer baseline for clean foothills comparison
        peers = [s for s in stations if s not in {"S01", "S04"}]
        net_t = t_p[peers].median(axis=1)
        diff_t = t_p["S04"] - net_t
        cutoff = pd.Timestamp("2025-03-15 00:00:00+00:00")

        for period_name, p_mask in [("pre_mar15", full_grid < cutoff), ("post_mar15", full_grid >= cutoff)]:
            sunny = p_mask & (ghi_p["S04"] > 500.0)
            night = p_mask & (ghi_p["S04"] == 0.0)
            s_med = float(diff_t.loc[sunny].median()) if diff_t.loc[sunny].notna().any() else np.nan
            n_med = float(diff_t.loc[night].median()) if diff_t.loc[night].notna().any() else np.nan
            s04_temp_comp[period_name] = {"sunny_med_diff_c": round(s_med, 3), "night_med_diff_c": round(n_med, 3)}
            print(f"  S04 - peers [{period_name:<10}] | sunny (GHI>500): {s_med:+.3f} C | night (GHI==0): {n_med:+.3f} C")

    daily_rain_dict = {}
    if "rain_mm" in panels:
        r_p = panels["rain_mm"]
        daily_rain = r_p.groupby(r_p.index.date).sum(min_count=1)
        wet_days = daily_rain[daily_rain.fillna(0.0).max(axis=1) > 0.0]
        print(f"\n  Daily total rain (mm) across all stations ({len(wet_days)} wet days):")
        print(wet_days.round(2).to_string())
        daily_rain_dict = {
            str(idx): {st: (None if pd.isna(v) else round(float(v), 2)) for st, v in row.items()}
            for idx, row in wet_days.iterrows()
        }
    report["s04"] = {"temp_shield_comparison": s04_temp_comp, "daily_rain_wet_days_mm": daily_rain_dict}

    # =========================================================================
    # 6. S05 HUMIDITY EXACT EXCURSION BOUNDS (MAR 7-11)
    # =========================================================================
    print("\n" + "=" * 78)
    print("6. S05 HUMIDITY (rh_pct) EXACT EXCURSION BOUNDS")
    print("=" * 78)
    s05_rep = {}
    if "rh_pct" in panels and "S05" in panels["rh_pct"]:
        rh_s05 = panels["rh_pct"]["S05"]
        peer_rh = panels["rh_pct"].drop(columns=["S05"]).median(axis=1)
        mar6_12 = rh_s05.loc["2025-03-06 00:00:00+00:00":"2025-03-12 00:00:00+00:00"]
        ge100 = mar6_12[mar6_12 >= 100.0]
        gt100 = mar6_12[mar6_12 > 100.0]
        excursion_spans = []
        for s_ts, e_ts, steps in contiguous_spans(mar6_12 >= 100.0, min_len=3):
            excursion_spans.append({
                "start_utc": s_ts.strftime("%Y-%m-%d %H:%M"),
                "end_utc": e_ts.strftime("%Y-%m-%d %H:%M"),
                "steps": steps,
                "max_rh": float(mar6_12.loc[s_ts:e_ts].max()),
                "peer_med_rh": round(float(peer_rh.loc[s_ts:e_ts].median()), 2),
            })
            print(
                f"  RH >= 100% span | {s_ts.strftime('%Y-%m-%d %H:%M')} -> {e_ts.strftime('%Y-%m-%d %H:%M')} "
                f"({steps} steps, max={mar6_12.loc[s_ts:e_ts].max():.1f}%, peer_med={peer_rh.loc[s_ts:e_ts].median():.1f}%)"
            )
        s05_rep["rh_ge_100_spans_mar6_12"] = excursion_spans
        if not gt100.empty:
            s05_rep["first_gt_100_utc"] = gt100.index[0].strftime("%Y-%m-%d %H:%M")
            s05_rep["last_gt_100_utc"] = gt100.index[-1].strftime("%Y-%m-%d %H:%M")
            print(f"  Strictly > 100% bounds: {s05_rep['first_gt_100_utc']} -> {s05_rep['last_gt_100_utc']} ({len(gt100)} rows)")
        if not ge100.empty:
            s05_rep["first_ge_100_utc"] = ge100.index[0].strftime("%Y-%m-%d %H:%M")
            s05_rep["last_ge_100_utc"] = ge100.index[-1].strftime("%Y-%m-%d %H:%M")
    report["s05"] = s05_rep

    # =========================================================================
    # 7. S07 ANEMOMETER SWAP: 10-MIN MAR 26 TRANSITION & POST-SWAP SLOPE
    # =========================================================================
    print("\n" + "=" * 78)
    print("7. S07 ANEMOMETER SWAP (10-MIN MAR 26 WINDOW & POST-SWAP SLOPE)")
    print("=" * 78)
    s07_info = {}
    if "wind_kmh" in panels and "S07" in panels["wind_kmh"]:
        ws_p = panels["wind_kmh"]
        peers_w = [s for s in stations if s not in {"S01", "S07"}]
        net_ws = ws_p[peers_w].median(axis=1)
        win26 = pd.DataFrame({
            "S07": ws_p["S07"],
            "peer_med": net_ws,
            "ratio": ws_p["S07"] / net_ws.replace(0, np.nan),
        }).loc["2025-03-26 14:00:00+00:00":"2025-03-26 19:00:00+00:00"]
        print("  10-min S07 vs peer_med on 2025-03-26 (14:00-19:00 UTC):")
        print(win26.round(3).to_string())

        cutoff_pre = pd.Timestamp("2025-03-26 15:00:00+00:00")
        cutoff_post = pd.Timestamp("2025-03-26 18:00:00+00:00")
        valid_pre = (ws_p.index < cutoff_pre) & (net_ws > 5.0) & ws_p["S07"].notna()
        valid_post = (ws_p.index >= cutoff_post) & (net_ws > 5.0) & ws_p["S07"].notna()

        pre_med_ratio = float((ws_p["S07"] / net_ws).loc[valid_pre].median())
        post_med_ratio = float((ws_p["S07"] / net_ws).loc[valid_post].median())

        # Through-origin OLS slope and full OLS regression for post-swap linearity check
        x_post = net_ws.loc[valid_post].to_numpy()
        y_post = ws_p["S07"].loc[valid_post].to_numpy()
        slope_origin = float(np.dot(x_post, y_post) / np.dot(x_post, x_post)) if len(x_post) > 0 else np.nan
        lin = stats.linregress(x_post, y_post) if len(x_post) > 2 else None

        s07_info = {
            "pre_median_ratio": round(pre_med_ratio, 4),
            "post_median_ratio": round(post_med_ratio, 4),
            "post_slope_through_origin": round(slope_origin, 4),
            "post_ols_slope": round(float(lin.slope), 4) if lin else None,
            "post_ols_intercept": round(float(lin.intercept), 4) if lin else None,
            "post_ols_r2": round(float(lin.rvalue ** 2), 4) if lin else None,
            "ref_ms_to_kmh_factor": round(1.0 / 3.6, 4),
            "mar26_14_19_10min": {
                ts.strftime("%Y-%m-%d %H:%M"): {
                    "s07": None if pd.isna(r["S07"]) else round(float(r["S07"]), 2),
                    "peer_med": None if pd.isna(r["peer_med"]) else round(float(r["peer_med"]), 2),
                    "ratio": None if pd.isna(r["ratio"]) else round(float(r["ratio"]), 3),
                }
                for ts, r in win26.iterrows()
            },
        }
        print(
            f"\n  Pre median ratio={pre_med_ratio:.4f} | Post median ratio={post_med_ratio:.4f} | "
            f"OLS slope={s07_info['post_ols_slope']}, intercept={s07_info['post_ols_intercept']}, "
            f"R^2={s07_info['post_ols_r2']} (note: 1/3.6 = 0.2778)"
        )
    report["s07"] = s07_info

    # =========================================================================
    # 8. S01 DAILY SNOW WINDOWS & FULL-PERIOD FLATLINE/DROPOUT CHECK
    # =========================================================================
    print("\n" + "=" * 78)
    print("8. S01 DAILY CHECK (MAR 1-4 & MAR 29-APR 11) + S01 FLATLINES")
    print("=" * 78)
    s01_daily_rows = []
    if "S01" in stations:
        peers_no_s01 = [s for s in stations if s != "S01"]
        ghi_peers = panels["ghi_wm2"][peers_no_s01].median(axis=1)
        temp_peers = panels["temp_c"][peers_no_s01].median(axis=1)
        wind_peers = panels["wind_kmh"][peers_no_s01].median(axis=1)
        rain_peers = panels["rain_mm"][peers_no_s01].median(axis=1)

        dates_to_check = (
            list(pd.date_range("2025-03-01", "2025-03-04", freq="D").date)
            + list(pd.date_range("2025-03-29", "2025-04-11", freq="D").date)
        )
        print(
            f"  {'Date':<10} | {'S01_GHI':>7} {'Peer_GHI':>8} {'GHI_rat':>7} | "
            f"{'S01_Ws':>6} {'Peer_Ws':>7} | {'S01_T':>6} {'dT':>6} | {'S01_Rn':>6} {'Peer_Rn':>7}"
        )
        for d in dates_to_check:
            d_mask = full_grid.date == d
            day_ghi = d_mask & (ghi_peers > 50.0)
            s_ghi = float(panels["ghi_wm2"]["S01"].loc[day_ghi].median()) if day_ghi.any() else np.nan
            p_ghi = float(ghi_peers.loc[day_ghi].median()) if day_ghi.any() else np.nan
            g_rat = s_ghi / p_ghi if (pd.notna(s_ghi) and pd.notna(p_ghi) and p_ghi > 0) else np.nan

            s_ws = float(panels["wind_kmh"]["S01"].loc[d_mask].median())
            p_ws = float(wind_peers.loc[d_mask].median())
            s_t = float(panels["temp_c"]["S01"].loc[d_mask].median())
            dt_val = float((panels["temp_c"]["S01"] - temp_peers).loc[d_mask].median())
            s_rn = float(panels["rain_mm"]["S01"].loc[d_mask].sum())
            p_rn = float(rain_peers.loc[d_mask].sum())

            row_rec = {
                "date": str(d),
                "s01_day_ghi_med": round(s_ghi, 1),
                "peer_day_ghi_med": round(p_ghi, 1),
                "day_ghi_ratio": round(g_rat, 3) if pd.notna(g_rat) else None,
                "s01_wind_med": round(s_ws, 2),
                "peer_wind_med": round(p_ws, 2),
                "s01_temp_med": round(s_t, 2),
                "temp_diff_vs_peers": round(dt_val, 2),
                "s01_rain_sum": round(s_rn, 2),
                "peer_rain_sum": round(p_rn, 2),
            }
            s01_daily_rows.append(row_rec)
            print(
                f"  {str(d):<10} | {s_ghi:7.1f} {p_ghi:8.1f} {g_rat:7.3f} | "
                f"{s_ws:6.1f} {p_ws:7.1f} | {s_t:+6.1f} {dt_val:+6.1f} | {s_rn:6.1f} {p_rn:7.1f}"
            )

        # Check S01 for any active flatlines across all 6 weeks
        s01_flats = []
        for ch in CANONICAL_CHANNELS:
            if ch not in panels or ch == "rain_mm":
                continue
            s = panels[ch]["S01"]
            fl = s.notna() & (s.diff().abs() < 1e-9)
            for s_ts, e_ts, r_diff in contiguous_spans(fl, min_len=5):
                rs = s_ts - pd.Timedelta(minutes=10)
                val = float(s.loc[rs])
                if ch == "ghi_wm2" and val == 0.0 and float((ghi_peers.loc[rs:e_ts] > 50.0).mean()) < 0.2:
                    continue
                s01_flats.append({
                    "channel": ch,
                    "start_utc": rs.strftime("%Y-%m-%d %H:%M"),
                    "end_utc": e_ts.strftime("%Y-%m-%d %H:%M"),
                    "steps": int(r_diff + 1),
                    "val": val,
                })
        print(f"\n  S01 active flatlines (>=6 steps, excl. dry rain & night GHI): {len(s01_flats)}")
        for item in s01_flats[:20]:
            print(f"    - {item['channel']:<12} {item['start_utc']} -> {item['end_utc']} ({item['steps']} steps, val={item['val']})")
        report["s01"] = {"daily_snow_check": s01_daily_rows, "active_flatlines_ge_6": s01_flats}

    # =========================================================================
    # 9. HIGH-WIND WIND_DIR_DEG BIAS CHECK (ALL 8 STATIONS, WIND > 15 KM/H)
    # =========================================================================
    print("\n" + "=" * 78)
    print("9. HIGH-WIND WIND_DIR_DEG CIRCULAR MEDIAN OFFSET (wind_kmh > 15 km/h)")
    print("=" * 78)
    wdir_summary = {}
    if "wind_dir_deg" in panels and "wind_kmh" in panels:
        wd_p = panels["wind_dir_deg"]
        ws_p = panels["wind_kmh"]
        # Vector mean wind direction across network per timestamp
        rad = np.deg2rad(wd_p)
        net_wd = (np.rad2deg(np.arctan2(np.sin(rad).mean(axis=1), np.cos(rad).mean(axis=1))) + 360.0) % 360.0
        for st in stations:
            hi_w = (ws_p[st] > 15.0) & wd_p[st].notna() & net_wd.notna()
            cdiff = circular_diff_deg(wd_p[st].loc[hi_w], net_wd.loc[hi_w])
            med_deg = float(cdiff.median()) if not cdiff.empty else np.nan
            iqr_deg = float(cdiff.quantile(0.75) - cdiff.quantile(0.25)) if not cdiff.empty else np.nan
            wdir_summary[st] = {
                "n_high_wind_steps": int(hi_w.sum()),
                "circ_median_offset_deg": round(med_deg, 1) if pd.notna(med_deg) else None,
                "iqr_deg": round(iqr_deg, 1) if pd.notna(iqr_deg) else None,
            }
            print(f"  {st} | n={int(hi_w.sum()):>4} steps (ws>15) | circ_med_offset={med_deg:+6.1f} deg | IQR={iqr_deg:5.1f} deg")
    report["high_wind_dir_check"] = wdir_summary

    # =========================================================================
    # 10. SAVE PLOTS & JSON
    # =========================================================================
    save_channel_plots(panels, stations, args.out_dir)
    out_json = args.out_dir / "deep_parsing_report.json"
    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved JSON report to {out_json} and stacked plots to {args.out_dir / 'plots'}")


if __name__ == "__main__":
    main()