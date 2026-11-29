#!/usr/bin/env python3
"""
Automated weather-network data quality checker.

Usage:
    python check.py <path-to-data-pack>

Writes flags.csv into the current working directory with columns:
    station_id,channel,start_utc,end_utc,issue,action,note
"""
from __future__ import annotations

import argparse
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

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

REQUIRED_FLAG_COLS = [
    "station_id", "channel", "start_utc", "end_utc", "issue", "action", "note",
]


# ---------------------------------------------------------------------------
# Basic parsing & math utilities
# ---------------------------------------------------------------------------

def fmt_utc(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%d %H:%M")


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


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def to_sea_level_pressure(p_hpa: pd.Series, elev_m: float) -> pd.Series:
    """Standard-atmosphere hypsometric adjustment to sea-level pressure."""
    factor = (1.0 - (0.0065 * elev_m) / 288.15) ** (-5.25588)
    return p_hpa * factor


def contiguous_spans(mask: pd.Series, min_len: int = 1) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    if mask.empty or not mask.any():
        return []
    m = mask.fillna(False).astype(bool)
    grp = (m != m.shift()).cumsum()
    spans: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []
    for _, seg in m.groupby(grp):
        if bool(seg.iloc[0]) and len(seg) >= min_len:
            spans.append((seg.index[0], seg.index[-1], int(len(seg))))
    return spans


def best_l1_changepoint(values: np.ndarray, min_side: int) -> tuple[int, float, float, float] | None:
    """
    Find split index k minimizing piecewise-constant L1 error.
    Returns (k, pre_median, post_median, relative_l1_reduction).
    """
    n = len(values)
    if n < 2 * min_side:
        return None
    full_med = float(np.median(values))
    full_l1 = float(np.abs(values - full_med).sum())
    if full_l1 <= 1e-9:
        return None

    best_k = -1
    best_l1 = full_l1
    best_pre = full_med
    best_post = full_med

    for k in range(min_side, n - min_side + 1):
        pre = values[:k]
        post = values[k:]
        m1 = float(np.median(pre))
        m2 = float(np.median(post))
        err = float(np.abs(pre - m1).sum() + np.abs(post - m2).sum())
        if err < best_l1:
            best_l1 = err
            best_k = k
            best_pre = m1
            best_post = m2

    if best_k < 0:
        return None
    reduction = (full_l1 - best_l1) / full_l1
    return best_k, best_pre, best_post, reduction


# ---------------------------------------------------------------------------
# NMEA 0183 parsing
# ---------------------------------------------------------------------------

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
    return -dec if hemi_s in {"S", "W"} else dec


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
                2000 + int(ddmmyy[4:6]), int(ddmmyy[2:4]), int(ddmmyy[0:2]),
                hh, mm, sec, micro, tzinfo=timezone.utc,
            )
        except ValueError:
            pass
    if ref_dt is not None:
        return datetime(ref_dt.year, ref_dt.month, ref_dt.day, hh, mm, sec, micro, tzinfo=timezone.utc)
    return None


def parse_nmea_file(nmea_path: Path) -> pd.DataFrame:
    cols = ["line_no", "logger_dt", "cs_ok", "malformed", "fix_ok", "lat", "lon", "alt_m", "offset_s"]
    if not nmea_path.exists():
        return pd.DataFrame(columns=cols)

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
                    "malformed": True, "fix_ok": False, "lat": np.nan,
                    "lon": np.nan, "alt_m": np.nan, "offset_s": np.nan,
                })
                continue

            prefix = line[: m.start()].rstrip(",")
            logger_dt = pd.to_datetime(prefix, errors="coerce", utc=True) if prefix else pd.NaT
            sentence = m.group("sentence")
            cs_ok = verify_checksum(sentence, m.group("cs"))
            parts = sentence.split(",")
            mtype = parts[0][-3:].upper()

            fix_ok = False
            lat, lon, alt_m = np.nan, np.nan, np.nan
            gps_dt = None
            malformed = False

            if cs_ok:
                ref_py = logger_dt.to_pydatetime() if pd.notna(logger_dt) else None
                if mtype == "RMC":
                    if len(parts) <= 9:
                        malformed = True
                    else:
                        plat = parse_nmea_coord(parts[3], parts[4])
                        plon = parse_nmea_coord(parts[5], parts[6])
                        gps_dt = parse_gps_utc(parts[1], ref_py, parts[9])
                        if parts[2].strip().upper() == "A" and plat is not None and plon is not None:
                            fix_ok = True
                            lat, lon = plat, plon
                elif mtype == "GGA":
                    if len(parts) <= 9:
                        malformed = True
                    else:
                        fq = parts[6].strip()
                        fix_q = int(fq) if fq.isdigit() else 0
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
            if cs_ok and fix_ok and pd.notna(logger_dt) and gps_dt is not None:
                diff = (logger_dt.to_pydatetime() - gps_dt).total_seconds()
                if diff > 43200:
                    diff -= 86400
                elif diff < -43200:
                    diff += 86400
                offset_s = diff

            records.append({
                "line_no": line_no, "logger_dt": logger_dt, "cs_ok": cs_ok,
                "malformed": malformed, "fix_ok": fix_ok, "lat": lat,
                "lon": lon, "alt_m": alt_m, "offset_s": offset_s,
            })

    return pd.DataFrame(records) if records else pd.DataFrame(columns=cols)


def extract_clock_shift_spans(nmea_df: pd.DataFrame, min_shift_s: float = 60.0) -> list[dict]:
    if nmea_df.empty or not nmea_df["offset_s"].notna().any():
        return []
    valid = nmea_df.dropna(subset=["logger_dt", "offset_s"]).sort_values("logger_dt")
    flagged = valid[valid["offset_s"].abs() > min_shift_s].copy()
    if flagged.empty:
        return []

    # Bridge up to 6 hours of missing GPS fixes as long as offset stays within +/-30s
    new_grp = (flagged["offset_s"].diff().abs() > 30.0) | (flagged["logger_dt"].diff() > pd.Timedelta(hours=6))
    spans = []
    for _, seg in flagged.groupby(new_grp.cumsum()):
        if len(seg) < 2:
            continue
        raw_med = float(seg["offset_s"].median())
        # Snap near-exact 5-minute multiples (e.g. -21599s -> -21600s)
        rounded_s = round(raw_med / 300.0) * 300.0
        if abs(raw_med - rounded_s) <= 15.0:
            clean_off_s = rounded_s
        else:
            clean_off_s = raw_med
        spans.append({
            "logger_start": seg["logger_dt"].iloc[0],
            "logger_end": seg["logger_dt"].iloc[-1],
            "offset_s": clean_off_s,
            "raw_median_s": raw_med,
            "count": int(len(seg)),
        })
    return spans


# ---------------------------------------------------------------------------
# Pack discovery & schema resolution
# ---------------------------------------------------------------------------

def load_station_metadata(pack_dir: Path) -> pd.DataFrame:
    for name in ["stations.csv", "metadata.csv"]:
        p = pack_dir / name
        if p.is_file():
            df = pd.read_csv(p)
            id_col = next((c for c in df.columns if "station" in c.lower() or c.lower() == "id"), None)
            if id_col:
                df["station_id"] = df[id_col].map(normalize_station_id)
                return df.set_index("station_id")
    return pd.DataFrame()


def discover_station_csvs(pack_dir: Path) -> list[Path]:
    data_dir = pack_dir / "data"
    candidates = sorted(data_dir.glob("*.csv")) if data_dir.is_dir() else sorted(pack_dir.rglob("*.csv"))
    return [
        p for p in candidates
        if p.is_file()
        and not p.name.startswith(".")
        and not any(k in p.stem.lower() for k in ["station", "note", "log", "maint", "flag", "meta", "summary"])
    ]


def infer_station_id(csv_path: Path, df: pd.DataFrame) -> str:
    for c in df.columns:
        if c.lower().strip() in {"station_id", "station", "stn_id", "node_id", "site_id", "device_id"}:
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
    return col_map


def infer_grid_freq(dt_list: list[pd.Series]) -> pd.Timedelta:
    all_dt = pd.concat(dt_list, ignore_index=True).dropna().sort_values().drop_duplicates()
    if len(all_dt) < 2:
        return pd.Timedelta(minutes=10)
    diffs = all_dt.diff().dropna()
    diffs = diffs[diffs > pd.Timedelta(seconds=0)]
    if diffs.empty:
        return pd.Timedelta(minutes=10)
    med = diffs.median()
    return med if pd.Timedelta(seconds=60) <= med <= pd.Timedelta(hours=2) else pd.Timedelta(minutes=10)


# ---------------------------------------------------------------------------
# Stage 1: Time-axis repair (clock shifts & exact duplicates)
# ---------------------------------------------------------------------------

def repair_station_timeline(
    st: str,
    raw_df: pd.DataFrame,
    t_col: str,
    ch_cols: list[str],
    nmea_shifts: list[dict],
    grid_freq: pd.Timedelta,
    add_flag,
) -> pd.DataFrame:
    """
    Repairs clock jumps and duplicate rows in memory so downstream sensor QC
    never emits false cascading errors.
    """
    df = raw_df.copy().reset_index(drop=True)
    dt = parse_utc_series(df[t_col])
    valid_mask = dt.notna()
    df = df.loc[valid_mask].reset_index(drop=True)
    dt = dt.loc[valid_mask].reset_index(drop=True)
    df["_dt"] = dt

    # 1. Clock shift detection & in-memory alignment using NMEA offset + file-order jump
    for sp in nmea_shifts:
        off_s = sp["offset_s"]
        off_td = pd.Timedelta(seconds=off_s)
        off_h = off_s / 3600.0
        nmea_start = sp["logger_start"]
        nmea_end = sp["logger_end"]

        shifted_idx = None
        if off_s < 0:
            # Clock jumped backward: locate the exact backward step in file order
            diffs = df["_dt"].diff()
            back_jumps = df.index[diffs < -pd.Timedelta(minutes=30)].tolist()
            candidates = [
                i for i in back_jumps
                if abs((df.loc[i, "_dt"] - nmea_start).total_seconds()) <= 12 * 3600
            ]
            if candidates:
                start_i = candidates[0]
                end_candidates = df.index[
                    (df.index > start_i)
                    & (diffs > pd.Timedelta(seconds=abs(off_s) * 0.7))
                ].tolist()
                end_i = end_candidates[0] - 1 if end_candidates else len(df) - 1
                shifted_idx = df.index[(df.index >= start_i) & (df.index <= end_i)]

        if shifted_idx is None:
            # Fallback if clock jumped forward or file was pre-sorted
            shifted_idx = df.index[
                (df["_dt"] >= nmea_start - pd.Timedelta(hours=1))
                & (df["_dt"] <= nmea_end + pd.Timedelta(hours=1))
            ]

        if len(shifted_idx) > 0:
            raw_start = df.loc[shifted_idx[0], "_dt"]
            raw_end = df.loc[shifted_idx[-1], "_dt"]
            # True UTC = logger_ts - (logger_ts - gps_utc)
            df.loc[shifted_idx, "_dt"] = df.loc[shifted_idx, "_dt"] - off_td
            true_start = df.loc[shifted_idx[0], "_dt"]
            true_end = df.loc[shifted_idx[-1], "_dt"]
            sign_fix = "+" if (-off_h) >= 0 else ""
            add_flag(
                station_id=st,
                channel="all",
                start_ts=true_start,
                end_ts=true_end,
                issue=f"logger clock shifted by {off_h:+.1f} h",
                action="correct",
                note=(
                    f"GPS NMEA timestamps show logger clock offset of {sp['raw_median_s']:+.0f} s "
                    f"across {sp['count']} fixes (raw file {fmt_utc(raw_start)} to {fmt_utc(raw_end)}); "
                    f"add {sign_fix}{-off_h:.1f} h to all rows from the backward jump onward."
                ),
            )

    # 2. Check remaining duplicate timestamps after clock repair
    df["_grid"] = df["_dt"].dt.round(grid_freq)
    dup_mask = df["_grid"].duplicated(keep=False)
    if dup_mask.any():
        dup_df = df.loc[dup_mask]
        dup_ts_vals = sorted(dup_df["_grid"].unique())
        identical_cnt = 0
        differing_cnt = 0
        valid_ch = [c for c in ch_cols if c in df.columns]

        for _, grp in dup_df.groupby("_grid"):
            sub = grp[valid_ch].apply(pd.to_numeric, errors="coerce")
            r0 = sub.iloc[0]
            same = True
            for i in range(1, len(sub)):
                ri = sub.iloc[i]
                if not ((r0.isna() & ri.isna()) | np.isclose(r0.fillna(0.0), ri.fillna(0.0), atol=1e-6)).all():
                    same = False
                    break
            if same:
                identical_cnt += 1
            else:
                differing_cnt += 1

        if differing_cnt == 0 and identical_cnt > 0:
            add_flag(
                station_id=st,
                channel="all",
                start_ts=dup_ts_vals[0],
                end_ts=dup_ts_vals[-1],
                issue="exact duplicate timestamps replayed",
                action="correct",
                note=(
                    f"{identical_cnt} timestamps between {fmt_utc(dup_ts_vals[0])} and {fmt_utc(dup_ts_vals[-1])} "
                    f"are repeated identically across all channels; drop exact duplicate rows."
                ),
            )
        elif differing_cnt > 0:
            add_flag(
                station_id=st,
                channel="all",
                start_ts=dup_ts_vals[0],
                end_ts=dup_ts_vals[-1],
                issue="conflicting duplicate timestamps",
                action="exclude",
                note=(
                    f"{differing_cnt} duplicated timestamps contain conflicting sensor values without a matching GPS clock shift."
                ),
            )

    df = df.sort_values("_dt").drop_duplicates(subset=["_grid"], keep="first").set_index("_grid")
    return df


# ---------------------------------------------------------------------------
# Main QC pipeline
# ---------------------------------------------------------------------------

def run_checker(pack_dir: Path, out_csv: Path) -> pd.DataFrame:
    if not pack_dir.exists():
        raise SystemExit(f"Data pack directory not found: {pack_dir}")

    meta_df = load_station_metadata(pack_dir)
    csv_files = discover_station_csvs(pack_dir)
    if not csv_files:
        raise SystemExit(f"No station CSV files found under {pack_dir}")

    raw_dfs: dict[str, pd.DataFrame] = {}
    t_cols: dict[str, str] = {}
    ch_maps: dict[str, dict[str, str]] = {}

    for p in csv_files:
        df = pd.read_csv(p, low_memory=False)
        t_col = resolve_time_col(df)
        if t_col is None:
            continue
        st = infer_station_id(p, df)
        raw_dfs[st] = df
        t_cols[st] = t_col
        ch_maps[st] = resolve_channel_map(df, t_col)

    if not raw_dfs:
        raise SystemExit("No station CSVs with parseable timestamps found.")

    stations = sorted(raw_dfs.keys())
    grid_freq = infer_grid_freq([parse_utc_series(raw_dfs[st][t_cols[st]]) for st in stations])
    steps_per_hour = max(1, int(round(pd.Timedelta(hours=1) / grid_freq)))
    steps_per_day = max(1, int(round(pd.Timedelta(days=1) / grid_freq)))

    # Parse NMEA logs
    gps_dir = pack_dir / "gps"
    nmea_dfs: dict[str, pd.DataFrame] = {}
    for st in stations:
        nmea_path = gps_dir / f"{st}.nmea"
        if not nmea_path.exists() and gps_dir.is_dir():
            alt = list(gps_dir.glob(f"{st}*.nmea"))
            if alt:
                nmea_path = alt[0]
        nmea_dfs[st] = parse_nmea_file(nmea_path)

    flags: list[dict] = []

    def add_flag(
        station_id: str,
        channel: str,
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        issue: str,
        action: str,
        note: str,
    ) -> None:
        flags.append({
            "station_id": station_id,
            "channel": channel,
            "start_utc": fmt_utc(start_ts),
            "end_utc": fmt_utc(end_ts),
            "issue": issue,
            "action": action,
            "note": note,
        })

    # Stage 1: Repair timelines in memory & build aligned grid
    indexed_dfs: dict[str, pd.DataFrame] = {}
    for st in stations:
        shifts = extract_clock_shift_spans(nmea_dfs[st])
        indexed_dfs[st] = repair_station_timeline(
            st=st,
            raw_df=raw_dfs[st],
            t_col=t_cols[st],
            ch_cols=list(ch_maps[st].values()),
            nmea_shifts=shifts,
            grid_freq=grid_freq,
            add_flag=add_flag,
        )

    start_grid = min(d.index.min() for d in indexed_dfs.values())
    end_grid = max(d.index.max() for d in indexed_dfs.values())
    full_grid = pd.date_range(start_grid, end_grid, freq=grid_freq, tz="UTC")

    all_channels = sorted({ch for st in stations for ch in ch_maps[st]})
    panels: dict[str, pd.DataFrame] = {}
    for ch in all_channels:
        col_map = {}
        for st in stations:
            actual_c = ch_maps[st].get(ch)
            if actual_c and actual_c in indexed_dfs[st].columns:
                col_map[st] = pd.to_numeric(indexed_dfs[st][actual_c].reindex(full_grid), errors="coerce")
            else:
                col_map[st] = pd.Series(np.nan, index=full_grid, dtype=float)
        panels[ch] = pd.DataFrame(col_map, index=full_grid)

    # -----------------------------------------------------------------------
    # Stage 1B: Metadata vs GPS coordinate/elevation audit & NMEA health
    # -----------------------------------------------------------------------
    verified_elev: dict[str, float] = {}
    bad_nmea_rates: dict[str, tuple[int, int, float]] = {}

    for st in stations:
        ndf = nmea_dfs[st]
        gps_lat = float(ndf["lat"].dropna().median()) if not ndf.empty and ndf["lat"].notna().any() else np.nan
        gps_lon = float(ndf["lon"].dropna().median()) if not ndf.empty and ndf["lon"].notna().any() else np.nan
        gps_alt = float(ndf["alt_m"].dropna().median()) if not ndf.empty and ndf["alt_m"].notna().any() else np.nan

        meta_lat = meta_lon = meta_elev = np.nan
        if not meta_df.empty and st in meta_df.index:
            row = meta_df.loc[st]
            for c in meta_df.columns:
                cl = c.lower()
                if cl in {"lat", "latitude"}:
                    meta_lat = float(row[c])
                elif cl in {"lon", "lng", "longitude"}:
                    meta_lon = float(row[c])
                elif "elev" in cl or "alt" in cl:
                    meta_elev = float(row[c])

        if math.isfinite(gps_alt):
            verified_elev[st] = gps_alt
        elif math.isfinite(meta_elev):
            verified_elev[st] = meta_elev

        if math.isfinite(meta_lat) and math.isfinite(meta_lon) and math.isfinite(gps_lat) and math.isfinite(gps_lon):
            dist_km = haversine_km(meta_lat, meta_lon, gps_lat, gps_lon)
            if dist_km > 0.5:
                add_flag(
                    station_id=st,
                    channel="metadata",
                    start_ts=start_grid,
                    end_ts=end_grid,
                    issue="wrong station coordinates in metadata",
                    action="correct",
                    note=(
                        f"Metadata coordinates ({meta_lat:.4f}, {meta_lon:.4f}) differ from stable GPS median "
                        f"({gps_lat:.4f}, {gps_lon:.4f}) by {dist_km:.1f} km; replace metadata lat/lon with GPS median."
                    ),
                )

        if math.isfinite(meta_elev) and math.isfinite(gps_alt) and abs(meta_elev - gps_alt) > 50.0:
            add_flag(
                station_id=st,
                channel="metadata",
                start_ts=start_grid,
                end_ts=end_grid,
                issue="wrong station elevation in metadata",
                action="correct",
                note=(
                    f"Metadata elevation {meta_elev:.0f} m differs from GPS median altitude {gps_alt:.0f} m "
                    f"by {abs(meta_elev - gps_alt):.0f} m; replace metadata elevation with {gps_alt:.0f} m."
                ),
            )

        if not ndf.empty:
            n_bad = int(((~ndf["cs_ok"]) | ndf["malformed"]).sum())
            n_tot = len(ndf)
            bad_nmea_rates[st] = (n_bad, n_tot, n_bad / max(n_tot, 1))

    if bad_nmea_rates:
        peer_med_rate = float(np.median([v[2] for v in bad_nmea_rates.values()]))
        for st, (n_bad, n_tot, rate) in bad_nmea_rates.items():
            if n_bad >= 15 and rate > max(0.015, 3.0 * peer_med_rate):
                add_flag(
                    station_id=st,
                    channel="metadata",
                    start_ts=start_grid,
                    end_ts=end_grid,
                    issue="elevated GPS checksum corruption",
                    action="exclude",
                    note=(
                        f"{n_bad}/{n_tot} NMEA sentences ({rate * 100:.1f}%) failed checksum vs "
                        f"{peer_med_rate * 100:.1f}% network median; discard invalid GPS frames and inspect serial wiring."
                    ),
                )

    # -----------------------------------------------------------------------
    # Stage 1C: Missing telemetry outages (>= 1 hour across all channels)
    # -----------------------------------------------------------------------
    outage_masks: dict[str, pd.Series] = {}
    for st in stations:
        all_na = pd.DataFrame({ch: panels[ch][st].isna() for ch in all_channels}, index=full_grid).all(axis=1)
        outage_masks[st] = all_na
        for s_ts, e_ts, steps in contiguous_spans(all_na, min_len=steps_per_hour):
            hrs = steps / steps_per_hour
            add_flag(
                station_id=st,
                channel="all",
                start_ts=s_ts,
                end_ts=e_ts,
                issue="telemetry outage",
                action="exclude",
                note=f"All sensor channels missing for {steps} consecutive intervals ({hrs:.1f} h).",
            )

    # -----------------------------------------------------------------------
    # Stage 2A: Elevation-normalized physics baselines & high-altitude KEEP
    # -----------------------------------------------------------------------
    slp_panel = pd.DataFrame(index=full_grid, columns=stations, dtype=float)
    if "pressure_hpa" in panels:
        for st in stations:
            if st in verified_elev:
                slp_panel[st] = to_sea_level_pressure(panels["pressure_hpa"][st], verified_elev[st])
            else:
                slp_panel[st] = panels["pressure_hpa"][st]

    high_alt_stations: set[str] = set()
    if verified_elev:
        med_elev = float(np.median(list(verified_elev.values())))
        for st in stations:
            elev = verified_elev.get(st)
            if elev is None or abs(elev - med_elev) < 600.0:
                continue
            high_alt_stations.add(st)
            peers = [s for s in stations if s != st]
            if not peers:
                continue

            if "pressure_hpa" in panels:
                raw_diff = float((panels["pressure_hpa"][st] - panels["pressure_hpa"][peers].median(axis=1)).median())
                slp_diff = float((slp_panel[st] - slp_panel[peers].median(axis=1)).median())
                if abs(raw_diff) > 40.0 and abs(slp_diff) < 12.0:
                    add_flag(
                        station_id=st,
                        channel="pressure_hpa",
                        start_ts=start_grid,
                        end_ts=end_grid,
                        issue="high-elevation pressure offset",
                        action="keep",
                        note=(
                            f"Station pressure averages {raw_diff:+.1f} hPa vs peers due to {elev:.0f} m elevation "
                            f"(verified by GPS); sea-level adjusted pressure agrees within {slp_diff:+.1f} hPa."
                        ),
                    )

            if "temp_c" in panels:
                raw_tdiff = float((panels["temp_c"][st] - panels["temp_c"][peers].median(axis=1)).median())
                expected_lapse = -0.0065 * (elev - med_elev)
                if abs(raw_tdiff) > 6.0 and abs(raw_tdiff - expected_lapse) < 4.0:
                    add_flag(
                        station_id=st,
                        channel="temp_c",
                        start_ts=start_grid,
                        end_ts=end_grid,
                        issue="high-elevation cold offset",
                        action="keep",
                        note=(
                            f"Temperature averages {raw_tdiff:+.1f} C vs peers, consistent with standard lapse rate "
                            f"({expected_lapse:+.1f} C expected at {elev:.0f} m vs {med_elev:.0f} m peer median)."
                        ),
                    )

    # -----------------------------------------------------------------------
    # Stage 2B: Spikes, physical bounds, and saturated RH excursions
    # -----------------------------------------------------------------------
    rh_flagged_mask: dict[str, pd.Series] = {st: pd.Series(False, index=full_grid) for st in stations}

    for st in stations:
        peers = [s for s in stations if s != st]

        # 1. Temperature spikes & out-of-range
        if "temp_c" in panels:
            s = panels["temp_c"][st]
            peer_med = panels["temp_c"][peers].median(axis=1) if peers else pd.Series(np.nan, index=full_grid)
            roll_med = s.rolling(7, center=True, min_periods=3).median()
            peer_roll = peer_med.rolling(7, center=True, min_periods=3).median()

            out_bounds = (s < -50.0) | (s > 60.0)
            iso_spike = ((s - roll_med).abs() > 15.0) & ((peer_med - peer_roll).abs().fillna(0.0) < 5.0)
            bad_t = (out_bounds | iso_spike).fillna(False)

            for s_ts, e_ts, steps in contiguous_spans(bad_t, min_len=1):
                vals = s.loc[s_ts:e_ts].dropna()
                ambient = float(roll_med.loc[s_ts:e_ts].median())
                v_str = f"{vals.iloc[0]:.1f} C" if len(vals) == 1 else f"{vals.min():.1f} to {vals.max():.1f} C"
                add_flag(
                    station_id=st,
                    channel="temp_c",
                    start_ts=s_ts,
                    end_ts=e_ts,
                    issue="temperature sensor fault spike",
                    action="exclude",
                    note=f"Reading jumped to {v_str} while local 1-h ambient median was {ambient:.1f} C (likely sensor error code).",
                )

        # 2. Humidity >100% / waterlogged saturation & negative bounds
        if "rh_pct" in panels:
            s = panels["rh_pct"][st]
            peer_rh = panels["rh_pct"][peers].median(axis=1) if peers else pd.Series(50.0, index=full_grid)

            for s_ts, e_ts, steps in contiguous_spans((s < 0.0).fillna(False), min_len=1):
                add_flag(
                    station_id=st,
                    channel="rh_pct",
                    start_ts=s_ts,
                    end_ts=e_ts,
                    issue="negative humidity reading",
                    action="exclude",
                    note=f"Relative humidity dropped to {s.loc[s_ts:e_ts].min():.1f}% across {steps} step(s).",
                )

            # Seed on physically impossible (>100%) or pegged at 100% during dry peer conditions
            seed = ((s > 100.0) | ((s >= 100.0) & (peer_rh < 82.0))).fillna(False)
            # Bridge brief dips <= 6 steps (1 h) where RH remains >= 98%
            bridged = seed.copy()
            true_idx = np.flatnonzero(seed.to_numpy())
            for i in range(len(true_idx) - 1):
                a, b = int(true_idx[i]), int(true_idx[i + 1])
                if 1 < (b - a) <= steps_per_hour + 1:
                    if (s.iloc[a:b + 1] >= 95.0).all():
                        bridged.iloc[a:b + 1] = True

            for s_ts, e_ts, steps in contiguous_spans(bridged, min_len=1):
                seg = s.loc[s_ts:e_ts]
                p_med = float(peer_rh.loc[s_ts:e_ts].median())
                max_v = float(seg.max())
                if max_v > 100.0 or (steps >= 3 * steps_per_hour and p_med < 80.0):
                    rh_flagged_mask[st].loc[s_ts:e_ts] = True
                    add_flag(
                        station_id=st,
                        channel="rh_pct",
                        start_ts=s_ts,
                        end_ts=e_ts,
                        issue="humidity sensor saturated above 100%",
                        action="exclude",
                        note=(
                            f"RH stuck at {seg.min():.0f}-{max_v:.0f}% for {steps / steps_per_hour:.1f} h "
                            f"while peer median was {p_med:.1f}% (condensation/waterlogging fault)."
                        ),
                    )

        # 3. Other channels physical bounds
        for ch, lo, hi in [
            ("pressure_hpa", 400.0, 1100.0),
            ("wind_kmh", 0.0, 250.0),
            ("wind_dir_deg", 0.0, 360.0),
            ("rain_mm", 0.0, 200.0),
            ("ghi_wm2", 0.0, 1500.0),
        ]:
            if ch not in panels:
                continue
            s = panels[ch][st]
            bad = ((s < lo) | (s > hi)).fillna(False)
            for s_ts, e_ts, steps in contiguous_spans(bad, min_len=1):
                seg = s.loc[s_ts:e_ts].dropna()
                add_flag(
                    station_id=st,
                    channel=ch,
                    start_ts=s_ts,
                    end_ts=e_ts,
                    issue=f"{ch} outside physical bounds",
                    action="exclude",
                    note=f"Values ({seg.min():.2f} to {seg.max():.2f}) outside physical range [{lo:g}, {hi:g}].",
                )

    # -----------------------------------------------------------------------
    # Stage 2C: Active-condition flatlines (>= 3 hours while peers vary)
    # -----------------------------------------------------------------------
    min_flat_steps = 3 * steps_per_hour
    ghi_net_med = panels["ghi_wm2"].median(axis=1) if "ghi_wm2" in panels else pd.Series(500.0, index=full_grid)

    for ch in ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "wind_dir_deg", "ghi_wm2"]:
        if ch not in panels:
            continue
        for st in stations:
            s = panels[ch][st]
            peers = [p for p in stations if p != st]
            peer_med = panels[ch][peers].median(axis=1) if peers else pd.Series(np.nan, index=full_grid)
            is_const = s.notna() & (s.diff().abs() < 1e-9)

            for s_ts, e_ts, run_diff in contiguous_spans(is_const, min_len=min_flat_steps - 1):
                real_s = max(full_grid[0], s_ts - grid_freq)
                steps = run_diff + 1
                if steps < min_flat_steps:
                    continue
                val = float(s.loc[real_s])

                if ch == "ghi_wm2" and val == 0.0 and float((ghi_net_med.loc[real_s:e_ts] > 50.0).mean()) < 0.4:
                    continue
                if ch == "rh_pct":
                    if rh_flagged_mask[st].loc[real_s:e_ts].mean() > 0.5:
                        continue
                    if val >= 99.5 and float(peer_med.loc[real_s:e_ts].median()) >= 85.0:
                        continue
                if ch == "wind_kmh" and val == 0.0 and float(peer_med.loc[real_s:e_ts].median()) < 5.0:
                    continue
                if ch in {"temp_c", "pressure_hpa"}:
                    p_span = peer_med.loc[real_s:e_ts].dropna()
                    if not p_span.empty and float(p_span.std()) < 0.4:
                        continue

                p_min = float(peer_med.loc[real_s:e_ts].min())
                p_max = float(peer_med.loc[real_s:e_ts].max())
                add_flag(
                    station_id=st,
                    channel=ch,
                    start_ts=real_s,
                    end_ts=e_ts,
                    issue=f"stuck {ch} sensor",
                    action="exclude",
                    note=(
                        f"Flatlined at {val:.2f} for {steps / steps_per_hour:.1f} h ({steps} intervals) "
                        f"while peer median varied between {p_min:.1f} and {p_max:.1f}."
                    ),
                )

    # -----------------------------------------------------------------------
    # Stage 2D: Barometer step-change offset (SLP residuals)
    # -----------------------------------------------------------------------
    if "pressure_hpa" in panels and len(stations) >= 3:
        for st in stations:
            peers = [p for p in stations if p != st]
            resid = (slp_panel[st] - slp_panel[peers].median(axis=1)).dropna()
            hourly = resid.resample("1h").median().dropna()
            cp = best_l1_changepoint(hourly.to_numpy(), min_side=48)
            if cp is None:
                continue
            k_hr, pre_m, post_m, red = cp
            shift = post_m - pre_m
            if abs(shift) < 2.5 or red < 0.35:
                continue

            coarse_ts = hourly.index[k_hr]
            # Refine to exact 10-min step within +/- 6 hours
            win = resid.loc[coarse_ts - pd.Timedelta(hours=6): coarse_ts + pd.Timedelta(hours=6)]
            fine_cp = best_l1_changepoint(win.to_numpy(), min_side=6)
            exact_ts = win.index[fine_cp[0]] if fine_cp is not None else coarse_ts

            pre_all = resid.loc[: exact_ts - grid_freq]
            post_all = resid.loc[exact_ts:]
            if len(pre_all) < steps_per_day or len(post_all) < steps_per_day:
                continue
            full_shift = float(post_all.median() - pre_all.median())
            post_iqr = float(post_all.quantile(0.75) - post_all.quantile(0.25))
            if abs(full_shift) < 2.5 or post_iqr > 3.0:
                continue

            # Compute offset directly in station hPa units (convert SLP shift back using elevation factor)
            elev = verified_elev.get(st, 0.0)
            elev_factor = (1.0 - (0.0065 * elev) / 288.15) ** (-5.25588)
            stn_shift_hpa = full_shift / elev_factor
            verb = "subtract" if stn_shift_hpa > 0 else "add"
            add_flag(
                station_id=st,
                channel="pressure_hpa",
                start_ts=exact_ts,
                end_ts=end_grid,
                issue="uncalibrated barometer step offset",
                action="correct",
                note=(
                    f"Elevation-adjusted pressure stepped {stn_shift_hpa:+.2f} hPa at {fmt_utc(exact_ts)} "
                    f"(post-step IQR {post_iqr / elev_factor:.2f} hPa); {verb} {abs(stn_shift_hpa):.2f} hPa from this interval."
                ),
            )

    # -----------------------------------------------------------------------
    # Stage 2E: Anemometer multiplicative scale shift
    # -----------------------------------------------------------------------
    if "wind_kmh" in panels and len(stations) >= 3:
        for st in stations:
            peers = [p for p in stations if p != st and p not in high_alt_stations]
            if len(peers) < 2:
                peers = [p for p in stations if p != st]
            peer_w = panels["wind_kmh"][peers].median(axis=1)
            st_w = panels["wind_kmh"][st]
            active = (peer_w > 5.0) & st_w.notna() & (st_w >= 0.0)
            ratio = (st_w / peer_w).where(active).dropna()
            hourly_log_r = np.log((ratio + 0.02)).resample("2h").median().dropna()
            cp = best_l1_changepoint(hourly_log_r.to_numpy(), min_side=12)
            if cp is None:
                continue
            k_blk, _, _, red = cp
            coarse_ts = hourly_log_r.index[k_blk]
            pre_r = float(ratio.loc[: coarse_ts - grid_freq].median())
            post_r = float(ratio.loc[coarse_ts:].median())
            rel_drop = abs(post_r - pre_r) / max(pre_r, 0.2)
            if rel_drop < 0.45 or red < 0.25:
                continue

            # Refine exact 10-min transition within +/- 8 hours using peer_w > 2.0
            win_mask = (
                (full_grid >= coarse_ts - pd.Timedelta(hours=8))
                & (full_grid <= coarse_ts + pd.Timedelta(hours=8))
                & (peer_w > 2.0)
                & st_w.notna()
            )
            win_log = np.log((st_w.loc[win_mask] + 0.1) / (peer_w.loc[win_mask] + 0.1))
            fine_cp = best_l1_changepoint(win_log.to_numpy(), min_side=6)
            exact_ts = win_log.index[fine_cp[0]] if fine_cp is not None else coarse_ts

            pre_final = float(ratio.loc[: exact_ts - grid_freq].median())
            post_final = float(ratio.loc[exact_ts:].median())
            if abs(post_final - pre_final) / max(pre_final, 0.2) < 0.45:
                continue

            add_flag(
                station_id=st,
                channel="wind_kmh",
                start_ts=exact_ts,
                end_ts=end_grid,
                issue="anemometer calibration scale shift",
                action="exclude",
                note=(
                    f"Wind speed ratio vs peers dropped from {pre_final:.2f} to {post_final:.2f} after {fmt_utc(exact_ts)} "
                    f"(likely wrong sensor calibration constant); exclude until anemometer is verified."
                ),
            )

   # -----------------------------------------------------------------------
    # Stage 2F: Diurnal solar-heating bias on temperature (step or ramp)
    # -----------------------------------------------------------------------
    if "temp_c" in panels and "ghi_wm2" in panels and len(stations) >= 3:
        for st in stations:
            if st in high_alt_stations:
                continue
            peers = [p for p in stations if p != st and p not in high_alt_stations]
            if len(peers) < 2:
                continue
            diff_t = panels["temp_c"][st] - panels["temp_c"][peers].median(axis=1)
            ghi_s = panels["ghi_wm2"][st]

            daily_gap: dict[pd.Timestamp, float] = {}
            for d_val, grp_idx in pd.Series(full_grid, index=full_grid).groupby(full_grid.normalize()):
                idx = grp_idx.index
                sunny = diff_t.loc[idx][ghi_s.loc[idx] > 500.0].dropna()
                night = diff_t.loc[idx][ghi_s.loc[idx] == 0.0].dropna()
                if len(sunny) >= steps_per_hour and len(night) >= 2 * steps_per_hour:
                    daily_gap[d_val] = float(sunny.median() - night.median())

            if len(daily_gap) < 14:
                continue
            gap_s = pd.Series(daily_gap).sort_index()
            y = gap_s.to_numpy(dtype=float)
            x = np.arange(len(y), dtype=float)
            n = len(y)
            sse_null = float(np.sum((y - y.mean()) ** 2))
            if sse_null <= 1e-9:
                continue

            best_step = (sse_null, -1, 0.0, 0.0)
            best_hinge = (sse_null, -1, 0.0, 0.0)
            for k in range(5, n - 5 + 1):
                # Piecewise-constant step model
                m1, m2 = float(y[:k].mean()), float(y[k:].mean())
                sse_s = float(np.sum((y[:k] - m1) ** 2) + np.sum((y[k:] - m2) ** 2))
                if sse_s < best_step[0]:
                    best_step = (sse_s, k, m1, m2)

                # Piecewise-linear hinge (flat then linear ramp)
                X = np.column_stack([np.ones(n), np.maximum(0.0, x - k)])
                coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                pred = X @ coef
                sse_h = float(np.sum((y - pred) ** 2))
                if sse_h < best_hinge[0]:
                    best_hinge = (sse_h, k, float(coef[0]), float(pred[-1]))

            if best_hinge[0] < best_step[0]:
                sse_best, k_day, pre_gap, end_gap = best_hinge
                mode = "ramped"
            else:
                sse_best, k_day, pre_gap, end_gap = best_step
                mode = "jumped"

            r2 = 1.0 - (sse_best / sse_null)
            jump_c = end_gap - pre_gap
            if k_day < 0 or jump_c < 2.0 or end_gap < 1.5 or r2 < 0.45:
                continue

            split_day = gap_s.index[k_day]
            add_flag(
                station_id=st,
                channel="temp_c",
                start_ts=split_day,
                end_ts=end_grid,
                issue="daytime solar radiation heating bias",
                action="exclude",
                note=(
                    f"Sunny (GHI>500) minus night temp residual vs peers {mode} {jump_c:+.2f} C from "
                    f"{split_day.strftime('%Y-%m-%d')} onward (baseline {pre_gap:+.2f} C to {end_gap:+.2f} C, R2={r2:.2f}), "
                    f"indicating daytime radiation-shield heating bias."
                ),
            )
    # -----------------------------------------------------------------------
    # Stage 2G: Rain gauge phantom dumps & clogged funnel during storms
    # -----------------------------------------------------------------------
    if "rain_mm" in panels and len(stations) >= 3:
        rain_p = panels["rain_mm"]
        daily_rain = rain_p.groupby(rain_p.index.normalize()).sum(min_count=1)
        daily_outage = pd.DataFrame(
            {st: outage_masks[st].groupby(full_grid.normalize()).mean() for st in stations}
        )

        for st in stations:
            peers = [p for p in stations if p != st]
            s_rain = rain_p[st]
            peer_max = rain_p[peers].max(axis=1)
            ghi_s = panels["ghi_wm2"][st] if "ghi_wm2" in panels else pd.Series(0.0, index=full_grid)
            rh_s = panels["rh_pct"][st] if "rh_pct" in panels else pd.Series(50.0, index=full_grid)

            # 1. Isolated phantom dump (e.g., funnel cleaning / manual tipping)
            dump_mask = (s_rain >= 5.0) & (peer_max < 0.5) & ((ghi_s > 100.0) | (rh_s < 85.0))
            for s_ts, e_ts, steps in contiguous_spans(dump_mask.fillna(False), min_len=1):
                tot_mm = float(s_rain.loc[s_ts:e_ts].sum())
                add_flag(
                    station_id=st,
                    channel="rain_mm",
                    start_ts=s_ts,
                    end_ts=e_ts,
                    issue="phantom rain dump",
                    action="exclude",
                    note=(
                        f"Logged {tot_mm:.1f} mm in {steps * int(grid_freq.total_seconds() // 60)} min "
                        f"while all peers recorded 0.0 mm under dry/sunny conditions (likely manual gauge clearing)."
                    ),
                )

            # 2. Clogged funnel: station records 0.0 mm across major multi-station storms
            peer_daily = daily_rain[peers]
            major_storm_day = (
                ((peer_daily >= 3.0).mean(axis=1) >= 0.6)
                & (peer_daily.median(axis=1) >= 5.0)
            )
            wet_follow_day = (
                ((peer_daily >= 0.5).mean(axis=1) >= 0.5)
                & (peer_daily.median(axis=1) >= 1.0)
            )
            st_zero_online = (daily_rain[st] == 0.0) & (daily_outage[st] < 0.25)
            missed_major = major_storm_day & st_zero_online
            missed_any = (major_storm_day | wet_follow_day) & st_zero_online

            for d_start, d_end, n_days in contiguous_spans(missed_any, min_len=1):
                if not missed_major.loc[d_start:d_end].any():
                    continue
                if int(missed_major.loc[d_start:d_end].sum()) < 2 and float(peer_daily.loc[d_start:d_end].median(axis=1).sum()) < 15.0:
                    continue
                peer_tot = float(peer_daily.loc[d_start:d_end].median(axis=1).sum())
                end_day_ts = min(end_grid, d_end + pd.Timedelta(days=1) - grid_freq)
                add_flag(
                    station_id=st,
                    channel="rain_mm",
                    start_ts=d_start,
                    end_ts=end_day_ts,
                    issue="clogged rain gauge",
                    action="exclude",
                    note=(
                        f"Recorded 0.0 mm across {n_days} wet day(s) while peers averaged {peer_tot:.1f} mm total "
                        f"(funnel blockage)."
                    ),
                )

    # -----------------------------------------------------------------------
    # Final sort & CSV export
    # -----------------------------------------------------------------------
    flags_df = pd.DataFrame(flags, columns=REQUIRED_FLAG_COLS)
    if not flags_df.empty:
        flags_df = flags_df.sort_values(["station_id", "start_utc", "channel", "issue"]).reset_index(drop=True)
    flags_df.to_csv(out_csv, index=False)
    return flags_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a weather-station data pack and write flags.csv.")
    parser.add_argument("pack_dir", type=Path, help="Path to the data pack directory")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output CSV path (defaults to ./flags.csv in the current working directory)",
    )
    args = parser.parse_args()

    out_csv = args.out if args.out is not None else (Path.cwd() / "flags.csv")
    flags_df = run_checker(args.pack_dir, out_csv)
    print(f"Wrote {out_csv} ({len(flags_df)} flags)")


if __name__ == "__main__":
    main()