import argparse
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RMC_IDX = {
    "time": 1,
    "status": 2,
    "lat": 3,
    "ns": 4,
    "lon": 5,
    "ew": 6,
    "date": 9,
}

GGA_IDX = {
    "time": 1,
    "lat": 2,
    "ns": 3,
    "lon": 4,
    "ew": 5,
    "fix_q": 6,
    "alt": 9,
}

SENTENCE_RE = re.compile(r"(?P<sentence>\$[A-Z]{2,5},[^*\r\n]*)\*(?P<cs>[0-9A-Fa-f]{2})")


def verify_checksum(sentence: str, hex_cs: str) -> bool:
    payload = sentence[1:]
    calc = 0
    for ch in payload:
        calc ^= ord(ch)
    return f"{calc:02X}" == hex_cs.upper()


def parse_nmea_coord(val: str, hemi: str) -> tuple[float | None, str]:
    val_s = (val or "").strip()
    hemi_s = (hemi or "").strip().upper()
    if not val_s or not hemi_s:
        return None, "blank"
    if hemi_s not in {"N", "S", "E", "W"}:
        return None, f"bad_hemi:{hemi_s}"
    try:
        raw = float(val_s)
    except ValueError:
        return None, f"non_float:{val_s}"
    if not math.isfinite(raw):
        return None, "non_finite"

    abs_raw = abs(raw)
    deg = int(abs_raw) // 100
    minutes = abs_raw - deg * 100.0

    if 0.0 <= minutes < 60.0:
        dec = deg + minutes / 60.0
    elif abs_raw <= (90.0 if hemi_s in {"N", "S"} else 180.0):
        # Fallback if a station ever logged decimal degrees directly
        dec = abs_raw
    else:
        return None, f"bad_minutes:{raw}"

    if hemi_s in {"S", "W"}:
        dec = -dec

    max_bound = 90.0 if hemi_s in {"N", "S"} else 180.0
    if not (-max_bound <= dec <= max_bound):
        return None, f"out_of_bounds:{dec}"

    return dec, "ok"

def parse_logger_ts(ts_str: str) -> datetime | None:
    ts_str = (ts_str or "").strip()
    if not ts_str:
        return None
    dt = pd.to_datetime(ts_str, errors="coerce", utc=True)
    if pd.isna(dt):
        return None
    return dt.to_pydatetime()


def parse_gps_utc_time(hhmmss: str, ref_date: datetime | None, ddmmyy: str | None = None) -> datetime | None:
    t_clean = (hhmmss or "").strip()
    if len(t_clean.split(".")[0]) < 6:
        return None
    try:
        hh = int(t_clean[0:2])
        mm = int(t_clean[2:4])
        sec_val = float(t_clean[4:])
        sec = int(sec_val)
        micro = int(round((sec_val - sec) * 1_000_000))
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
            day = int(ddmmyy[0:2])
            month = int(ddmmyy[2:4])
            year = 2000 + int(ddmmyy[4:6])
            return datetime(year, month, day, hh, mm, sec, micro, tzinfo=timezone.utc)
        except ValueError:
            pass

    if ref_date is not None:
        return datetime(
            ref_date.year, ref_date.month, ref_date.day, hh, mm, sec, micro, tzinfo=timezone.utc
        )
    return None


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_earth = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r_earth * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def format_nofix_episodes(episodes: list[tuple[str, str, int]]) -> list[str]:
    out = []
    for start_ts, end_ts, count in episodes:
        if start_ts == end_ts:
            out.append(f"{start_ts} (1 line)")
        else:
            out.append(f"{start_ts} -> {end_ts} ({count} lines)")
    return out


def analyze_station_file(nmea_path: Path) -> None:
    station_id = nmea_path.stem.upper()
    total_lines = 0
    bad_or_malformed = 0
    invalid_fix = 0
    blank_coords = 0
    bad_coord_values = 0
    rejected_samples: list[str] = []

    offsets_sec: list[float] = []
    offset_events: list[tuple[str, float, float]] = []
    prev_offset: float | None = None

    lats: list[float] = []
    lons: list[float] = []
    alts: list[float] = []
    fix_coords: list[tuple[float, float]] = []

    nofix_episodes: list[tuple[str, str, int]] = []
    cur_start: str | None = None
    cur_end: str | None = None
    cur_cnt = 0

    def close_nofix_episode() -> None:
        nonlocal cur_start, cur_end, cur_cnt
        if cur_start is not None and cur_end is not None:
            nofix_episodes.append((cur_start, cur_end, cur_cnt))
        cur_start = None
        cur_end = None
        cur_cnt = 0

    with nmea_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            total_lines += 1

            m_nmea = SENTENCE_RE.search(line)
            if not m_nmea:
                bad_or_malformed += 1
                continue

            prefix_part = line[: m_nmea.start()].rstrip(",")
            logger_dt = parse_logger_ts(prefix_part) if prefix_part else None
            ts_label = (
                logger_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
                if logger_dt is not None
                else f"line {line_no}"
            )

            sentence = m_nmea.group("sentence")
            hex_cs = m_nmea.group("cs")

            if not verify_checksum(sentence, hex_cs):
                bad_or_malformed += 1
                continue

            parts = sentence.split(",")
            msg_type = parts[0][-3:].upper()

            gps_dt: datetime | None = None
            lat: float | None = None
            lon: float | None = None
            alt: float | None = None
            valid_fix_row = False
            has_valid_coords = False

            if msg_type == "RMC":
                if len(parts) <= RMC_IDX["date"]:
                    bad_or_malformed += 1
                    continue
                status = parts[RMC_IDX["status"]].strip().upper()
                lat, lat_reason = parse_nmea_coord(parts[RMC_IDX["lat"]], parts[RMC_IDX["ns"]])
                lon, lon_reason = parse_nmea_coord(parts[RMC_IDX["lon"]], parts[RMC_IDX["ew"]])
                gps_dt = parse_gps_utc_time(parts[RMC_IDX["time"]], logger_dt, parts[RMC_IDX["date"]])

                if status != "A":
                    invalid_fix += 1
                else:
                    valid_fix_row = True

                if lat is not None and lon is not None:
                    has_valid_coords = True
                elif lat_reason == "blank" or lon_reason == "blank":
                    blank_coords += 1
                else:
                    bad_coord_values += 1
                    if len(rejected_samples) < 5:
                        rejected_samples.append(f"L{line_no} ({lat_reason}, {lon_reason}): {line}")

            elif msg_type == "GGA":
                if len(parts) <= GGA_IDX["alt"]:
                    bad_or_malformed += 1
                    continue
                try:
                    fix_q = int(parts[GGA_IDX["fix_q"]].strip())
                except ValueError:
                    bad_or_malformed += 1
                    continue
                lat, lat_reason = parse_nmea_coord(parts[GGA_IDX["lat"]], parts[GGA_IDX["ns"]])
                lon, lon_reason = parse_nmea_coord(parts[GGA_IDX["lon"]], parts[GGA_IDX["ew"]])
                gps_dt = parse_gps_utc_time(parts[GGA_IDX["time"]], logger_dt, None)
                alt_str = parts[GGA_IDX["alt"]].strip()
                if alt_str:
                    try:
                        alt = float(alt_str)
                    except ValueError:
                        pass

                if fix_q == 0:
                    invalid_fix += 1
                else:
                    valid_fix_row = True

                if lat is not None and lon is not None:
                    has_valid_coords = True
                elif lat_reason == "blank" or lon_reason == "blank":
                    blank_coords += 1
                else:
                    bad_coord_values += 1
                    if len(rejected_samples) < 5:
                        rejected_samples.append(f"L{line_no} ({lat_reason}, {lon_reason}): {line}")

            if msg_type in {"RMC", "GGA"}:
                if has_valid_coords and lat is not None and lon is not None:
                    close_nofix_episode()
                    lats.append(lat)
                    lons.append(lon)
                    if valid_fix_row:
                        fix_coords.append((lat, lon))
                else:
                    if cur_start is None:
                        cur_start = ts_label
                    cur_end = ts_label
                    cur_cnt += 1

            if alt is not None:
                alts.append(alt)

            if logger_dt is not None and gps_dt is not None:
                diff = (logger_dt - gps_dt).total_seconds()
                if diff > 43200:
                    diff -= 86400
                elif diff < -43200:
                    diff += 86400
                offsets_sec.append(diff)
                if prev_offset is not None and abs(diff - prev_offset) > 1.0:
                    offset_events.append((logger_dt.strftime("%Y-%m-%d %H:%M:%S UTC"), prev_offset, diff))
                prev_offset = diff

    close_nofix_episode()

    print("=" * 78)
    print(
        f"STATION: {station_id} | lines={total_lines} | "
        f"valid_coords={len(lats)} | blank_coords={blank_coords} | bad_coord_vals={bad_coord_values}"
    )
    print("=" * 78)
    print(f"Bad checksum / malformed lines : {bad_or_malformed}")
    print(f"Invalid fix count (RMC/GGA)  : {invalid_fix}")

    if rejected_samples:
        print("Sample rejected coord lines    :")
        for smp in rejected_samples:
            print("  ", smp[:150])

    if nofix_episodes:
        print(f"No-fix / missing-coord spells  : {len(nofix_episodes)} episode(s)")
        for ep in format_nofix_episodes(nofix_episodes)[:15]:
            print("  -", ep)
        if len(nofix_episodes) > 15:
            print(f"  ... ({len(nofix_episodes) - 15} more episodes)")
    else:
        print("No-fix / missing-coord spells  : none")

    if offsets_sec:
        arr_off = np.array(offsets_sec, dtype=float)
        print(
            f"logger - gps offset (sec)    : "
            f"min={arr_off.min():.2f}s | median={np.median(arr_off):.2f}s | max={arr_off.max():.2f}s"
        )
        if offset_events:
            print(f"Offset shifts (>1s)          : {len(offset_events)} change(s)")
            for ts_lbl, old_v, new_v in offset_events[:20]:
                print(f"  - {ts_lbl}: {old_v:+.2f}s -> {new_v:+.2f}s (delta {new_v - old_v:+.2f}s)")
            if len(offset_events) > 20:
                print(f"  ... ({len(offset_events) - 20} more offset change events)")
        else:
            print("Offset shifts (>1s)          : none")
    else:
        print("logger - gps offset (sec)    : N/A")

    def fmt_stats(vals: list[float], unit: str) -> str:
        if not vals:
            return f"N/A {unit}"
        a = np.array(vals, dtype=float)
        return f"min={a.min():.6f}{unit} | median={np.median(a):.6f}{unit} | max={a.max():.6f}{unit}"

    print(f"Latitude                     : {fmt_stats(lats, '°')}")
    print(f"Longitude                    : {fmt_stats(lons, '°')}")
    print(f"Altitude                     : {fmt_stats(alts, ' m')}")

    coords_for_dist = fix_coords if len(fix_coords) >= 2 else list(zip(lats, lons))
    if len(coords_for_dist) >= 2:
        max_dist = max(
            haversine_m(
                coords_for_dist[i - 1][0],
                coords_for_dist[i - 1][1],
                coords_for_dist[i][0],
                coords_for_dist[i][1],
            )
            for i in range(1, len(coords_for_dist))
        )
        print(f"Max consecutive distance     : {max_dist:.2f} m")
    else:
        print("Max consecutive distance     : N/A")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse station NMEA logs for Aeron data pack.")
    parser.add_argument(
        "pack_dir",
        type=Path,
        nargs="?",
        default=Path("./ridgeline_data_pack"),
        help="Path to data pack root (containing gps/S01.nmea .. S08.nmea)",
    )
    args = parser.parse_args()

    gps_dir = args.pack_dir / "gps"
    if not gps_dir.exists():
        raise SystemExit(f"GPS directory not found: {gps_dir}")

    nmea_files = sorted(gps_dir.glob("S*.nmea")) or sorted(gps_dir.glob("*.nmea"))
    if not nmea_files:
        raise SystemExit(f"No .nmea files found in {gps_dir}")

    for p in nmea_files:
        analyze_station_file(p)


if __name__ == "__main__":
    main()