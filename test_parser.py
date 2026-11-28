import re
from pathlib import Path

p = Path("./ridgeline_data_pack/gps/S01.nmea")
blank_or_unparsed = 0
samples = []

with p.open("r", encoding="utf-8", errors="replace") as fh:
    for idx, raw in enumerate(fh, start=1):
        line = raw.strip()
        m = re.search(r"(\$[A-Z]{2,5},[^*\r\n]*)\*([0-9A-Fa-f]{2})", line)
        if not m:
            continue
        sent, cs = m.groups()
        calc = 0
        for ch in sent[1:]:
            calc ^= ord(ch)
        if f"{calc:02X}" != cs.upper():
            continue
        parts = sent.split(",")
        mtype = parts[0][-3:].upper()
        lat_raw = parts[3] if mtype == "RMC" and len(parts) > 5 else (parts[2] if mtype == "GGA" and len(parts) > 4 else "")
        lon_raw = parts[5] if mtype == "RMC" and len(parts) > 5 else (parts[4] if mtype == "GGA" and len(parts) > 4 else "")
        if mtype in {"RMC", "GGA"} and (not lat_raw.strip() or not lon_raw.strip()):
            blank_or_unparsed += 1
            if len(samples) < 8:
                samples.append((idx, line))

print("Blank lat/lon in RMC/GGA:", blank_or_unparsed)
for idx, s in samples:
    print(f"  Line {idx}: {s}")