Sarthak Umbrajkar
sarthakumbrajkar@gmail.com
Video : https://drive.google.com/file/d/1zAGw6svyeOPpZAgetkEDnJAjaN6ACCKh/view?usp=sharing
Run: python3 check.py <path-to-data-pack>

# Ridgeline Weather Network — Data Quality Checker

A two-stage, physics-based quality checker for multi-station weather telemetry and raw GPS NMEA logs. It reads any data pack in the same folder schema (`stations.csv`, `data/*.csv`, `gps/*.nmea`) with zero hardcoded station IDs or dates, and writes `flags.csv` into the current working directory.

## Setup & How to Run

Requires Python 3.10+ and `pandas` / `numpy` 

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
