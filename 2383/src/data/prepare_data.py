"""Prepare the 2383-bus 20-minute deterministic scenario dataset.

The source load is 10-minute (144 points/day) and is aggregated by averaging
two consecutive power samples. The reference renewable file is 15-minute;
its available-power curves are linearly interpolated onto the 20-minute grid.
Used/curtailed renewable columns are deliberately excluded from model inputs.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def resample_load_10_to_20(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None).to_numpy(dtype=float)
    if raw.shape != (144, 365):
        raise ValueError(f"Expected load shape (144, 365), got {raw.shape}")
    # 10-minute power values -> 20-minute interval-average power.
    values = raw.reshape(72, 2, 365).mean(axis=1).T
    rows = []
    for day in range(values.shape[0]):
        for slot in range(72):
            rows.append({
                "day_index_0based": day,
                "slot_index_0based": slot,
                "interval_start": f"{slot // 3:02d}:{(slot % 3) * 20:02d}",
                "load_total_mw": float(values[day, slot]),
            })
    return pd.DataFrame(rows)


def resample_renewables_15_to_20(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    required = {"day_index_0based", "slot_index_0based", "wind_available_mw", "solar_available_mw"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Renewable file missing columns: {sorted(missing)}")
    if raw.day_index_0based.nunique() != 365 or raw.groupby("day_index_0based").size().nunique() != 1:
        raise ValueError("Expected 365 complete renewable days")
    source_slots = sorted(raw.slot_index_0based.unique())
    if len(source_slots) != 96:
        raise ValueError(f"Expected 96 quarter-hour slots/day, got {len(source_slots)}")
    rows = []
    for day, group in raw.groupby("day_index_0based", sort=True):
        group = group.sort_values("slot_index_0based")
        # Treat each 15-minute source value as the average power over its
        # interval and use overlap-weighted integration for each 20-minute bin.
        source_start = np.asarray(source_slots, dtype=float) * 15.0
        source_end = source_start + 15.0
        target_start = np.arange(0.0, 24.0 * 60.0, 20.0)
        target_end = target_start + 20.0
        source_wind = group.wind_available_mw.to_numpy(float)
        source_solar = group.solar_available_mw.to_numpy(float)
        wind, solar = [], []
        for left, right in zip(target_start, target_end):
            overlap = np.maximum(0.0, np.minimum(right, source_end) - np.maximum(left, source_start))
            wind.append(float(np.sum(overlap * source_wind) / 20.0))
            solar.append(float(np.sum(overlap * source_solar) / 20.0))
        for slot, (w, s) in enumerate(zip(wind, solar)):
            rows.append({
                "day_index_0based": int(day),
                "slot_index_0based": slot,
                "interval_start": f"{slot // 3:02d}:{(slot % 3) * 20:02d}",
                "wind_available_mw": max(0.0, float(w)),
                "solar_available_mw": max(0.0, float(s)),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--renewable-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    load = resample_load_10_to_20(args.case_dir / "total_load_144.csv")
    ren = resample_renewables_15_to_20(args.renewable_source)
    scenario = load.merge(ren, on=["day_index_0based", "slot_index_0based", "interval_start"], validate="one_to_one")
    scenario.to_csv(args.output_dir / "scenario_20min.csv", index=False)
    load.to_csv(args.output_dir / "load_total_20min.csv", index=False)
    ren.to_csv(args.output_dir / "renewable_available_20min.csv", index=False)

    # Copy static files unchanged. Header handling is documented in the manifest.
    static = ["bus.csv", "branch.csv", "gen.csv", "price.csv", "ptdf.csv"]
    raw_out = args.output_dir.parent / "raw"
    raw_out.mkdir(parents=True, exist_ok=True)
    for name in static:
        shutil.copy2(args.case_dir / name, raw_out / name)

    checks = {
        "nodes": int(pd.read_csv(args.case_dir / "bus.csv").shape[0]),
        "branches": int(pd.read_csv(args.case_dir / "branch.csv").shape[0]),
        "generators": int(pd.read_csv(args.case_dir / "gen.csv").shape[0]),
        "ptdf_shape_no_header": list(pd.read_csv(args.case_dir / "ptdf.csv", header=None).shape),
        "days": int(scenario.day_index_0based.nunique()),
        "slots_per_day": int(scenario.groupby("day_index_0based").size().iloc[0]),
        "load_resampling": "10-minute interval-average of adjacent pairs",
        "renewable_resampling": "15-minute interval-average powers overlap-weighted into 20-minute bins",
        "renewable_labels_removed": ["wind_used_mw", "wind_curtailed_mw", "solar_used_mw", "solar_curtailed_mw"],
        "wind_available_min_mw": float(scenario.wind_available_mw.min()),
        "solar_available_min_mw": float(scenario.solar_available_mw.min()),
    }
    (args.output_dir / "dataset_manifest.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
