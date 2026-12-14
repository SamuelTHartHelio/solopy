#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 11:09:31 2026

@author: shart
"""

from pathlib import Path

import numpy as np
import pandas as pd


KERNEL_PATH = Path.home() / "anaconda3" / "krnls" / "solar_sys_pos.txt"
START = "2023-01-10"
STOP = "2023-12-20"
DISTANCE_CSV = None  # Optional existing daily or hourly distance CSV.
OUTPUT_CSV = Path(__file__).with_name("inner_passes.csv")
MAX_DISTANCE_AU = 0.4
MAX_GAP = pd.Timedelta(days=30)


def load_daily_distances(start, stop, *, kernel_path=KERNEL_PATH, distance_csv=None):
    """Load Sun–Solar Orbiter distances sampled at 00:00 UTC."""
    first = pd.to_datetime(start, utc=True).ceil("D")
    last = pd.to_datetime(stop, utc=True).floor("D")
    dates = pd.date_range(first, last, freq="D")
    if dates.empty:
        raise ValueError("START and STOP must include at least one UTC midnight.")

    if distance_csv is not None:
        table = pd.read_csv(Path(distance_csv).expanduser())
        table["Date_UTC"] = pd.to_datetime(table["Date_UTC"], format="mixed", utc=True)
        daily = table.loc[table["Date_UTC"].isin(dates)].set_index("Date_UTC")
        if daily.index.has_duplicates:
            raise ValueError("The distance CSV has duplicate midnight samples.")
        distance = pd.to_numeric(daily["Radial_Distance_AU"]).reindex(dates)
    else:
        import spiceypy
        from codicepy.cospice import COSPICE

        spice = COSPICE(kernel_path=Path(kernel_path).expanduser(), obs="Sun", frame="ECLIPJ2000")
        et, _ = spice.spice_times(first.tz_convert(None), last.tz_convert(None), td="1D")
        positions, _ = spiceypy.spkpos("Solar Orbiter", et, "J2000", "NONE", "Sun")
        radii = np.linalg.norm(positions, axis=-1) / 149_597_870.7
        distance = pd.Series(radii, index=dates)

    if not (np.isfinite(distance) & distance.gt(0)).all():
        raise ValueError("The requested range has missing or invalid midnight distances.")
    return distance


def find_inner_passes(distance, max_distance=MAX_DISTANCE_AU, max_gap=MAX_GAP):
    """Return the first and last qualifying daily timestamps for each pass."""
    inner_dates = distance.loc[distance.lt(max_distance)].sort_index().index.to_series()
    group = inner_dates.diff().gt(max_gap).cumsum()
    return inner_dates.groupby(group).agg(Start_UTC="min", Stop_UTC="max").reset_index(drop=True)


if __name__ == "__main__":
    distances = load_daily_distances(START, STOP, distance_csv=DISTANCE_CSV)
    passes = find_inner_passes(distances)
    passes.to_csv(OUTPUT_CSV, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    print(passes.to_string(index=False))
    print(f"Saved {len(passes)} passes to {OUTPUT_CSV}")
