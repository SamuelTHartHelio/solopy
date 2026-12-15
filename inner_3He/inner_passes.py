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
START = '2022-01-01T00:00:00'
STOP = '2026-01-01T00:00:00'
DISTANCE_CSV = None  # Optional existing daily or hourly distance CSV.
OUTPUT_CSV = Path(__file__).with_name('inner_passes.csv')
HALF_WINDOW = pd.Timedelta(days=22)


def load_daily_distances(start, stop, *, kernel_path=KERNEL_PATH, distance_csv=None):
    """Load Sun–Solar Orbiter distances sampled at 00:00 UTC."""
    first = pd.to_datetime(start, utc=True).tz_convert(None).ceil("D")
    last = pd.to_datetime(stop, utc=True).tz_convert(None).floor("D")
    dates = pd.date_range(first, last, freq="D")

    if distance_csv is not None:
        table = pd.read_csv(Path(distance_csv).expanduser())
        table["Date_UTC"] = pd.to_datetime(table["Date_UTC"], format="mixed", utc=True).dt.tz_localize(None)
        daily = table.loc[table["Date_UTC"].isin(dates)].set_index("Date_UTC")
        if daily.index.has_duplicates:
            raise ValueError("The distance CSV has duplicate midnight samples.")
        distance = pd.to_numeric(daily["Radial_Distance_AU"]).reindex(dates)
    else:
        import spiceypy
        from codicepy.cospice import COSPICE

        spice = COSPICE(kernel_path=Path(kernel_path).expanduser(), obs="Sun", frame="ECLIPJ2000")
        et, _ = spice.spice_times(first, last, td="1D")
        positions, _ = spiceypy.spkpos("Solar Orbiter", et, "J2000", "NONE", "Sun")
        radii = np.linalg.norm(positions, axis=-1) / 149_597_870.7
        distance = pd.Series(radii, index=dates)
    return distance


def find_inner_passes(distance):
    """Center each pass on a local minimum in the daily distance samples."""
    daily = distance.dropna().sort_index()
    minimum = daily.rolling(2 * HALF_WINDOW, center=True, closed="both").min()
    # Require a turn from decreasing to increasing, excluding partial endpoints.
    centers = daily.eq(minimum) & daily.lt(daily.shift()) & daily.le(daily.shift(-1))
    perihelia = daily.index[centers]
    return pd.DataFrame({
        "Start_UTC": perihelia - HALF_WINDOW,
        "Stop_UTC": perihelia + HALF_WINDOW,
        "Perihelion_UTC": perihelia,
    })


if __name__ == "__main__":
    distances = load_daily_distances(START, STOP, distance_csv=DISTANCE_CSV)
    passes = find_inner_passes(distances)
    passes.to_csv(OUTPUT_CSV, index=False, date_format="%Y-%m-%dT%H:%M:%S")
    print(passes.to_string(index=False))
    print(f"Saved {len(passes)} passes to {OUTPUT_CSV}")
