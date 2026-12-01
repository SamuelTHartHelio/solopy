#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 15:14:27 2026

@author: shart
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

#------------------------------GENERAL SETTINGS-------------------------------#
KERNEL_PATH = Path.home() / 'anaconda3' / 'krnls' / 'solar_sys_pos.txt'
ORBIT_PATH = KERNEL_PATH.parent  # Contains ace_spice/ and wind_spice/ orbit CDFs
# Use a kernel or metakernel containing the selected targets and time interval.
START = '2025-02-10T00:00:00'
STOP = '2026-06-01T00:00:00'     # None for a single time
CADENCE = '1h'
EVENTS_FILE = Path('/Users/shart/Nextcloud/Shared/NC_Hart/solo/HCS_Dropouts/events.csv')             # Set to Path('events.xlsx') or Path('events.csv')
EVENT_TARGET = 'Solar Orbiter'
EVENT_LINEWIDTH = 3

OBSERVER = 'Sun'               # 'Sun' or 'Earth'
FRAME = 'HEE'           # 'ECLIPJ2000', 'IAU_SUN', 'GSE', or 'HEE'
#SATELLITES = ['Earth', 'Mars Barycenter', 'STEREO Ahead', 'Parker Solar Probe']
SATELLITES = ['Earth','Solar Orbiter']
# ACE/Wind need FRAME='GSE', OBSERVER='Earth', and cospice_utils.py.

SAVE_FIG = 1
SAVE_EXT = '.png'
SAVE_PATH = Path('/Users/shart/Nextcloud/Shared/NC_Hart/solo/HCS_Dropouts/')

#------------------------------OUTPUT SELECTIONS------------------------------#
CARTESIAN = 0
POLAR = 0

FOOTPOINTS = 0
EPHEMERIS = 0
HOURLY_DISTANCE = 1          # Set to 1 to regenerate DISTANCE_CSV with SPICE.
DISTANCE_HISTOGRAM = 1
DISTANCE_CSV = SAVE_PATH / 'solar_orbiter_hourly_distance.csv'
DISTANCE_BIN_WIDTH_AU = 0.01
PLANE = 'XY'                 # Cartesian plane: 'XY', 'XZ', or 'YZ'

#--Polar settings--#
RMAX = 1.1           # Radial limit; AU for Sun-centered plots

# One speed for all targets, or a dictionary with a speed for each SATELLITES entry.
SW_SPEED = 400               # km/s; used by both spirals and source-surface footpoints
# SW_SPEED = {'Earth': 400, 'Solar Orbiter': 500,
#             'Parker Solar Probe': 400, 'STEREO Ahead': 400}

#------------------------------PLOT PARAMETERS--------------------------------#
orbit_p = {'spiral': 0,               # 0 or 1; Parker spirals are for Sun-centered plots
           'source': None,            # Source longitude in degrees, or None
           }

footpoint_p = {'rss': 2.5,                # Source-surface radius in solar radii
               }


def load_event_intervals(path):
    """Read labeled UTC intervals and optional event types from Excel or CSV."""
    path = Path(path).expanduser()
    read_table = pd.read_csv if path.suffix.lower() == '.csv' else pd.read_excel
    table = read_table(path, usecols=lambda column: column in ('Event', 'Start', 'Stop', 'Type'),
                       dtype={'Event': str})
    dates = table[['Start', 'Stop']].dropna(how='all')
    event_numbers = table.get('Event')
    event_types = table.get('Type')
    intervals = []
    for index, start, stop in dates.itertuples(name=None):
        start, stop = (pd.to_datetime(value, utc=True, errors='coerce') for value in (start, stop))
        if pd.isna(start) or pd.isna(stop) or start >= stop:
            raise ValueError(f'{path}: spreadsheet row {index + 2} needs valid Start and Stop times with Start before Stop')
        event = event_numbers.loc[index] if event_numbers is not None else None
        label = str(event).strip() if pd.notna(event) else ''
        event_type = event_types.loc[index] if event_types is not None else None
        event_type = str(event_type).strip().casefold() if pd.notna(event_type) else ''
        intervals.append((label or str(index + 1), start, stop, event_type))
    return intervals


def highlight_orbit(ax, ephemeris, intervals, coordinates, linewidth):
    """Label each visible interval and return the skipped and clipped labels."""
    dates = pd.to_datetime(ephemeris['Date'], utc=True)
    origin = dates[0]
    seconds = (dates - origin).total_seconds().to_numpy()
    horizontal, vertical = coordinates
    x = ephemeris['Pos'][horizontal]
    y = ephemeris['Pos'][vertical]
    if horizontal == 'theta':
        x = np.unwrap(x)
    skipped, clipped = [], []
    colors = {'impulsive': 'lightblue', 'gradual': 'navy'}
    for label, start, stop, event_type in intervals:
        start_seconds = (start - origin).total_seconds()
        stop_seconds = (stop - origin).total_seconds()
        left = max(0, start_seconds)
        right = min(seconds[-1], stop_seconds)
        if left >= right:
            skipped.append(label)
            continue
        if left != start_seconds or right != stop_seconds:
            clipped.append(label)
        segment = np.r_[left, seconds[(seconds > left) & (seconds < right)], right]
        ax.plot(
            np.interp(segment, seconds, x), np.interp(segment, seconds, y),
            color=colors.get(event_type, 'lightblue'), linewidth=linewidth, zorder=2.5,
        )
        midpoint = (left + right) / 2
        ax.annotate(
            label, (np.interp(midpoint, seconds, x), np.interp(midpoint, seconds, y)),
            xytext=(0, 5), textcoords='offset points', ha='center', va='bottom',
            fontsize=8, zorder=4, bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 0},
        )
    return skipped, clipped


def export_hourly_distance(spice, start, stop, output_file):
    """Write geometric Sun–Solar Orbiter distances at 00:00 UTC in AU."""
    import spiceypy

    start = pd.to_datetime(start, utc=True).tz_convert(None)
    if stop is None:
        first = last = start.normalize()
    else:
        stop = pd.to_datetime(stop, utc=True).tz_convert(None)
        first, last = start.ceil('h'), stop.floor('h')
    if not first <= last:
        raise ValueError('The distance export needs at least one UTC midnight in START–STOP.')

    et, dates = spice.spice_times(first, last, td='1h')
    positions, _ = spiceypy.spkpos('Solar Orbiter', et, 'J2000', 'NONE', 'Sun')
    distance_au = np.linalg.norm(positions, axis=-1) / 149_597_870.7
    table = pd.DataFrame({
        'Date_UTC': dates.strftime('%Y-%m-%d %H:%M'),
        'Radial_Distance_AU': distance_au,
    })
    output_file = Path(output_file).expanduser()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_file, index=False)
    return table


def plot_distance_histogram(csv_path, bin_width=0.01):
    """Plot the number of hourly CSV samples in each radial-distance bin."""
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError('Distance bin width must be positive and finite.')
    table = pd.read_csv(Path(csv_path).expanduser(), usecols=['Radial_Distance_AU'])
    distances = pd.to_numeric(table['Radial_Distance_AU'], errors='coerce').to_numpy()
    if not len(distances) or not np.all(np.isfinite(distances) & (distances > 0)):
        raise ValueError('The CSV must contain positive, finite radial distances in AU.')

    first = int(np.floor(distances.min() / bin_width))
    last = max(first + 1, int(np.ceil(distances.max() / bin_width)))
    edges = np.arange(first, last + 1) * bin_width
    edges[0] = min(edges[0], distances.min())
    edges[-1] = max(edges[-1], distances.max())
    counts, edges = np.histogram(distances, bins=edges)
    fig, ax = plt.subplots(figsize=(6, 3.5), layout='constrained')
    ax.stairs(counts, edges, color='tab:blue', linewidth=2)
    ax.set_xlabel('Solar Orbiter distance from the Sun (AU)')
    ax.set_ylabel('Days per bin')
    ax.set_ylim(bottom=0)
    return fig, ax


if __name__ == '__main__':
    needs_spice = CARTESIAN or POLAR or FOOTPOINTS or EPHEMERIS or HOURLY_DISTANCE
    if not (needs_spice or DISTANCE_HISTOGRAM):
        raise ValueError('Enable at least one output.')
    if SAVE_FIG:
        Path(SAVE_PATH).mkdir(parents=True, exist_ok=True)
    intervals = load_event_intervals(EVENTS_FILE) if EVENTS_FILE and (CARTESIAN or POLAR) else []
    if intervals and EVENT_TARGET not in SATELLITES:
        raise ValueError('EVENT_TARGET must be included in SATELLITES.')
    if needs_spice:
        from codicepy.cospice import COSPICE

        spice = COSPICE(kernel_path=KERNEL_PATH, output_dir=None,
                        obs=OBSERVER, frame=FRAME, orbit_path=ORBIT_PATH, save_format=SAVE_EXT)
    
    ephemerides = {}
    if HOURLY_DISTANCE:
        hourly_distance = export_hourly_distance(spice, START, STOP, DISTANCE_CSV)
        print(f'Saved {len(hourly_distance)} hourly Solar Orbiter distances to {DISTANCE_CSV}')
    if CARTESIAN:
        ephemerides['cartesian'] = spice.cartesian_plot(
            SATELLITES, START, stop=STOP, td=CADENCE, plane=PLANE, sw_speed=SW_SPEED, **orbit_p)
    if POLAR:
        ephemerides['polar'] = spice.polar_plot(
            SATELLITES, START, stop=STOP, td=CADENCE, sw_speed=SW_SPEED,
            rmax=RMAX, **orbit_p)
    if FOOTPOINTS:
        footpoints = spice.ss_footpoints(
            SATELLITES, START, stop=STOP, td=CADENCE, sw_speed=SW_SPEED, **footpoint_p)
    if EPHEMERIS:
        ephemerides['system'] = spice.system_ephemeris(
            SATELLITES, START, stop=STOP, td=CADENCE)
    figures = spice.figures if needs_spice else {}
    if POLAR:
        fig = figures["polar"]
        fig.set_size_inches(5,5)   # Width and height in inches
        fig.tight_layout()
        fig.canvas.draw_idle()

    for kind, coordinates in (('cartesian', tuple(PLANE.lower())), ('polar', ('theta', 'r'))):
        if kind in figures:
            fig = figures[kind]
            if intervals:
                skipped, clipped = highlight_orbit(
                    fig.axes[0], ephemerides[kind][EVENT_TARGET], intervals, coordinates,
                    EVENT_LINEWIDTH,
                )
                print(f'{kind.capitalize()}: highlighted {len(intervals) - len(skipped)} of {len(intervals)} events.')
                if skipped:
                    print(f'Outside plotted ephemeris: {", ".join(skipped)}')
                if clipped:
                    print(f'Partly outside plotted ephemeris: {", ".join(clipped)}')
            if SAVE_FIG:
                fig.savefig(Path(SAVE_PATH) / ('system_ephemeris_' + kind + spice.save_format), dpi=600)
    if needs_spice:
        spice.output_dir = SAVE_PATH if SAVE_FIG else None
    if DISTANCE_HISTOGRAM:
        fig, distance_ax = plot_distance_histogram(DISTANCE_CSV, DISTANCE_BIN_WIDTH_AU)
        figures['distance_histogram'] = fig
        if SAVE_FIG:
            fig.savefig(Path(SAVE_PATH) / ('solar_orbiter_distance_histogram' + SAVE_EXT), dpi=600)

    if figures:
        plt.show()
    # Kernels stay loaded so you can use the spice object in Spyder's console.
    # Call spice.clear_kernels() when finished (clears the global SPICE pool).
