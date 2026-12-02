"""Plot SIS inverse speed, EPT ion flux, and MAG on a shared UTC time axis.

Edit the settings below and run this file in Spyder or with
`python master_plotter.py` from the solopy checkout.

Set EVENT to 0 to use START and STOP and show markers from overlapping
events. Otherwise, select one event from events.csv. Use columns Event,
Start, Stop, Dropout, Dropin and full UTC timestamps. Separate multiple
times in a marker cell with semicolons.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

if not __package__:
    # Direct execution (including Spyder Run File) needs the package parent.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "solopy"

from . import read_solo
from . import solopy_utils as su
from .dropout_stats import extract_durations
from .ept import EPT
from .sis_pha import SIS_PHA


EVENT = 0
DROPOUT_STYLE = "shade"  # Use "shade" to highlight the full height of each panel.
EVENTS_FILE = Path('/Users/shart/Nextcloud/Shared/NC_Hart/solo/HCS_Dropouts/events.csv')

START = "2023-12-15 01:00"
STOP = "2023-12-16 00:00"
PHA_DATA_DIR = Path('/Users/shart/Documents/Work/SOSIS/Data/PHA/txt/')
MAG_DATA_DIR = Path('/Users/shart/Nextcloud/Shared/NC_Hart/solo/Data/')
MAG_RESOLUTION = "1min"
EPT_DATA_DIR = MAG_DATA_DIR
EPT_CADENCE = None #"1min"  # Set to None to omit EPT.
OUTPUT_FILE = EVENTS_FILE.parent / 'case5.eps'  # Set to a path such as "sis_mag.png" to save the figure.


def plot_sis_mag(start, stop, *, pha_data_dir, mag_data_dir,
                 mag_resolution="1min", ept_cadence=None, ept_data_dir=None,
                 **oos_options):
    """Plot SIS and MAG, with an EPT ion panel when ept_cadence is supplied."""
    start, stop = pd.Timestamp(start), pd.Timestamp(stop)
    if not start < stop:
        raise ValueError("start must be earlier than stop")

    pha = SIS_PHA(start, stop, data_dir=Path(pha_data_dir).expanduser())
    mag = read_solo.load_mag(start, stop, mag_resolution, data_dir=Path(mag_data_dir).expanduser())

    include_ept = ept_cadence is not None
    heights = [2, 2, 1, 1] if include_ept else [2, 2, 1]
    fig = plt.figure(figsize=(8, 7 if include_ept else 6))
    axs = fig.subplots(len(heights), 1, sharex=True, gridspec_kw={"height_ratios": heights})

    pha.plot_oos_AB(axs=axs[:2], **oos_options)
    if include_ept:
        ept_root = mag_data_dir if ept_data_dir is None else ept_data_dir
        ept = EPT(start, stop, ept_cadence, data_dir=Path(ept_root).expanduser())
        ept.summary_plot(species="ion", grouped=1, axs=axs[2])

    ax = axs[-1]
    colors = ['tomato','darkgreen','blue','black']
    names = ['B$_R$','B$_T$','B$_N$','|B|']
    for i in range(4):
        ax.plot(mag["EPOCH"], mag['B_RTN'][:,i], color=colors[i], linewidth=0.9)
        ax.annotate(names[i],xy=(1.005,0.75-0.19*i),xycoords='axes fraction',
                    ha='left',color=colors[i],fontsize=12)
    ax.set_ylabel("Magnetic field (nT)",fontsize=8)

    su.curate_axes(axs, start=start, stop=stop, year=start.year)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0)
    return fig, axs


def main(event_number):
    if DROPOUT_STYLE not in ("bar", "shade"):
        raise ValueError('DROPOUT_STYLE must be "bar" or "shade".')
    start, stop = START, STOP
    events = pd.read_csv(EVENTS_FILE, dtype=str, keep_default_na=False)
    if event_number == 0:
        plot_start, plot_stop = pd.to_datetime(start, utc=True), pd.to_datetime(stop, utc=True)
        event_start = pd.to_datetime(events["Start"], utc=True, format="mixed")
        event_stop = pd.to_datetime(events["Stop"], utc=True, format="mixed")
        matches = events.loc[event_start.le(plot_stop) & event_stop.ge(plot_start)]
    else:
        matches = events.loc[events["Event"].str.strip().eq(str(event_number))]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one row for event {event_number} in {EVENTS_FILE}")

        event = matches.iloc[0]
        start, stop = event["Start"], event["Stop"]
        plot_start, plot_stop = pd.to_datetime(start, utc=True), pd.to_datetime(stop, utc=True)

    pairs, review = extract_durations(matches.assign(Type=matches.get("Type", "")))
    visible_pairs = pairs.loc[pairs["Dropout"].lt(plot_stop) & pairs["Dropin"].gt(plot_start)]
    unmatched = review.loc[
        review["Reason"].ne("outside event window") & review["Time"].between(plot_start, plot_stop)
    ]

    fig, axes = plot_sis_mag(start, stop, pha_data_dir=PHA_DATA_DIR, mag_data_dir=MAG_DATA_DIR,
                             ept_cadence=EPT_CADENCE, ept_data_dir=EPT_DATA_DIR, mag_resolution=MAG_RESOLUTION, 
                             tof=[3,1], freq="8min",mrange=[10,80], exclude_he4=True)
    
    for ax in axes:
        for dropout, dropin in visible_pairs[["Dropout", "Dropin"]].itertuples(index=False, name=None):
            left = max(dropout, plot_start).tz_convert(None)
            right = min(dropin, plot_stop).tz_convert(None)
            if DROPOUT_STYLE == "shade":
                ax.axvspan(left, right, facecolor="dimgray", edgecolor="none", alpha=0.22, zorder=3)
            else:
                ax.plot(
                    [left, right], [0.95, 0.95],
                    transform=ax.get_xaxis_transform(), color="dimgray", linewidth=5,
                    solid_capstyle="butt", scalex=False, scaley=False, zorder=4,
                )
        for kind, time in unmatched[["Marker", "Time"]].itertuples(index=False, name=None):
            color, style = ("dimgray", "-") if kind == "Dropout" else ("gray", "--")
            ax.axvline(time.tz_convert(None), color=color, linestyle=style, linewidth=1)

    if OUTPUT_FILE is not None:
        fig.savefig(OUTPUT_FILE, dpi=300)
    plt.show()


if __name__ == "__main__":
    main(EVENT)
