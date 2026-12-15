"""Plot one SIS inverse-speed panel per row of inner_passes.csv."""

import sys
from numbers import Integral
import pandas as pd
from pathlib import Path
from matplotlib import ticker
import matplotlib.pyplot as plt

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inner_3He.inner_passes import HALF_WINDOW, load_daily_distances
from solopy.sis_pha import SIS_PHA
from solopy.solopy_utils import tick_parameters


PASSES_CSV = Path(__file__).with_name('inner_passes.csv')
MASK_SEPS = True
SEP_CSV = Path(__file__).with_name("sep_intervals.csv")
PLOT_SUNSPOTS = False
SUNSPOT_CSV = Path(__file__).with_name("SN_m_tot_V2.0.csv")
PASS_NUMBERS = [4]  # All passes, or 1-based CSV rows such as [2, 5].
OUTPUT_FILE = None  # Set to a path such as "inner_3He_survey.pdf" to save.
OOS_OPTIONS = {"scope": 'C', "tof": [2,3], "freq": "12min", "mrange": (2,3.4), "exclude_he4": True}


def load_sunspots(path):
    """Read SILSO monthly means, or average daily records if needed."""
    path = Path(path).expanduser()
    if path == SUNSPOT_CSV and not path.exists():
        path = path.with_name("SN_d_tot_V2.0.csv")
    data = pd.read_csv(path, sep=";", header=None)
    if data.shape[1] == 7:  # Monthly SILSO v2
        dates = pd.to_datetime(dict(year=data[0], month=data[1], day=1))
        numbers = data[3]
    elif data.shape[1] == 8:  # Daily SILSO v2
        dates = pd.to_datetime(dict(year=data[0], month=data[1], day=data[2]))
        numbers = data[4]
    else:
        raise ValueError(f"Unexpected SILSO column count in {path}")
    monthly = numbers.mask(numbers < 0).set_axis(dates).resample("MS").mean()
    # Place each mean halfway through its calendar month.
    monthly.index += pd.to_timedelta(monthly.index.days_in_month / 2, unit="D")
    return monthly


def plot_sunspot_overview(ax, sunspots, passes, selected):
    """Show the full survey timeline and mark the selected SIS windows."""
    first = pd.to_datetime(passes["Start_UTC"], utc=True, format="mixed").min().tz_localize(None)
    last = pd.to_datetime(passes["Stop_UTC"], utc=True, format="mixed").max().tz_localize(None)
    first = min(first, min(selected.values()) - HALF_WINDOW) - HALF_WINDOW
    last = max(last, max(selected.values()) + HALF_WINDOW) + HALF_WINDOW
    monthly = sunspots.loc[first:last]
    ax.plot(monthly.index, monthly.values, color="0.25", lw=1.2)
    ax.set_xlim(first, last)
    ax.set_ylim(0, max(1, monthly.max() * 1.25))
    ax.set_ylabel("Sunspot no.")
    ax.yaxis.set_major_locator(ticker.MaxNLocator(4, integer=True))
    ax.yaxis.tick_left()
    ax.xaxis.set_visible(False)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    for row, center in selected.items():
        ax.axvspan(center - HALF_WINDOW, center + HALF_WINDOW, color="tab:orange", alpha=0.3, lw=0)
        ax.text(center, 0.92, str(row + 1), transform=ax.get_xaxis_transform(),
                ha="center", va="center", weight="bold")


def load_sep_intervals(path):
    """Read UTC start and stop times extrapolated to 1/v = 0."""
    intervals = pd.read_csv(path, usecols=["Start_UTC", "Stop_UTC"])
    for col in intervals:
        intervals[col] = pd.to_datetime(intervals[col], format="mixed", utc=True).dt.tz_localize(None)
    if not (intervals.Start_UTC < intervals.Stop_UTC).all():
        raise ValueError("Each SEP interval needs a Start_UTC earlier than Stop_UTC.")
    return intervals


def mask_sep_intervals(ax, intervals, start, stop):
    """Cover dispersed SEP windows without changing the PHA data."""
    inverse_speed = ax.get_ylim()  # hours per AU
    delay = pd.to_timedelta([0.4 * y for y in inverse_speed], unit="h")
    for event in intervals.itertuples():
        left, right = event.Start_UTC + delay, event.Stop_UTC + delay
        if right.max() > start and left.min() < stop:
            ax.fill_betweenx(inverse_speed, left, right, color="0.75", lw=0, zorder=2)


def plot_survey(passes_csv=PASSES_CSV, *, pass_numbers=None, plot_sunspots=False,
                sunspot_csv=SUNSPOT_CSV, mask_seps=MASK_SEPS, sep_csv=SEP_CSV, **oos_options):
    """Read the pass CSV and draw each time window on its own axis."""
    passes = pd.read_csv(Path(passes_csv).expanduser())
    all_passes = passes
    if passes.empty:
        raise ValueError("The pass CSV contains no periods to plot.")
    if pass_numbers is not None:
        numbers = list(pass_numbers)
        if not numbers or any(isinstance(number, bool) or not isinstance(number, Integral) or not 1 <= number <= len(passes)
            for number in numbers):
            raise ValueError(f"Choose one or more pass numbers from 1 to {len(passes)}.")
        passes = passes.iloc[[number - 1 for number in numbers]]

    start_times = pd.to_datetime(passes["Start_UTC"], format="mixed", utc=True).dt.tz_localize(None)
    stop_times = pd.to_datetime(passes["Stop_UTC"], format="mixed", utc=True).dt.tz_localize(None)

    if not (start_times < stop_times).all():
        raise ValueError("Each selected pass needs a Start_UTC earlier than Stop_UTC.")

    if "Perihelion_UTC" in passes:
        perihelia = pd.to_datetime(passes["Perihelion_UTC"], format="mixed", utc=True).dt.tz_localize(None)
    else:
        perihelia = [load_daily_distances(start, stop).idxmin() for start, stop in zip(start_times, stop_times)]
    if not all(start <= perihelion <= stop for start, perihelion, stop in zip(start_times, perihelia, stop_times)):
        raise ValueError("Each selected pass needs a perihelion timestamp within Start_UTC and Stop_UTC.")

    intervals = load_sep_intervals(sep_csv) if mask_seps else None
    sunspots = load_sunspots(sunspot_csv) if plot_sunspots else None
    heights = ([1.6] if plot_sunspots else []) + [2.5] * len(passes)
    fig, panels = plt.subplots(len(heights), 1, squeeze=False, figsize=(9, sum(heights)),
                               gridspec_kw={"height_ratios": heights})
    axs = panels[:, 0]
    if plot_sunspots:
        plot_sunspot_overview(axs[0], sunspots, all_passes, dict(zip(passes.index, perihelia)))
    sis_axes = axs[-len(passes):]
    tick_limit = HALF_WINDOW.days // 5 * 5
    days = range(-tick_limit, tick_limit + 1, 5)
    try:
        for ax, row, perihelion in zip(sis_axes, passes.index, perihelia):
            start, stop = perihelion - HALF_WINDOW, perihelion + HALF_WINDOW
            pha = SIS_PHA(start, stop)
            pha.plot_oos_spec(ax=ax, **oos_options)
            ax.set_xticks([perihelion + pd.Timedelta(days=day) for day in days], labels=list(days))
            ax.set_xlim(start, stop)
            if mask_seps:
                mask_sep_intervals(ax, intervals, start, stop)
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
            tick_parameters(ax, labelbottom=ax is axs[-1])
            ax.text(0.99, 0.97, f"Pass {row + 1} · {perihelion:%Y-%m-%d} UTC",
                    transform=ax.transAxes, ha="right", va="top", fontsize=9)
    except (FileNotFoundError, IndexError, ValueError) as error:
        plt.close(fig)
        raise RuntimeError(f"Could not plot the SIS PHA pass {start} to {stop} UTC: {error}") from error

    axs[-1].set_xlabel("Days since perihelion")
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.05)
    if plot_sunspots:
        box = axs[0].get_position()
        axs[0].set_position([box.x0 + box.width / 4, box.y0, box.width / 2, box.height])
    return fig, axs


if __name__ == "__main__":
    fig, axs = plot_survey(PASSES_CSV, pass_numbers=PASS_NUMBERS, plot_sunspots=PLOT_SUNSPOTS, **OOS_OPTIONS)
    if OUTPUT_FILE is not None:
        fig.savefig(Path(OUTPUT_FILE).expanduser(), dpi=300)
    plt.show()
