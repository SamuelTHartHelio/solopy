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
PASS_NUMBERS = [4]  # All passes, or 1-based CSV rows such as [2, 5].
OUTPUT_FILE = None  # Set to a path such as "inner_3He_survey.pdf" to save.
OOS_OPTIONS = {"scope": 'C', "tof": [2,3], "freq": "12min", "mrange": (2,3.4), "exclude_he4": True}


def plot_survey(passes_csv=PASSES_CSV, *, pass_numbers=None, **oos_options):
    """Read the pass CSV and draw each time window on its own axis."""
    passes = pd.read_csv(Path(passes_csv).expanduser())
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

    fig, axs = plt.subplots(len(passes), 1, squeeze=False, figsize=(9, 2.5 * len(passes)))
    axs = axs[:, 0]
    try:
        for ax, row, perihelion in zip(axs, passes.index, perihelia):
            start, stop = perihelion - HALF_WINDOW, perihelion + HALF_WINDOW
            pha = SIS_PHA(start, stop)
            pha.plot_oos_spec(ax=ax, **oos_options)
            days = range(-HALF_WINDOW.days, HALF_WINDOW.days + 1, 5)
            ax.set_xticks([perihelion + pd.Timedelta(days=day) for day in days], labels=list(days))
            ax.set_xlim(start, stop)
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
    return fig, axs


if __name__ == "__main__":
    fig, axs = plot_survey(PASSES_CSV, pass_numbers=PASS_NUMBERS, **OOS_OPTIONS)
    if OUTPUT_FILE is not None:
        fig.savefig(Path(OUTPUT_FILE).expanduser(), dpi=300)
    plt.show()
