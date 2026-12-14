"""Plot one SIS inverse-speed panel per row of inner_passes.csv."""

import sys
from numbers import Integral
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solopy.sis_pha import SIS_PHA
from solopy.solopy_utils import curate_axes


PASSES_CSV = Path(__file__).with_name('inner_passes.csv')
PASS_NUMBERS = None  # All passes, or 1-based CSV rows such as [2, 5].
OUTPUT_FILE = None  # Set to a path such as "inner_3He_survey.pdf" to save.
OOS_OPTIONS = {"scope": 'C', "tof": 2, "freq": "10min", "mrange": (10, 80)}


def plot_survey(passes_csv=PASSES_CSV, *, pass_numbers=None, **oos_options):
    """Read the pass CSV and draw each time window on its own axis."""
    passes = pd.read_csv(Path(passes_csv).expanduser(), usecols=["Start_UTC", "Stop_UTC"])
    if passes.empty:
        raise ValueError("The pass CSV contains no periods to plot.")
    if pass_numbers is not None:
        numbers = list(pass_numbers)
        if not numbers or any(
            isinstance(number, bool) or not isinstance(number, Integral) or not 1 <= number <= len(passes)
            for number in numbers
        ):
            raise ValueError(f"Choose one or more pass numbers from 1 to {len(passes)}.")
        passes = passes.iloc[[number - 1 for number in numbers]]

    start_times = pd.to_datetime(passes["Start_UTC"])
    stop_times = pd.to_datetime(passes["Stop_UTC"])

    if not (start_times < stop_times).all():
        raise ValueError("Each selected pass needs a Start_UTC earlier than Stop_UTC.")

    fig, axs = plt.subplots(len(passes), 1, squeeze=False, figsize=(9, 2.5 * len(passes)))
    axs = axs[:, 0]
    try:
        for ax, start, stop in zip(axs, start_times, stop_times):
            pha = SIS_PHA(start, stop)
            pha.plot_oos_spec(ax=ax, **oos_options)
            curate_axes([ax], start, stop)
    except (FileNotFoundError, IndexError, ValueError) as error:
        plt.close(fig)
        raise RuntimeError(f"Could not plot the SIS PHA pass {start} to {stop} UTC: {error}") from error

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.35)
    return fig, axs


if __name__ == "__main__":
    fig, axs = plot_survey(PASSES_CSV, pass_numbers=PASS_NUMBERS, **OOS_OPTIONS)
    if OUTPUT_FILE is not None:
        fig.savefig(Path(OUTPUT_FILE).expanduser(), dpi=300)
    plt.show()
