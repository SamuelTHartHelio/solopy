"""Solar Orbiter overview panels for paired anisotropy events."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solopy.sis_pha import SIS_PHA
from solopy.solopy_utils import curate_axes


EVENTS = Path(__file__).with_name("AnisotropyPairs.csv")


def overview_plots(event_num, *, data_dir=None, tof=3, freq="10min", mrange=(10, 80)):
    """Plot SIS-A and SIS-B inverse speed over the catalog's full UTC interval."""
    events = pd.read_csv(EVENTS, skiprows=2, index_col="number")
    event = events.loc[event_num]
    start, stop = pd.to_datetime([event.start_pd, event.stop_pd])
    sis_pha = SIS_PHA(start, stop, data_dir=data_dir)

    fig, axs = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    sis_pha.plot_oos_AB(axs=axs[:2], tof=tof, freq=freq, mrange=mrange)
    curate_axes(axs, start, stop, year=start.year)
    axs[0].set_title(f"Pair {event_num}  ·  Solar Orbiter  ·  {event['solo_dist (AU)']:.2f} AU")
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.04)
    return fig, axs


if __name__ == "__main__":
    fig, axs = overview_plots(5)
    plt.show()
