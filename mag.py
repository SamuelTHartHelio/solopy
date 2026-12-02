"""Solar Orbiter MAG data and magnetic-field vector plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from solopy.read_solo import load_mag
from solopy.solopy_utils import curate_axes


class MAG:
    """Load MAG CDFs for a UTC time window at an archive resolution."""

    def __init__(self, start, stop, resolution="1min", output_dir=None, *, data_dir=None):
        self.start = pd.to_datetime(start, utc=True).tz_convert(None)
        self.stop = pd.to_datetime(stop, utc=True).tz_convert(None)
        if not self.start < self.stop:
            raise ValueError("start must be earlier than stop")
        self.resolution = resolution
        self.output_dir = output_dir
        root = None if data_dir is None else Path(data_dir).expanduser()
        self.dat = load_mag(self.start, self.stop, resolution, data_dir=root)

    def plot_vector(self, ax=None):
        """Plot B_R, B_T, B_N, and |B|. Return the figure and plotting axis."""
        standalone = ax is None
        if standalone:
            _, ax = plt.subplots(figsize=(8, 2.5), layout="constrained")

        colors = ("tomato", "darkgreen", "blue", "black")
        for index, (field, label, color) in enumerate(zip(
            self.dat["B_RTN"].T, self.dat["LBL1_B_RTN"], colors,
        )):
            ax.plot(self.dat["EPOCH"], field, color=color, linewidth=0.9)
            ax.annotate(
                label, xy=(1.005, 0.75 - 0.19 * index), xycoords="axes fraction",
                ha="left", color=color, fontsize=12,
            )
        ax.set_ylabel("Magnetic field (nT)", fontsize=8)
        if standalone:
            curate_axes([ax], self.start, self.stop, year=self.start.year)
        return ax.figure, ax
