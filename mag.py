"""Solar Orbiter MAG data and magnetic-field vector plots."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import solopy.read_solo as read_solo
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
        self.dat = read_solo.load_mag(self.start, self.stop, resolution, data_dir=root)

    def plot_vector(self, ax=None):
        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(figsize=(8, 2.5))

        colors = ["tomato", "darkgreen", "blue", "black"]
        names = ['B$_R$','B$_T$','B$_N$','|B|']
        for i in np.arange(4): 
            ax.plot(self.dat["EPOCH"], self.dat['B_RTN'][:,i], color=colors[i], linewidth=0.75)
            ax.annotate(names[i], xy=(1.005, 0.75-0.19*i), xycoords="axes fraction", 
                        ha="left", color=colors[i], fontsize=12)
        ax.set_ylabel("Magnetic field (nT)", fontsize=8)
        if standalone:
            curate_axes([ax], self.start, self.stop, year=self.start.year)
            fig.tight_layout()
        return fig, ax
    
if __name__ == '__main__':
    start, stop = pd.to_datetime('2025-05-16T02:00:00'), pd.to_datetime('2025-05-16T16:00:00')
    output_dir = '/Users/shart/Nextcloud/Shared/NC_Hart/solo/HCS_Dropouts/'
    mag = MAG(start, stop, resolution='1min', output_dir=output_dir)
    mag.plot_vector()
