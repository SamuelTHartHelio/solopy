"""Solar Orbiter MAG data and magnetic-field vector plots."""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import solopy.read_solo as read_solo
from solopy.solopy_utils import curate_axes


class MAG:
    """Load MAG CDFs for a UTC time window at a native or coarser cadence."""

    def __init__(self, start, stop, resolution=None, output_dir=None, *, cadence=None, data_dir=None):
        self.start = pd.to_datetime(start, utc=True).tz_convert(None)
        self.stop = pd.to_datetime(stop, utc=True).tz_convert(None)
        if not self.start < self.stop:
            raise ValueError("start must be earlier than stop")
        requested = cadence if cadence is not None else resolution
        self.cadence = pd.to_timedelta("1min" if requested is None else requested)
        native = {"1min": pd.Timedelta("1min"), "4sec": pd.Timedelta("4sec")}
        if cadence is not None and resolution is not None:
            if resolution not in native:
                raise ValueError("With cadence=, resolution must be '4sec' or '1min'.")
            native = {resolution: native[resolution]}
        self.resolution = next(
            (name for name, interval in native.items()
             if self.cadence >= interval and self.cadence % interval == pd.Timedelta(0)),
            None,
        )
        if self.resolution is None:
            raise ValueError(f"MAG cadence must be a positive integer multiple of {' or '.join(native)}.")
        interval = native[self.resolution]

        self.output_dir = output_dir
        root = None if data_dir is None else Path(data_dir).expanduser()
        self.dat = read_solo.load_mag(self.start, self.stop, self.resolution, data_dir=root)
        if self.cadence > interval:
            self.dat = self._rebin_vector()

    def _rebin_vector(self):
        """Average the RTN vector in full time bins and leave empty bins blank."""
        epochs = pd.DatetimeIndex(self.dat["EPOCH"])
        keep = (epochs >= self.start) & (epochs < self.stop)
        vectors = pd.DataFrame(self.dat["B_RTN"][keep, :3], index=epochs[keep])
        vectors = vectors.where(np.isfinite(vectors).all(axis=1), axis=0)
        averaged = vectors.resample(self.cadence, origin=self.start).mean()
        averaged = averaged.loc[averaged.index + self.cadence <= self.stop]
        return read_solo._set_mag_vectors({
            "EPOCH": averaged.index + self.cadence / 2,
            "B_RTN": averaged.to_numpy(),
        })

    def plot_vector(self, ax=None):
        standalone = ax is None
        if standalone:
            _, ax = plt.subplots(figsize=(8, 2.5))
        fig = ax.figure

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

    def plot_angles(self, axs=None):
        """Plot RTN elevation above azimuth and return the figure and axes."""
        standalone = axs is None
        if standalone:
            fig, axs = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
        if len(axs) != 2 or axs[0] is axs[1] or axs[0].figure is not axs[1].figure:
            raise ValueError("axs must contain two distinct axes from the same figure")
        theta_ax, phi_ax = axs

        time = np.asarray(self.dat["EPOCH"])
        theta_ax.plot(time, self.dat["B_th"], color="black", linewidth=0.75)
        theta_ax.set_ylabel(r"$B_\theta$ (°)", fontsize=10)
        theta_ax.set_ylim(-90, 90)

        phi = np.asarray(self.dat["B_ph"])
        # Break the line at the ±180° wrap while preserving both samples.
        wraps = np.flatnonzero(np.abs(np.diff(phi)) > 180) + 1
        phi_ax.plot(np.insert(time, wraps, time[wraps]), np.insert(phi, wraps, np.nan),
                    color="black", linewidth=0.75)
        phi_ax.set_ylabel(r"$B_\phi$ (°)", fontsize=10)
        phi_ax.set_ylim(-180, 180)
        if standalone:
            curate_axes(axs, self.start, self.stop, year=self.start.year)
            fig.tight_layout()
            fig.subplots_adjust(hspace=0.12)
        return fig, axs
    
if __name__ == '__main__':
    start, stop = pd.to_datetime('2025-05-16T02:00:00'), pd.to_datetime('2025-05-16T16:00:00')
    output_dir = '/Users/shart/Nextcloud/Shared/NC_Hart/solo/Async_SEPs/'
    mag = MAG(start, stop, resolution='16sec', output_dir=output_dir)
    mag.plot_vector()
    
    fig, axs = mag.plot_angles()
    fig.savefig(output_dir+'imf_angles.eps')
