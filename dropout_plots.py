"""Make figures from events.csv. Edit the settings and run this file in Spyder."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .dropout_stats import EVENTS_FILE as DEFAULT_EVENTS_FILE, extract_durations
else:
    from dropout_stats import EVENTS_FILE as DEFAULT_EVENTS_FILE, extract_durations


EVENTS_FILE = DEFAULT_EVENTS_FILE
DISTANCE_CSV = EVENTS_FILE.with_name("solar_orbiter_hourly_distance.csv")
DISTANCE_BIN_WIDTH_AU = 0.1
BIN_WIDTH_MIN = 24
MARKERS_PER_BIN = 2
FIGSIZE = (4.5,4.5)
BAR_COLOR = 'dimgray'
MEDIAN_COLOR = "#7C3124"
SHOW_MEDIAN = True
IMPULSIVE_COLOR = "navy"
GRADUAL_COLOR = "orange"
DROPOUT_CLASS_LABELS = {"R": r"$\mathbf{B}$ rotation", "N": "No IMF change", "D": r"$|B|$ decrease"}
DROPOUT_CLASS_COLORS = {"R": "navy", "N": "gray", "D": "orange"}

SAVE_FIG = True
OUTPUT_DIR = EVENTS_FILE.parent
FORMATS = ("eps",)
DPI = 220


def plot_duration_histogram(pairs, bin_width=8):
    """Plot durations from complete dropout–drop-in pairs."""
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("The bin width must be positive and finite.")
    if pairs.empty:
        raise ValueError("No complete dropout–drop-in pairs to plot.")

    durations = pairs["Duration_min"]
    bin_count = max(1, int(np.ceil(durations.max() / bin_width)))
    edges = np.arange(bin_count + 1) * bin_width
    edges[-1] = max(edges[-1], durations.max())

    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    ax.hist(durations, bins=edges, color=BAR_COLOR, edgecolor="white", linewidth=0.8)
    if SHOW_MEDIAN:
        median = durations.median()
        ax.axvline(median, color=MEDIAN_COLOR, linestyle="--", linewidth=1.8,
                   label=f"Median: {median:g} min")
        ax.legend(frameon=False)

    ax.set(xlabel="Dropout Duration (min)",
           ylabel=f"Pairs per {bin_width:g}-minute Bin",
           xlim=(0, edges[-1]))

    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    #ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def plot_marker_count_histogram(events, bin_width=2):
    """Count dropout and drop-in timestamps together for each event row."""
    if not isinstance(bin_width, (int, np.integer)) or bin_width < 1:
        raise ValueError("The marker bin width must be a positive integer.")
    if events.empty:
        raise ValueError("No event rows to plot.")

    markers = events[["Dropout", "Dropin"]].fillna("")
    counts = sum(markers[column].map(lambda cell: sum(bool(item.strip()) for item in cell.split(";")))
                 for column in markers)
    edges = np.arange(0, counts.max() // bin_width + 2) * bin_width - 0.5
    median = counts.median()

    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    ax.axvline(median, color=MEDIAN_COLOR, linestyle="--", linewidth=1.8,
               label=f"Median: {median:g}")
    ax.legend(frameon=False)
        
    ax.hist(counts, bins=edges, color=BAR_COLOR, edgecolor="white", linewidth=0.8)
    ax.set(xlabel="Dropouts + Dropins per event", ylabel="Number of Events", xlim=(edges[0], edges[-1]))
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    return fig, ax


def _dropout_classes(events):
    classes = events.assign(Type=events["Type"].str.strip().str.casefold(),
                            Class=events["Dropout Class"].fillna("").str.split(";")).explode("Class")
    classes["Class"] = classes["Class"].str.strip().str.upper()
    classes = classes.loc[classes["Class"].ne("")]
    unexpected = sorted(set(classes["Class"]) - DROPOUT_CLASS_LABELS.keys())
    if unexpected:
        raise ValueError(f"Unknown dropout classes: {', '.join(unexpected)}")
    if not classes["Type"].isin(["impulsive", "gradual"]).all():
        raise ValueError("Classified dropouts must belong to impulsive or gradual events.")
    return classes


def plot_dropout_class_histogram(events):
    """Count individual dropout classifications by event type."""
    labels = DROPOUT_CLASS_LABELS
    classes = _dropout_classes(events)

    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    positions = np.arange(len(labels))
    width = 0.36
    for event_type, color, offset in (("impulsive", IMPULSIVE_COLOR, -width / 2),
                                      ("gradual", GRADUAL_COLOR, width / 2)):
        counts = classes.loc[classes["Type"].eq(event_type), "Class"].value_counts()
        counts = counts.reindex(labels, fill_value=0)
        ax.bar(positions + offset, counts, width=width, color=color,
               label=f"{event_type.capitalize()} (n={counts.sum()})")
    ax.set_xticks(positions, list(labels.values()))
    ax.set_ylabel("Number of Dropouts")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    #ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    return fig, ax


def plot_dropout_classes_by_distance(events, distance_csv, bin_width=0.05):
    """Stack dropout class counts and overlay a line of hourly orbit samples."""
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("The distance bin width must be positive and finite.")
    start = pd.to_datetime(events["Start"], format="mixed", utc=True)
    stop = pd.to_datetime(events["Stop"], format="mixed", utc=True)
    if not (start < stop).all():
        raise ValueError("Each event needs a Start before its Stop.")
    midpoints = start + (stop - start) / 2

    orbit = pd.read_csv(Path(distance_csv).expanduser(), usecols=["Date_UTC", "Radial_Distance_AU"])
    orbit["Date_UTC"] = pd.to_datetime(orbit["Date_UTC"], utc=True)
    orbit = orbit.sort_values("Date_UTC")
    dates = orbit["Date_UTC"]
    radii = pd.to_numeric(orbit["Radial_Distance_AU"], errors="coerce")
    if (len(orbit) < 2 or dates.isna().any() or dates.duplicated().any()
            or not (np.isfinite(radii) & radii.gt(0)).all()):
        raise ValueError("The distance CSV needs at least two unique dates and positive, finite distances.")
    uncovered = ~midpoints.between(dates.iloc[0], dates.iloc[-1])
    if uncovered.any():
        event_ids = ", ".join(events.loc[uncovered, "Event"].astype(str))
        raise ValueError(f"Distance CSV does not cover the midpoints of events: {event_ids}")

    origin = dates.iloc[0]
    distance = np.interp(
        (midpoints - origin).dt.total_seconds(),
        (dates - origin).dt.total_seconds(),
        radii,
    )
    classes = _dropout_classes(events.assign(Distance_AU=distance))
    if classes.empty:
        raise ValueError("No classified dropouts to plot.")
    min_radius, max_radius = radii.min(), radii.max()
    first = int(np.floor(min_radius / bin_width))
    last = max(first + 1, int(np.ceil(max_radius / bin_width)))
    edges = np.arange(first, last + 1) * bin_width
    edges[0] = min(edges[0], min_radius)
    edges[-1] = max(edges[-1], max_radius)

    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    bottom = np.zeros(len(edges) - 1, dtype=int)
    for code, label in DROPOUT_CLASS_LABELS.items():
        counts, _ = np.histogram(classes.loc[classes["Class"].eq(code), "Distance_AU"], bins=edges)
        ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", bottom=bottom,
               color=DROPOUT_CLASS_COLORS[code], edgecolor="white", linewidth=0.8, label=label)
        bottom += counts
    hours, _ = np.histogram(radii, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    orbit_ax = ax.twinx()
    orbit_line, = orbit_ax.plot(
        centers, hours, color="black", linestyle="--",
        linewidth=1.5, label="Orbit sampling",
    )
    orbit_ax.set(ylabel=f"Hours per {bin_width:g} AU bin", ylim=(0, None))
    ax.set(xlabel="Solar Orbiter distance at event midpoint (AU)",
           ylabel=f"Dropouts per {bin_width:g} AU bin", ylim=(0, None))
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    orbit_ax.legend([*handles, orbit_line], [*labels, orbit_line.get_label()], frameon=False)
    return fig, ax


if __name__ == "__main__":
    events = pd.read_csv(Path(EVENTS_FILE).expanduser(), dtype=str)
    pairs, review = extract_durations(events)
    fig, ax = plot_duration_histogram(pairs, bin_width=BIN_WIDTH_MIN)
    count_fig, count_ax = plot_marker_count_histogram(events, bin_width=MARKERS_PER_BIN)
    class_fig, class_ax = plot_dropout_class_histogram(events)
    figures = [(fig, "dropout_duration_histogram"),
               (count_fig, "dropout_marker_count_histogram"),
               (class_fig, "dropout_class_histogram")]
    if Path(DISTANCE_CSV).expanduser().is_file():
        distance_fig, distance_ax = plot_dropout_classes_by_distance(
            events, DISTANCE_CSV, bin_width=DISTANCE_BIN_WIDTH_AU,
        )
        figures.append((distance_fig, "dropout_classes_by_distance"))
    else:
        print(f"Skipping the distance histogram. CSV not found: {DISTANCE_CSV}")
    if SAVE_FIG:
        output_dir = Path(OUTPUT_DIR).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        for figure, filename in figures:
            for extension in FORMATS:
                figure.savefig(output_dir / f"{filename}.{extension}", dpi=DPI)
    plt.show()
