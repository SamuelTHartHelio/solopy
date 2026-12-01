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
BIN_WIDTH_MIN = 30
MARKERS_PER_BIN = 1
FIGSIZE = (7.2, 4)
BAR_COLOR = "#287996"
MEDIAN_COLOR = "#7C3124"
SHOW_MEDIAN = True
IMPULSIVE_COLOR = "navy"
GRADUAL_COLOR = "orange"

SAVE_FIG = False
OUTPUT_DIR = Path("dropout_figures")
FORMATS = ("png", "pdf")
DPI = 220


def plot_duration_histogram(pairs, bin_width=30):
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

    ax.set(xlabel="Dropout duration (minutes)",
           ylabel=f"Complete pairs per {bin_width:g}-minute bin",
           xlim=(0, edges[-1]))
    ax.set_title(
        f"Dropout durations\n{len(pairs)} complete pairs across "
        f"{pairs['Event'].nunique()} event windows",
        loc="left",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def plot_marker_count_histogram(events, bin_width=1):
    """Count dropout and drop-in timestamps together for each event row."""
    if not isinstance(bin_width, (int, np.integer)) or bin_width < 1:
        raise ValueError("The marker bin width must be a positive integer.")
    if events.empty:
        raise ValueError("No event rows to plot.")

    markers = events[["Dropout", "Dropin"]].fillna("")
    counts = sum(
        markers[column].map(lambda cell: sum(bool(item.strip()) for item in cell.split(";")))
        for column in markers
    )
    edges = np.arange(0, counts.max() // bin_width + 2) * bin_width - 0.5

    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    ax.hist(counts, bins=edges, color=BAR_COLOR, edgecolor="white", linewidth=0.8)
    ax.set(xlabel="Dropouts + drop-ins per event", ylabel="Number of events",
           xlim=(edges[0], edges[-1]))
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_title("Dropout and drop-in counts per event", loc="left")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def plot_dropout_class_histogram(events):
    """Count individual dropout classifications by event type."""
    labels = {"R": r"$\mathbf{B}$ rotation", "N": "No IMF change", "D": r"$|B|$ decrease"}
    classes = events.assign(
        Type=events["Type"].str.strip().str.casefold(),
        Class=events["Dropout Class"].fillna("").str.split(";"),
    ).explode("Class")
    classes["Class"] = classes["Class"].str.strip().str.upper()
    classes = classes.loc[classes["Class"].ne("")]
    unexpected = sorted(set(classes["Class"]) - labels.keys())
    if unexpected:
        raise ValueError(f"Unknown dropout classes: {', '.join(unexpected)}")
    if not classes["Type"].isin(["impulsive", "gradual"]).all():
        raise ValueError("Classified dropouts must belong to impulsive or gradual events.")

    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    positions = np.arange(len(labels))
    width = 0.36
    for event_type, color, offset in (
        ("impulsive", IMPULSIVE_COLOR, -width / 2),
        ("gradual", GRADUAL_COLOR, width / 2),
    ):
        counts = classes.loc[classes["Type"].eq(event_type), "Class"].value_counts()
        counts = counts.reindex(labels, fill_value=0)
        ax.bar(positions + offset, counts, width=width, color=color,
               label=f"{event_type.capitalize()} (n={counts.sum()})")
    ax.set_xticks(positions, list(labels.values()))
    ax.set_title("Dropout classification", loc="left")
    ax.set_ylabel("Dropouts")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    return fig, ax


if __name__ == "__main__":
    events = pd.read_csv(Path(EVENTS_FILE).expanduser(), dtype=str)
    pairs, review = extract_durations(events)
    fig, ax = plot_duration_histogram(pairs, bin_width=BIN_WIDTH_MIN)
    count_fig, count_ax = plot_marker_count_histogram(events, bin_width=MARKERS_PER_BIN)
    class_fig, class_ax = plot_dropout_class_histogram(events)
    if SAVE_FIG:
        output_dir = Path(OUTPUT_DIR).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        for figure, filename in ((fig, "dropout_duration_histogram"),
                                 (count_fig, "dropout_marker_count_histogram"),
                                 (class_fig, "dropout_class_histogram")):
            for extension in FORMATS:
                figure.savefig(output_dir / f"{filename}.{extension}", dpi=DPI)
    plt.show()
