#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec


def get_log_file_path(path_arg: str):
    path = Path(path_arg).expanduser()
    if path.is_file():
        return path, path.parent
    return path / "stateData.h5", path


def read_h5_dataset(h5_file, key):
    if key not in h5_file:
        available = []
        h5_file.visititems(
            lambda name, item: available.append(name)
            if hasattr(item, "shape")
            else None
        )
        raise KeyError(
            f"Dataset '{key}' not found. Available datasets: "
            f"{', '.join(available) if available else '(none)'}"
        )

    data = h5_file[key][:]
    if data.ndim == 2 and data.shape[1] == 1:
        data = data[:, 0]
    return data


def reshape_vec3(data):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(-1, 3)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"Expected vec3 dataset, got shape {data.shape}")
    return data


def parse_tracking_h5(log_file_path: Path):
    try:
        import h5py
    except ModuleNotFoundError:
        raise SystemExit("h5py is required. Install it with `pip install h5py`.")

    try:
        with h5py.File(log_file_path, "r") as f:
            meas = reshape_vec3(read_h5_dataset(f, "fbk/right_hand_pos"))
            ref = reshape_vec3(read_h5_dataset(f, "ctrl/right_hand_pos_ref"))
            if "time" in f:
                time = np.asarray(read_h5_dataset(f, "time"), dtype=np.float64)
            else:
                time = None
    except OSError as e:
        raise SystemExit(
            f"Failed to open {log_file_path}: {e}\n"
            "This usually means the HDF5 log was not closed/flushed cleanly. "
            "Close the simulator window normally and use the newly created log."
        )

    T = min(meas.shape[0], ref.shape[0])
    if time is not None:
        T = min(T, time.shape[0])

    if T == 0:
        raise RuntimeError(f"No right-hand tracking samples found in {log_file_path}")

    sample_idx = np.arange(T)
    has_time = time is not None
    time = time[:T] if has_time else sample_idx.astype(np.float64)
    return sample_idx, time, meas[:T], ref[:T], has_time


def make_file_tag(duration: float, explicit_tag):
    if explicit_tag:
        return explicit_tag
    if abs(duration - round(duration)) < 1e-9:
        return f"{int(round(duration))}s"
    return f"{duration:.2f}s".replace(".", "p")


def plot_tracking(t, meas, ref, axis_names, color_cycle, xlabel, save_path):
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(3, 1, height_ratios=[3, 3, 3])
    axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]

    for i in range(3):
        axes[i].plot(
            t,
            meas[:, i],
            linestyle="--",
            color=color_cycle[i],
            label=f"meas {axis_names[i]}",
        )
        axes[i].plot(
            t,
            ref[:, i],
            linestyle="-",
            color=color_cycle[i],
            linewidth=2,
            alpha=0.55,
            label=f"ref {axis_names[i]}",
        )
        axes[i].grid(True)
        axes[i].set_xlabel(xlabel)
        axes[i].set_ylabel("p_right_hand [m]")

    fig.suptitle("Right hand position tracking")
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, ncol=2, fontsize=9, loc="best")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    return fig


def plot_error(t, meas, ref, axis_names, color_cycle, xlabel, save_path):
    error = np.abs(meas - ref)
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(3, 1, height_ratios=[3, 3, 3])
    axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]

    for i in range(3):
        axes[i].plot(
            t,
            error[:, i],
            linestyle="-",
            color=color_cycle[i],
            linewidth=2,
            alpha=0.65,
            label=f"error {axis_names[i]}",
        )
        axes[i].grid(True)
        axes[i].set_xlabel(xlabel)
        axes[i].set_ylabel("|p_right_hand error| [m]")

    fig.suptitle("Right hand position tracking error")
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, ncol=2, fontsize=9, loc="best")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    return fig, np.linalg.norm(ref - meas, axis=1)


parser = argparse.ArgumentParser(description="Plot right hand position tracking data")
parser.add_argument(
    "log_file",
    type=str,
    help="Log directory/file. Pass a directory containing stateData.h5 or the .h5 file.",
)
parser.add_argument(
    "-i",
    "--initial_timestamp",
    type=int,
    default=0,
    help="Initial sample index to plot",
)
parser.add_argument(
    "-e",
    "--end_timestamp",
    type=int,
    default=None,
    help="End sample index to plot",
)
parser.add_argument(
    "--dt",
    type=float,
    default=0.001,
    help="Fallback timestep used if the HDF5 log has no time dataset",
)
parser.add_argument(
    "-o",
    "--output_dir",
    type=str,
    default=None,
    help="Directory to save the figure. Default: <log dir>/assets",
)
parser.add_argument(
    "--show",
    action="store_true",
    default=True,
    help="Show the plot window after saving. This is the default.",
)
parser.add_argument(
    "--no-show",
    dest="show",
    action="store_false",
    help="Save figures without opening plot windows.",
)
parser.add_argument(
    "--tag",
    type=str,
    default=None,
    help="Optional filename tag. Default: inferred from plotted duration",
)
args = parser.parse_args()

log_file_path, log_dir = get_log_file_path(args.log_file)
log_file_path = log_file_path.resolve()
log_dir = log_dir.resolve()
if not log_file_path.exists():
    raise FileNotFoundError(log_file_path)

figure_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else log_dir / "assets"
figure_dir.mkdir(parents=True, exist_ok=True)

loops, t, meas, ref, has_time = parse_tracking_h5(log_file_path)
if not has_time:
    t = t * args.dt

mask = loops >= args.initial_timestamp
if args.end_timestamp is not None:
    mask &= loops <= args.end_timestamp

loops = loops[mask]
t = t[mask]
meas = meas[mask]
ref = ref[mask]

if len(loops) == 0:
    raise RuntimeError("No samples remain after applying the timestamp range")

duration = t[-1] - t[0]
file_tag = make_file_tag(duration, args.tag)
axis_names = ["x-axis", "y-axis", "z-axis"]
color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
xlabel = "Time [s]" if has_time else f"Time [s], dt={args.dt:g}"

tracking_save_path = figure_dir / f"right_hand_position_tracking_{file_tag}.png"
error_save_path = figure_dir / f"right_hand_position_error_{file_tag}.png"

tracking_fig = plot_tracking(t, meas, ref, axis_names, color_cycle, xlabel, tracking_save_path)
error_fig, err_norm = plot_error(t, meas, ref, axis_names, color_cycle, xlabel, error_save_path)

axis_rms = np.sqrt(np.mean((ref - meas) ** 2, axis=0))
print(f"saved tracking: {tracking_save_path}")
print(f"saved error: {error_save_path}")
print(f"samples: {len(t)}")
print(f"time range: {t[0]:.3f}s ~ {t[-1]:.3f}s")
print(
    "right hand error mean/max/final [m]: "
    f"{err_norm.mean():.6f} / {err_norm.max():.6f} / {err_norm[-1]:.6f}"
)
print(
    "right hand axis RMS error [m] x/y/z: "
    f"{axis_rms[0]:.6f} / {axis_rms[1]:.6f} / {axis_rms[2]:.6f}"
)

if args.show:
    plt.show()
else:
    plt.close(tracking_fig)
    plt.close(error_fig)
