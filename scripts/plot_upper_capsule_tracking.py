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
    data = np.asarray(data)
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
            com_meas = reshape_vec3(read_h5_dataset(f, "fbk/upper_body_com"))
            com_ref = reshape_vec3(read_h5_dataset(f, "ctrl/upper_body_com_ref"))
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

    T = min(com_meas.shape[0], com_ref.shape[0])
    if time is not None:
        T = min(T, time.shape[0])

    if T == 0:
        raise RuntimeError(f"No upper-body CoM samples found in {log_file_path}")

    sample_idx = np.arange(T)
    time = time[:T] if time is not None else sample_idx.astype(np.float64)
    return sample_idx, time, com_meas[:T], com_ref[:T]


def parse_tracking_log(log_file_path: Path):
    loops = []
    com_meas = []
    com_ref = []

    current_loop = None

    for raw_line in log_file_path.read_text(errors="ignore").splitlines():
        line = raw_line.strip()

        if line.startswith("[ G118DoFTaskState ] loop="):
            current_loop = int(line.split("loop=", 1)[1].split()[0])
            continue

        if not line.startswith("com_meas=") or current_loop is None:
            continue

        after_meas = line.split("com_meas=", 1)[1]
        meas_str, after_ref = after_meas.split("com_ref=", 1)
        ref_str = after_ref.split("e_com=", 1)[0]

        loops.append(current_loop)
        com_meas.append([float(x) for x in meas_str.split()[:3]])
        com_ref.append([float(x) for x in ref_str.split()[:3]])

    if len(loops) == 0:
        raise RuntimeError(f"No com_meas/com_ref samples found in {log_file_path}")

    return (
        np.asarray(loops, dtype=np.int64),
        np.asarray(loops, dtype=np.float64),
        np.asarray(com_meas, dtype=np.float64),
        np.asarray(com_ref, dtype=np.float64),
    )


parser = argparse.ArgumentParser(description="Plot upper capsule CoM tracking data")
parser.add_argument(
    "log_file",
    type=str,
    help="Log directory/file. For HDF5 logs, pass a directory containing stateData.h5 or the .h5 file.",
)
parser.add_argument(
    "-i",
    "--initial_timestamp",
    type=int,
    default=0,
    help="Initial loop index to plot",
)
parser.add_argument(
    "-e",
    "--end_timestamp",
    type=int,
    default=None,
    help="End loop index to plot",
)
parser.add_argument(
    "--dt",
    type=float,
    default=0.001,
    help="Simulation timestep used to convert loop index to seconds",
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

is_h5 = log_file_path.suffix.lower() in {".h5", ".hdf5"}
if is_h5:
    loops, t, meas, ref = parse_tracking_h5(log_file_path)
else:
    loops, t, meas, ref = parse_tracking_log(log_file_path)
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

axis_names = ["x-axis", "y-axis", "z-axis"]
height_ratios = [3, 3, 3]
color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

duration = t[-1] - t[0]
if args.tag:
    file_tag = args.tag
elif abs(duration - round(duration)) < 1e-9:
    file_tag = f"{int(round(duration))}s"
else:
    file_tag = f"{duration:.2f}s".replace(".", "p")

fig = plt.figure(figsize=(10, 6))
gs = GridSpec(3, 1, height_ratios=height_ratios)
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
        alpha=0.5,
        label=f"ref {axis_names[i]}",
    )
    axes[i].grid(True)
    axes[i].set_xlabel("Time [s]" if is_h5 else f"Time [s], dt={args.dt:g}")
    axes[i].set_ylabel("p_CoM [m]")

for ax in axes:
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, ncol=2, fontsize=9, loc="best")

plt.tight_layout()
tracking_save_path = figure_dir / f"upper_capsule_position_tracking_{file_tag}.png"
plt.savefig(tracking_save_path, dpi=300)

error = np.abs(meas - ref)
error_fig = plt.figure(figsize=(10, 6))
error_gs = GridSpec(3, 1, height_ratios=height_ratios)
error_axes = [error_fig.add_subplot(error_gs[i, 0]) for i in range(3)]

for i in range(3):
    error_axes[i].plot(
        t,
        error[:, i],
        linestyle="-",
        color=color_cycle[i],
        linewidth=2,
        alpha=0.5,
        label=f"error {axis_names[i]}",
    )
    error_axes[i].grid(True)
    error_axes[i].set_xlabel("Time [s]" if is_h5 else f"Time [s], dt={args.dt:g}")
    error_axes[i].set_ylabel("|p_CoM error| [m]")

for ax in error_axes:
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, ncol=2, fontsize=9, loc="best")

error_fig.tight_layout()
error_save_path = figure_dir / f"upper_capsule_position_error_{file_tag}.png"
error_fig.savefig(error_save_path, dpi=300)

pos_err_norm = np.linalg.norm(ref - meas, axis=1)
print(f"saved tracking: {tracking_save_path}")
print(f"saved error: {error_save_path}")
print(f"samples: {len(t)}")
print(f"time range: {t[0]:.3f}s ~ {t[-1]:.3f}s")
print(
    "position error mean/max/final [m]: "
    f"{pos_err_norm.mean():.6f} / {pos_err_norm.max():.6f} / {pos_err_norm[-1]:.6f}"
)

if args.show:
    plt.show()
else:
    plt.close(fig)
    plt.close(error_fig)
