#!/usr/bin/env python3

import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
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
        return None

    data = h5_file[key][:]
    if data.ndim == 2 and data.shape[1] == 1:
        data = data[:, 0]
    return data


def require_h5_dataset(h5_file, key):
    data = read_h5_dataset(h5_file, key)
    if data is not None:
        return data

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


def reshape_vec3(data):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(-1, 3)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"Expected vec3 dataset, got shape {data.shape}")
    return data


def low_pass_filter_series(ref, alpha):
    ref = np.asarray(ref, dtype=np.float64)
    if ref.shape[0] == 0:
        return ref.copy()

    alpha_values = np.asarray(alpha, dtype=np.float64)
    if alpha_values.ndim == 0:
        alpha_values = np.full(ref.shape[0], float(alpha_values))
    else:
        alpha_values = alpha_values.reshape(-1)
        if alpha_values.shape[0] < ref.shape[0]:
            alpha_values = np.pad(
                alpha_values,
                (0, ref.shape[0] - alpha_values.shape[0]),
                mode="edge",
            )
        alpha_values = alpha_values[: ref.shape[0]]

    filtered = np.empty_like(ref)
    filtered[0] = ref[0]
    for i in range(1, ref.shape[0]):
        a = np.clip(alpha_values[i], 0.0, 1.0)
        filtered[i] = a * ref[i] + (1.0 - a) * filtered[i - 1]
    return filtered


def parse_tracking_h5(log_file_path: Path, fallback_alpha: float):
    try:
        import h5py
    except ModuleNotFoundError:
        raise SystemExit("h5py is required. Install it with `pip install h5py`.")

    try:
        with h5py.File(log_file_path, "r") as f:
            com_meas = reshape_vec3(require_h5_dataset(f, "fbk/upper_body_com"))
            com_ref = reshape_vec3(require_h5_dataset(f, "ctrl/upper_body_com_ref"))
            com_ref_filtered_raw = read_h5_dataset(f, "ctrl/upper_body_com_ref_filtered")
            alpha = read_h5_dataset(f, "ctrl/upper_body_com_ref_lpf_alpha")
            if "time" in f:
                time = np.asarray(require_h5_dataset(f, "time"), dtype=np.float64)
            else:
                time = None
    except OSError as e:
        raise SystemExit(
            f"Failed to open {log_file_path}: {e}\n"
            "This usually means the HDF5 log was not closed/flushed cleanly. "
            "Close the simulator window normally and use the newly created log."
        )

    T = min(com_meas.shape[0], com_ref.shape[0])
    if com_ref_filtered_raw is not None:
        com_ref_filtered = reshape_vec3(com_ref_filtered_raw)
        T = min(T, com_ref_filtered.shape[0])
    else:
        com_ref_filtered = None
    if alpha is not None:
        alpha = np.asarray(alpha, dtype=np.float64).reshape(-1)
        T = min(T, alpha.shape[0])
    if time is not None:
        T = min(T, time.shape[0])

    if T == 0:
        raise RuntimeError(f"No upper-body CoM samples found in {log_file_path}")

    sample_idx = np.arange(T)
    time = time[:T] if time is not None else sample_idx.astype(np.float64)
    com_meas = com_meas[:T]
    com_ref = com_ref[:T]
    alpha = alpha[:T] if alpha is not None else np.full(T, fallback_alpha)
    if com_ref_filtered is None:
        com_ref_filtered = low_pass_filter_series(com_ref, alpha)
    else:
        com_ref_filtered = com_ref_filtered[:T]

    return sample_idx, time, com_meas, com_ref, com_ref_filtered, alpha


def parse_vec_field(line, label, stop_labels):
    if f"{label}=" not in line:
        return None
    tail = line.split(f"{label}=", 1)[1]
    end = len(tail)
    for stop_label in stop_labels:
        pos = tail.find(f"{stop_label}=")
        if pos >= 0:
            end = min(end, pos)
    pipe_pos = tail.find("|")
    if pipe_pos >= 0:
        end = min(end, pipe_pos)

    values = [float(x) for x in tail[:end].split()[:3]]
    if len(values) != 3:
        return None
    return values


def parse_alpha_field(line):
    match = re.search(r"lpf_alpha=([-+0-9.eE]+)", line)
    return float(match.group(1)) if match else None


def parse_tracking_log(log_file_path: Path, fallback_alpha: float):
    loops = []
    com_meas = []
    com_ref = []
    com_ref_filtered = []
    alpha = []

    for raw_line in log_file_path.read_text(errors="ignore").splitlines():
        line = raw_line.strip()
        loop_match = re.search(r"\[ FSM_ROM2FullOrderState \] loop=(\d+)", line)
        if not loop_match:
            continue

        meas = parse_vec_field(line, "com_meas", ["com_ref", "com_ref_filt"])
        ref = parse_vec_field(line, "com_ref", ["com_ref_filt", "lpf_alpha"])
        filt = parse_vec_field(line, "com_ref_filt", ["lpf_alpha"])
        if meas is None or ref is None:
            continue

        loops.append(int(loop_match.group(1)))
        com_meas.append(meas)
        com_ref.append(ref)
        com_ref_filtered.append(filt if filt is not None else ref)
        alpha.append(parse_alpha_field(line) or fallback_alpha)

    if len(loops) == 0:
        raise RuntimeError(f"No com_meas/com_ref samples found in {log_file_path}")

    com_ref = np.asarray(com_ref, dtype=np.float64)
    com_ref_filtered = np.asarray(com_ref_filtered, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    has_filtered = any("com_ref_filt=" in line for line in log_file_path.read_text(errors="ignore").splitlines())
    if not has_filtered:
        com_ref_filtered = low_pass_filter_series(com_ref, alpha)

    loops = np.asarray(loops, dtype=np.int64)
    return (
        loops,
        loops.astype(np.float64),
        np.asarray(com_meas, dtype=np.float64),
        com_ref,
        com_ref_filtered,
        alpha,
    )


def alpha_label(alpha):
    alpha = np.asarray(alpha, dtype=np.float64).reshape(-1)
    if alpha.size == 0:
        return "alpha=unknown"
    if np.allclose(alpha, alpha[0]):
        return f"alpha={alpha[0]:.4g}"
    return f"alpha variable [{alpha.min():.4g}, {alpha.max():.4g}]"


parser = argparse.ArgumentParser(
    description="Plot measured, filtered, and raw reference upper capsule CoM tracking data"
)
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
    help="Simulation timestep used to convert text-log loop index to seconds",
)
parser.add_argument(
    "--alpha",
    type=float,
    default=0.01,
    help="Fallback LPF alpha used when filtered data is not present in the log",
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
    help="Show the plot window after saving",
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
    loops, t, meas, ref, filtered, alpha = parse_tracking_h5(log_file_path, args.alpha)
else:
    loops, t, meas, ref, filtered, alpha = parse_tracking_log(log_file_path, args.alpha)
    t = t * args.dt

mask = loops >= args.initial_timestamp
if args.end_timestamp is not None:
    mask &= loops <= args.end_timestamp

loops = loops[mask]
t = t[mask]
meas = meas[mask]
ref = ref[mask]
filtered = filtered[mask]
alpha = alpha[mask]

if len(loops) == 0:
    raise RuntimeError("No samples remain after applying the timestamp range")

axis_names = ["x-axis", "y-axis", "z-axis"]
color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

duration = t[-1] - t[0]
if args.tag:
    file_tag = args.tag
elif abs(duration - round(duration)) < 1e-9:
    file_tag = f"{int(round(duration))}s"
else:
    file_tag = f"{duration:.2f}s".replace(".", "p")

alpha_text = alpha_label(alpha)
fig = plt.figure(figsize=(10, 7))
gs = GridSpec(3, 1)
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
        filtered[:, i],
        linestyle="-",
        color=color_cycle[i],
        linewidth=2.0,
        label=f"filtered ref {axis_names[i]}",
    )
    axes[i].plot(
        t,
        ref[:, i],
        linestyle=":",
        color="0.25",
        linewidth=1.5,
        alpha=0.8,
        label=f"raw ref {axis_names[i]}",
    )
    axes[i].grid(True)
    axes[i].set_xlabel("Time [s]" if is_h5 else f"Time [s], dt={args.dt:g}")
    axes[i].set_ylabel("p_CoM [m]")

for ax in axes:
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, ncol=3, fontsize=8, loc="best")

fig.suptitle(f"Upper capsule CoM tracking with LPF ({alpha_text})")
fig.tight_layout()
tracking_save_path = figure_dir / f"upper_capsule_filter_tracking_{file_tag}.png"
fig.savefig(tracking_save_path, dpi=300)

raw_error = np.abs(meas - ref)
filtered_error = np.abs(meas - filtered)
error_fig = plt.figure(figsize=(10, 7))
error_gs = GridSpec(3, 1)
error_axes = [error_fig.add_subplot(error_gs[i, 0]) for i in range(3)]

for i in range(3):
    error_axes[i].plot(
        t,
        filtered_error[:, i],
        linestyle="-",
        color=color_cycle[i],
        linewidth=2.0,
        label=f"|meas-filtered| {axis_names[i]}",
    )
    error_axes[i].plot(
        t,
        raw_error[:, i],
        linestyle=":",
        color="0.25",
        linewidth=1.5,
        alpha=0.8,
        label=f"|meas-raw| {axis_names[i]}",
    )
    error_axes[i].grid(True)
    error_axes[i].set_xlabel("Time [s]" if is_h5 else f"Time [s], dt={args.dt:g}")
    error_axes[i].set_ylabel("|p_CoM error| [m]")

for ax in error_axes:
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, ncol=2, fontsize=8, loc="best")

error_fig.suptitle(f"Upper capsule CoM tracking error with LPF ({alpha_text})")
error_fig.tight_layout()
error_save_path = figure_dir / f"upper_capsule_filter_error_{file_tag}.png"
error_fig.savefig(error_save_path, dpi=300)

signed_raw_error = ref - meas
signed_filtered_error = filtered - meas
signed_error_fig = plt.figure(figsize=(10, 7))
signed_error_gs = GridSpec(3, 1)
signed_error_axes = [signed_error_fig.add_subplot(signed_error_gs[i, 0]) for i in range(3)]

for i in range(3):
    signed_error_axes[i].axhline(0.0, linestyle="-", color="0.75", linewidth=1.0)
    signed_error_axes[i].plot(
        t,
        signed_filtered_error[:, i],
        linestyle="-",
        color=color_cycle[i],
        linewidth=2.0,
        label=f"filtered-meas {axis_names[i]}",
    )
    signed_error_axes[i].plot(
        t,
        signed_raw_error[:, i],
        linestyle=":",
        color="0.25",
        linewidth=1.5,
        alpha=0.8,
        label=f"raw-meas {axis_names[i]}",
    )
    signed_error_axes[i].grid(True)
    signed_error_axes[i].set_xlabel("Time [s]" if is_h5 else f"Time [s], dt={args.dt:g}")
    signed_error_axes[i].set_ylabel("signed error [m]")

for ax in signed_error_axes:
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, ncol=2, fontsize=8, loc="best")

signed_error_fig.suptitle(f"Upper capsule CoM signed tracking error with LPF ({alpha_text})")
signed_error_fig.tight_layout()
signed_error_save_path = figure_dir / f"upper_capsule_filter_signed_error_{file_tag}.png"
signed_error_fig.savefig(signed_error_save_path, dpi=300)

raw_err_norm = np.linalg.norm(ref - meas, axis=1)
filtered_err_norm = np.linalg.norm(filtered - meas, axis=1)
print(f"saved tracking: {tracking_save_path}")
print(f"saved error: {error_save_path}")
print(f"saved signed error: {signed_error_save_path}")
print(f"samples: {len(t)}")
print(f"time range: {t[0]:.3f}s ~ {t[-1]:.3f}s")
print(f"filter: {alpha_text}")
print(
    "raw ref error mean/max/final [m]: "
    f"{raw_err_norm.mean():.6f} / {raw_err_norm.max():.6f} / {raw_err_norm[-1]:.6f}"
)
print(
    "filtered ref error mean/max/final [m]: "
    f"{filtered_err_norm.mean():.6f} / {filtered_err_norm.max():.6f} / {filtered_err_norm[-1]:.6f}"
)
print(
    "signed raw ref error mean [m] xyz: "
    f"{signed_raw_error.mean(axis=0)[0]:+.6f}, "
    f"{signed_raw_error.mean(axis=0)[1]:+.6f}, "
    f"{signed_raw_error.mean(axis=0)[2]:+.6f}"
)
print(
    "signed filtered ref error mean [m] xyz: "
    f"{signed_filtered_error.mean(axis=0)[0]:+.6f}, "
    f"{signed_filtered_error.mean(axis=0)[1]:+.6f}, "
    f"{signed_filtered_error.mean(axis=0)[2]:+.6f}"
)

if args.show:
    plt.show()
else:
    plt.close(fig)
    plt.close(error_fig)
    plt.close(signed_error_fig)
