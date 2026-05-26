#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"))

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec


JOINT_GROUPS = [
    ("Left leg", [0, 1, 2, 3, 4, 5]),
    ("Right leg", [6, 7, 8, 9, 10, 11]),
    ("Waist", [12, 13, 14]),
    ("Left arm", [15, 16, 17, 18, 19, 20, 21]),
    ("Right arm", [22, 23, 24, 25, 26, 27, 28]),
]

JOINT_NAME = {
    0: "LHipPitch",
    1: "LHipRoll",
    2: "LHipYaw",
    3: "LKnee",
    4: "LAnklePitch",
    5: "LAnkleRoll",
    6: "RHipPitch",
    7: "RHipRoll",
    8: "RHipYaw",
    9: "RKnee",
    10: "RAnklePitch",
    11: "RAnkleRoll",
    12: "WaistYaw",
    13: "WaistRoll",
    14: "WaistPitch",
    15: "LShoulderPitch",
    16: "LShoulderRoll",
    17: "LShoulderYaw",
    18: "LElbow",
    19: "LWristRoll",
    20: "LWristPitch",
    21: "LWristYaw",
    22: "RShoulderPitch",
    23: "RShoulderRoll",
    24: "RShoulderYaw",
    25: "RElbow",
    26: "RWristRoll",
    27: "RWristPitch",
    28: "RWristYaw",
}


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
    return h5_file[key][:]


def ensure_matrix(data):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D joint dataset, got shape {data.shape}")
    return data


def make_file_tag(start_idx: int, end_idx: int, explicit_tag):
    if explicit_tag:
        return explicit_tag
    return f"{start_idx}_{end_idx}"


parser = argparse.ArgumentParser(description="Plot joint position command/feedback tracking")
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
    help="End sample index to plot. Follows Python slicing, so this index is exclusive.",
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
    help="Optional filename tag. Default: inferred from sample range",
)
args = parser.parse_args()

log_file_path, log_dir = get_log_file_path(args.log_file)
log_file_path = log_file_path.resolve()
log_dir = log_dir.resolve()
if not log_file_path.exists():
    raise FileNotFoundError(log_file_path)

figure_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else log_dir / "assets"
figure_dir.mkdir(parents=True, exist_ok=True)

with h5py.File(log_file_path, "r") as f:
    fbk = ensure_matrix(read_h5_dataset(f, "fbk/jpos"))
    cmd = ensure_matrix(read_h5_dataset(f, "ctrl/jpos_d"))

T = min(fbk.shape[0], cmd.shape[0])
start_idx = max(0, args.initial_timestamp)
end_idx = min(args.end_timestamp, T) if args.end_timestamp is not None else T
if start_idx >= end_idx:
    raise RuntimeError("No samples remain after applying the timestamp range")

fbk = fbk[start_idx:end_idx]
cmd = cmd[start_idx:end_idx]
t = np.arange(start_idx, end_idx)

max_joint_index = min(fbk.shape[1], cmd.shape[1]) - 1
groups = [
    (name, [idx for idx in indices if idx <= max_joint_index])
    for name, indices in JOINT_GROUPS
]
groups = [(name, indices) for name, indices in groups if indices]
if not groups:
    raise RuntimeError(f"No joint groups fit joint dimension {max_joint_index + 1}")

height_ratios = [len(indices) for _, indices in groups]
fig = plt.figure(figsize=(11, 12))
gs = GridSpec(len(groups), 1, height_ratios=height_ratios)
axes = [fig.add_subplot(gs[i, 0]) for i in range(len(groups))]
color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

for ax, (group_name, indices) in zip(axes, groups):
    for k, joint_idx in enumerate(indices):
        color = color_cycle[k % len(color_cycle)]
        joint_name = JOINT_NAME.get(joint_idx, f"q{joint_idx + 1}")

        ax.plot(
            t,
            fbk[:, joint_idx],
            linestyle="--",
            color=color,
            label=f"fbk {joint_name}",
        )
        ax.plot(
            t,
            cmd[:, joint_idx],
            linestyle="-",
            color=color,
            linewidth=2,
            alpha=0.5,
            label=f"cmd {joint_name}",
        )

    ax.grid(True)
    ax.set_ylabel("q [rad]")
    ax.set_title(group_name)

    handles, labels = ax.get_legend_handles_labels()
    fbk_handles_labels = [
        (handle, label.replace("fbk ", ""))
        for handle, label in zip(handles, labels)
        if label.startswith("fbk ")
    ]
    if fbk_handles_labels:
        fbk_handles, fbk_labels = zip(*fbk_handles_labels)
        ax.legend(fbk_handles, fbk_labels, ncol=3, fontsize=9, loc="best")

axes[-1].set_xlabel("Time step")
fig.suptitle("Joint position tracking")
fig.tight_layout(rect=[0, 0, 1, 0.98])

file_tag = make_file_tag(start_idx, end_idx, args.tag)
save_path = figure_dir / f"joint_position_tracking_{file_tag}.png"
fig.savefig(save_path, dpi=300)

err = cmd - fbk
err_norm = np.linalg.norm(err, axis=1)
print(f"saved joint tracking: {save_path}")
print(f"samples: {len(t)}")
print(f"sample range: {start_idx} ~ {end_idx}")
print(
    "joint error norm mean/max/final [rad]: "
    f"{err_norm.mean():.6f} / {err_norm.max():.6f} / {err_norm[-1]:.6f}"
)
for group_name, indices in groups:
    group_err = err[:, indices]
    group_rms = np.sqrt(np.mean(group_err**2))
    print(f"{group_name} RMS error [rad]: {group_rms:.6f}")

if args.show:
    plt.show()
else:
    plt.close(fig)
