#!/usr/bin/env python3
"""
plot_results.py
===============
Generate benchmark figures and summary metrics comparing Free-Speed MPCC
against the baseline 4-stage cascaded PID controller.

Outputs inside --out-dir (default: ../assets):
  - trajectory_comparison.png   (3D trajectory + top-down XY + Z altitude)
  - contouring_lag_errors.png   (e_c, e_l, radial error, and |v_xy| / vs)
  - control_inputs.png          (attitude commands/angles, thrust, and speed progress)

Example:
  python3 scripts/plot_results.py \\
      --mpcc-log /path/to/mpcc_run.log \\
      --pid-csv  /path/to/pid_run.csv
"""

import argparse
import csv
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REF_CSV = BENCH_ROOT / "config" / "track_reference.csv"
DEFAULT_OUT_DIR = BENCH_ROOT / "assets"


def load_reference_csv(ref_csv: Path) -> Dict[str, np.ndarray]:
    xs, ys, zs, ss = [], [], [], []
    with open(ref_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))
            zs.append(float(row["z"]))
            ss.append(float(row["arc_length"]))
    return {
        "x": np.array(xs),
        "y": np.array(ys),
        "z": np.array(zs),
        "s": np.array(ss),
    }


def parse_mpcc_log(log_path: Path) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    with open(log_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    t0_wall = None
    all_rows: List[Dict[str, Any]] = []
    track_rows: List[Dict[str, Any]] = []
    cur: Dict[str, Any] = {}

    for line in lines:
        m_ts = re.search(r"\[(\d+\.\d+)\]", line)
        if m_ts:
            ts = float(m_ts.group(1))
            if t0_wall is None:
                t0_wall = ts
            t = ts - t0_wall
        elif t0_wall is None:
            continue

        m_gen = re.search(
            r"\[MPCC\|(\w+)\|\w+\] px=([-\d.]+) py=([-\d.]+) pz=([-\d.]+) "
            r"\| RPY: R=([-\d.]+)° P=([-\d.]+)° Y=([-\d.]+)° \| vz=([-\d.]+) \| s=([-\d.]+)",
            line,
        )
        if m_gen:
            all_rows.append(
                {
                    "t": t,
                    "phase": m_gen.group(1),
                    "px": float(m_gen.group(2)),
                    "py": float(m_gen.group(3)),
                    "pz": float(m_gen.group(4)),
                    "R_act": float(m_gen.group(5)),
                    "P_act": -float(m_gen.group(6)),
                    "Y_act": float(m_gen.group(7)),
                }
            )

        m_tr = re.search(
            r"\[MPCC\|track\|(\w+)\] px=([-\d.]+) py=([-\d.]+) pz=([-\d.]+) \| s=([-\d.]+)",
            line,
        )
        if m_tr:
            cur = {
                "t": t,
                "phase": "track",
                "px": float(m_tr.group(2)),
                "py": float(m_tr.group(3)),
                "pz": float(m_tr.group(4)),
                "s": float(m_tr.group(5)),
            }

        m_err = re.search(
            r"Errors: e_c=([-\d.]+)m\s+e_l=([-\d.]+)m\s+r_err=([+\-\d.]+)m \(r_actual=([-\d.]+)m\)",
            line,
        )
        if m_err and cur:
            cur.update(
                {
                    "ec": float(m_err.group(1)),
                    "el": float(m_err.group(2)),
                    "r_err": float(m_err.group(3)),
                    "r_act": float(m_err.group(4)),
                }
            )

        m_vel = re.search(
            r"Velocity: vx=([-\d.]+) vy=([-\d.]+) vz=([-\d.]+) speed_xy=([-\d.]+)",
            line,
        )
        if m_vel and cur:
            cur.update(
                {
                    "vx": float(m_vel.group(1)),
                    "vy": float(m_vel.group(2)),
                    "vz": float(m_vel.group(3)),
                    "vxy": float(m_vel.group(4)),
                }
            )

        m_cmd = re.search(
            r"Cmds: R=([-\d.]+)° P=([-\d.]+)° uz=([-\d.]+) vs=([-\d.]+) thr=(\d+)",
            line,
        )
        if m_cmd and cur:
            cur.update(
                {
                    "R_cmd": float(m_cmd.group(1)),
                    "P_cmd": float(m_cmd.group(2)),
                    "uz": float(m_cmd.group(3)),
                    "vs": float(m_cmd.group(4)),
                    "thr": int(m_cmd.group(5)),
                }
            )

        m_act = re.search(
            r"ActRPY: R_act=([-\d.]+)° P_act=([-\d.]+)° Y_act=([-\d.]+)°",
            line,
        )
        if m_act and cur:
            cur.update(
                {
                    "R_act": float(m_act.group(1)),
                    "P_act": float(m_act.group(2)),
                    "Y_act": float(m_act.group(3)),
                }
            )
            track_rows.append(cur)
            all_rows.append(cur)
            cur = {}

    if all_rows:
        all_rows.sort(key=lambda d: d["t"])
        t_start = all_rows[0]["t"]
        for d in all_rows:
            d["t"] -= t_start

    return all_rows, track_rows


def parse_pid_csv(csv_path: Path) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    t0 = float(rows[0]["t_ros"])
    all_rows: List[Dict[str, Any]] = []
    for r in rows:
        px, py, pz = float(r["px"]), float(r["py"]), float(r["pz"])
        sp_x, sp_y, sp_z = float(r["sp_x"]), float(r["sp_y"]), float(r["sp_z"])
        vx, vy, vz = float(r["vx"]), float(r["vy"]), float(r["vz"])

        all_rows.append(
            {
                "t": float(r["t_ros"]) - t0,
                "phase": r["phase"],
                "px": px,
                "py": py,
                "pz": pz,
                "sp_x": sp_x,
                "sp_y": sp_y,
                "sp_z": sp_z,
                "vx": vx,
                "vy": vy,
                "vz": vz,
                "R_act": float(r["roll_deg"]),
                "P_act": float(r["pitch_deg"]),
                "Y_act": float(r["yaw_deg"]),
                "ctrl_thrust": float(r["ctrl_thrust"]),
                "ctrl_roll": float(r["ctrl_roll"]),
                "ctrl_pitch": float(r["ctrl_pitch"]),
            }
        )

    track_rows = [d for d in all_rows if d["phase"] == "track"]
    if track_rows:
        px_a = np.array([d["px"] for d in track_rows])
        py_a = np.array([d["py"] for d in track_rows])
        pz_a = np.array([d["pz"] for d in track_rows])
        sx_a = np.array([d["sp_x"] for d in track_rows])
        sy_a = np.array([d["sp_y"] for d in track_rows])

        th_d = np.unwrap(np.arctan2(py_a, px_a + 1.0))
        th_s = np.unwrap(np.arctan2(sy_a, sx_a + 1.0))
        th_d -= th_d[0]
        th_s -= th_s[0]
        arc_lag = (th_d - th_s) * 1.0  # signed arc lag behind moving setpoint [m]

        r_err = np.sqrt((px_a + 1.0) ** 2 + py_a ** 2) - 1.0
        dz = pz_a - 1.0
        ec_geom = np.sqrt(r_err ** 2 + dz ** 2)

        for idx, d in enumerate(track_rows):
            d["ec"] = float(ec_geom[idx])
            d["el"] = float(arc_lag[idx])
    return all_rows, track_rows


def compute_track_arrays(rows: List[Dict[str, Any]], cx: float = -1.0, cy: float = 0.0, radius: float = 1.0) -> Dict[str, np.ndarray]:
    t = np.array([d["t"] for d in rows])
    px = np.array([d["px"] for d in rows])
    py = np.array([d["py"] for d in rows])
    pz = np.array([d["pz"] for d in rows])
    vx = np.array([d["vx"] for d in rows])
    vy = np.array([d["vy"] for d in rows])
    ec = np.array([d["ec"] for d in rows])
    el = np.array([d["el"] for d in rows])
    ra = np.array([d["R_act"] for d in rows])
    pa = np.array([d["P_act"] for d in rows])

    r_act = np.sqrt((px - cx) ** 2 + (py - cy) ** 2)
    r_err = r_act - radius
    dz = pz - 1.0
    e_3d = np.sqrt(r_err ** 2 + dz ** 2)
    vxy = np.sqrt(vx ** 2 + vy ** 2)

    ang = np.unwrap(np.arctan2(py - cy, px - cx))
    if ang[0] > np.pi:
        ang -= 2.0 * np.pi
    elif ang[0] < -np.pi:
        ang += 2.0 * np.pi
    arc_m = ang * radius

    out: Dict[str, np.ndarray] = {
        "t": t,
        "t_rel": t - t[0],
        "px": px,
        "py": py,
        "pz": pz,
        "ec": ec,
        "el": el,
        "r_err": r_err,
        "dz": dz,
        "e_3d": e_3d,
        "vxy": vxy,
        "R_act": ra,
        "P_act": pa,
        "arc_m": arc_m,
    }
    if "R_cmd" in rows[0]:
        out["R_cmd"] = np.array([d["R_cmd"] for d in rows])
        out["P_cmd"] = np.array([d["P_cmd"] for d in rows])
        out["uz"] = np.array([d["uz"] for d in rows])
        out["vs"] = np.array([d["vs"] for d in rows])
        out["thr"] = np.array([d["thr"] for d in rows])
    if "ctrl_thrust" in rows[0]:
        out["ctrl_thrust"] = np.array([d["ctrl_thrust"] for d in rows])
    return out


def make_plots(
    ref: Dict[str, np.ndarray],
    m_all: List[Dict[str, Any]],
    m_tr: Dict[str, np.ndarray],
    p_all: List[Dict[str, Any]],
    p_tr: Dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    c_mpcc = "#059669"
    c_pid = "#dc2626"

    # ── 1. trajectory_comparison.png (3D + XY top-down + Z altitude) ───────────
    fig = plt.figure(figsize=(18, 5.6))
    fig.suptitle(
        "Crazyflie 3D Trajectory Comparison: Free-Speed MPCC (No Speed Target) vs. 4-PID Cascade",
        fontsize=13,
        fontweight="bold",
    )

    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    ax3d.set_title("3D Circle Tracking (Z = 1.0 m, r = 1.0 m)", fontsize=11)
    ax3d.plot(ref["x"], ref["y"], ref["z"], "k--", lw=1.6, alpha=0.8, label="Reference")
    ax3d.plot(
        p_tr["px"],
        p_tr["py"],
        p_tr["pz"],
        color=c_pid,
        lw=1.7,
        alpha=0.85,
        label=f"4-PID ({p_tr['arc_m'][-1] / (2 * np.pi):.2f} laps)",
    )
    ax3d.plot(
        m_tr["px"],
        m_tr["py"],
        m_tr["pz"],
        color=c_mpcc,
        lw=1.9,
        label=f"Free MPCC ({m_tr['arc_m'][-1] / (2 * np.pi):.2f} laps)",
    )
    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    ax3d.set_zlim(0.85, 1.15)
    ax3d.view_init(elev=28, azim=-55)
    ax3d.legend(fontsize=8.5, loc="upper left")

    ax_xy = fig.add_subplot(1, 3, 2)
    ax_xy.set_title("Top-Down XY Track (Steady-State Tightness vs. Speed)", fontsize=11)
    ax_xy.plot(ref["x"], ref["y"], "k--", lw=1.6, alpha=0.75, label="Reference (r=1.0 m)")
    ax_xy.plot(
        p_tr["px"],
        p_tr["py"],
        color=c_pid,
        lw=2.0,
        alpha=0.85,
        label=f"4-PID (mean |e_c|={p_tr['ec'].mean() * 100:.1f} cm)",
    )
    ax_xy.plot(
        m_tr["px"],
        m_tr["py"],
        color=c_mpcc,
        lw=2.0,
        label=f"Free MPCC (mean |e_c|={m_tr['ec'].mean() * 100:.1f} cm)",
    )
    ax_xy.plot(0.0, 0.0, "k+", ms=11, mew=2, label="Entry (0, 0)")
    ax_xy.set_xlabel("X [m]")
    ax_xy.set_ylabel("Y [m]")
    ax_xy.set_aspect("equal")
    ax_xy.grid(True, alpha=0.35)
    ax_xy.legend(fontsize=8.5, loc="upper left")

    ax_z = fig.add_subplot(1, 3, 3)
    ax_z.set_title("Full-Run Altitude Hold (Takeoff + Hover + Track)", fontsize=11)
    ax_z.plot([d["t"] for d in p_all], [d["pz"] for d in p_all], color=c_pid, lw=1.8, alpha=0.85, label="4-PID Z [m]")
    ax_z.plot([d["t"] for d in m_all], [d["pz"] for d in m_all], color=c_mpcc, lw=2.0, label="Free MPCC Z [m]")
    ax_z.axhline(1.0, color="k", ls="--", lw=1.2, label="Target Z = 1.00 m")
    ax_z.set_xlabel("Simulation Time [s]")
    ax_z.set_ylabel("Altitude Z [m]")
    ax_z.set_ylim(-0.05, 1.20)
    ax_z.grid(True, alpha=0.35)
    ax_z.legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_dir / "trajectory_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── 2. contouring_lag_errors.png ───────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), sharex=True)
    fig.suptitle(
        "Contouring Error (e_c), Lag Error (e_l), and Self-Selected Track Progress",
        fontsize=13,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.set_title("Contouring Error e_c (Perpendicular to Path Tangent)", fontsize=11)
    ax.plot(p_tr["t_rel"], p_tr["ec"] * 100, color=c_pid, lw=1.9, alpha=0.85, label=f"4-PID (mean {p_tr['ec'].mean() * 100:.2f} cm, max {p_tr['ec'].max() * 100:.2f} cm)")
    ax.plot(m_tr["t_rel"], m_tr["ec"] * 100, color=c_mpcc, lw=2.1, label=f"Free MPCC (mean {m_tr['ec'].mean() * 100:.2f} cm, max {m_tr['ec'].max() * 100:.2f} cm)")
    ax.set_ylabel("e_c [cm]")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[0, 1]
    ax.set_title("Lag Error e_l (Along Path Tangent; MPCC Rabbit Tether vs PID Time-Lag)", fontsize=11)
    ax.plot(p_tr["t_rel"], p_tr["el"] * 100, color=c_pid, lw=1.9, alpha=0.85, label=f"4-PID (mean {p_tr['el'].mean() * 100:.2f} cm)")
    ax.plot(m_tr["t_rel"], m_tr["el"] * 100, color=c_mpcc, lw=2.1, label=f"Free MPCC (mean {m_tr['el'].mean() * 100:.2f} cm)")
    ax.axhline(0.0, color="k", ls="--", lw=0.8, alpha=0.6)
    ax.set_ylabel("e_l [cm]")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[1, 0]
    ax.set_title("Signed Radial Error r_err (r_actual - 1.0 m)", fontsize=11)
    ax.plot(p_tr["t_rel"], p_tr["r_err"] * 100, color=c_pid, lw=1.9, alpha=0.85, label=f"4-PID r_err (mean {p_tr['r_err'].mean() * 100:.2f} cm)")
    ax.plot(m_tr["t_rel"], m_tr["r_err"] * 100, color=c_mpcc, lw=2.1, label=f"Free MPCC r_err (mean {m_tr['r_err'].mean() * 100:.2f} cm)")
    ax.axhline(0.0, color="k", ls="--", lw=0.8, alpha=0.6)
    ax.set_xlabel("Time Since Track Start [s]")
    ax.set_ylabel("r_err [cm]")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[1, 1]
    ax.set_title("Cumulative Arc Distance Around 1.0 m Circle", fontsize=11)
    ax.plot(p_tr["t_rel"], p_tr["arc_m"], color=c_pid, lw=2.0, label=f"4-PID: {p_tr['arc_m'][-1]:.2f} m ({p_tr['arc_m'][-1] / (2 * np.pi):.2f} laps)")
    ax.plot(m_tr["t_rel"], m_tr["arc_m"], color=c_mpcc, lw=2.2, label=f"Free MPCC: {m_tr['arc_m'][-1]:.2f} m ({m_tr['arc_m'][-1] / (2 * np.pi):.2f} laps)")
    ax.axhline(2.0 * np.pi, color="purple", ls=":", lw=1.2, label="1 lap (6.283 m)")
    ax.set_xlabel("Time Since Track Start [s]")
    ax.set_ylabel("Arc Progress [m]")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(out_dir / "contouring_lag_errors.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── 3. control_inputs.png ──────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), sharex=True)
    fig.suptitle(
        "Control Inputs, Attitude Authority, and Autonomous Velocity Selection",
        fontsize=13,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.set_title("Roll Angle Response & MPCC Command [deg]", fontsize=11)
    ax.plot(p_tr["t_rel"], p_tr["R_act"], color=c_pid, lw=1.6, alpha=0.85, label="4-PID Actual Roll [deg]")
    ax.plot(m_tr["t_rel"], m_tr["R_act"], color=c_mpcc, lw=2.0, label="Free MPCC Actual Roll [deg]")
    if "R_cmd" in m_tr:
        ax.plot(m_tr["t_rel"], m_tr["R_cmd"], color="#2563eb", lw=1.2, ls="--", alpha=0.8, label="Free MPCC Roll Cmd [deg]")
    ax.set_ylabel("Roll [deg]")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[0, 1]
    ax.set_title("Pitch Angle Response & MPCC Command [deg]", fontsize=11)
    ax.plot(p_tr["t_rel"], p_tr["P_act"], color=c_pid, lw=1.6, alpha=0.85, label="4-PID Actual Pitch [deg]")
    ax.plot(m_tr["t_rel"], m_tr["P_act"], color=c_mpcc, lw=2.0, label="Free MPCC Actual Pitch [deg]")
    if "P_cmd" in m_tr:
        ax.plot(m_tr["t_rel"], m_tr["P_cmd"], color="#2563eb", lw=1.2, ls="--", alpha=0.8, label="Free MPCC Pitch Cmd [deg]")
    ax.set_ylabel("Pitch [deg]")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[1, 0]
    ax.set_title("Collective Thrust Command (MPCC u_z vs. PID PWM)", fontsize=11)
    if "uz" in m_tr:
        ax.plot(m_tr["t_rel"], m_tr["uz"], color=c_mpcc, lw=2.0, zorder=4, label="Free MPCC u_z [m/s^2]")
        ax.axhline(9.81, color="k", ls=":", lw=1.1, label="Hover g = 9.81 m/s^2")
        ax.set_ylabel("MPCC Thrust Accel u_z [m/s^2]", color=c_mpcc)
    if "ctrl_thrust" in p_tr:
        ax2 = ax.twinx()
        ax2.plot(p_tr["t_rel"], p_tr["ctrl_thrust"], color=c_pid, lw=1.0, alpha=0.45, zorder=2, label="4-PID Thrust PWM")
        ax2.set_ylabel("PID Thrust PWM", color=c_pid)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, fontsize=8.5, loc="lower right")
    else:
        ax.legend(fontsize=8.5, loc="lower right")
    ax.set_xlabel("Time Since Track Start [s]")
    ax.grid(True, alpha=0.35)

    ax = axes[1, 1]
    ax.set_title("Horizontal Speed |v_xy| & Self-Selected Progress Rate v_s", fontsize=11)
    ax.plot(p_tr["t_rel"], p_tr["vxy"], color=c_pid, lw=1.9, alpha=0.85, label=f"4-PID |v_xy| (steady {p_tr['vxy'][p_tr['t_rel'] >= 5].mean():.3f} m/s)")
    ax.plot(m_tr["t_rel"], m_tr["vxy"], color=c_mpcc, lw=2.1, label=f"Free MPCC |v_xy| (steady {m_tr['vxy'][m_tr['t_rel'] >= 5].mean():.3f} m/s)")
    if "vs" in m_tr:
        ax.plot(m_tr["t_rel"], m_tr["vs"], color="#2563eb", lw=1.5, ls="--", label=f"MPCC v_s (steady {m_tr['vs'][m_tr['t_rel'] >= 5].mean():.3f} m/s)")
    ax.axhline(0.30, color="gray", ls=":", lw=1.2, label="4-PID Fixed Reference (0.30 m/s)")
    ax.set_xlabel("Time Since Track Start [s]")
    ax.set_ylabel("Speed [m/s]")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="right")

    plt.tight_layout()
    plt.savefig(out_dir / "control_inputs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_summary(m_tr: Dict[str, np.ndarray], p_tr: Dict[str, np.ndarray]) -> None:
    for label, res in [("4-PID Cascade", p_tr), ("Free-Speed MPCC", m_tr)]:
        steady = res["t_rel"] >= 5.0
        ec_rmse = float(np.sqrt(np.mean(res["ec"] ** 2))) * 100.0
        el_abs_mean = float(np.mean(np.abs(res["el"]))) * 100.0
        print(
            f"[{label}] duration={res['t_rel'][-1]:.2f}s | laps={res['arc_m'][-1] / (2 * np.pi):.2f} | "
            f"|e_c| mean={res['ec'].mean() * 100:.2f}cm RMSE={ec_rmse:.2f}cm max={res['ec'].max() * 100:.2f}cm | "
            f"|e_l| mean={el_abs_mean:.2f}cm (signed {res['el'].mean() * 100:+.2f}cm) | "
            f"3D peak={res['e_3d'].max() * 100:.2f}cm | |v_xy| steady={res['vxy'][steady].mean():.3f} m/s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Crazyflie MPCC vs PID benchmark results")
    parser.add_argument("--mpcc-log", type=Path, required=True, help="Path to MPCC console log file")
    parser.add_argument("--pid-csv", type=Path, required=True, help="Path to PID telemetry CSV file")
    parser.add_argument("--ref-csv", type=Path, default=DEFAULT_REF_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    ref = load_reference_csv(args.ref_csv)
    m_all, m_track_rows = parse_mpcc_log(args.mpcc_log)
    p_all, p_track_rows = parse_pid_csv(args.pid_csv)

    m_tr = compute_track_arrays(m_track_rows)
    p_tr = compute_track_arrays(p_track_rows)

    print_summary(m_tr, p_tr)
    make_plots(ref, m_all, m_tr, p_all, p_tr, args.out_dir)
    print(f"Saved plots to {args.out_dir}")


if __name__ == "__main__":
    main()
