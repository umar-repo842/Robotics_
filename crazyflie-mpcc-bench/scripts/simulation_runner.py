#!/usr/bin/env python3
"""
simulation_runner.py
====================
Entrypoint to build the acados OCP solver and launch either the Free-Speed
MPCC controller or the baseline 4-stage cascaded PID controller inside Webots/ROS 2.

Examples:
  python3 scripts/simulation_runner.py --controller mpcc --export-only
  python3 scripts/simulation_runner.py --controller mpcc --duration 65 --rho 1.0 --path circle
  python3 scripts/simulation_runner.py --controller pid --duration 65
"""

import argparse
import signal
import subprocess
import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = BENCH_ROOT / "config" / "controller_params.yaml"


def run_with_timeout(cmd: list[str], duration_sec: float) -> int:
    proc = subprocess.Popen(cmd)
    try:
        return proc.wait(timeout=duration_sec)
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGINT)
        try:
            return proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            return proc.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Crazyflie MPCC vs PID benchmark")
    parser.add_argument(
        "--controller",
        choices=["mpcc", "pid"],
        default="mpcc",
        help="Controller to run (default: mpcc)",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--duration", type=float, default=65.0, help="Run timeout in seconds")
    parser.add_argument("--target-z", type=float, default=1.0)
    parser.add_argument("--rho", type=float, default=1.0, help="Circle radius [m]")
    parser.add_argument("--path", choices=["hover", "line", "circle"], default="circle")
    parser.add_argument(
        "--use-ros-launch",
        action="store_true",
        help="Invoke full Webots+ROS2 launch (`ros2 launch cf_drone crazyflie.launch.py`)",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Compile and sanity-check the acados MPCC solver without starting ROS 2",
    )
    args = parser.parse_args()

    if args.controller == "mpcc":
        from mpcc_solver import export_solver

        export_solver(config_path=args.config, sanity_check=True)
        if args.export_only:
            return

    if args.use_ros_launch:
        if args.controller == "mpcc":
            cmd = [
                "ros2",
                "launch",
                "cf_drone",
                "crazyflie.launch.py",
                "controller_mode:=mpcc",
                f"target_z:={args.target_z}",
                f"reference_path:={args.path}",
                f"circle_radius:={args.rho}",
            ]
        else:
            cmd = [
                "ros2",
                "launch",
                "cf_drone",
                "crazyflie.launch.py",
                "controller_mode:=pid",
                f"target_z:={args.target_z}",
            ]
        rc = run_with_timeout(cmd, args.duration)
        sys.exit(rc)

    if args.controller == "mpcc":
        from mpcc_solver import run_ros_node

        run_ros_node(config_path=args.config)
    else:
        from pid_controller import run_pid_node

        run_pid_node(config_path=args.config)


if __name__ == "__main__":
    main()
