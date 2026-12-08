#!/usr/bin/env python3
"""
mpcc_solver.py
==============
acados SQP-RTI OCP setup, C-code solver export wrapper, and Free-Speed MPCC
ROS 2 control node for the Crazyflie 2.1 benchmark.

Usage:
  python3 scripts/mpcc_solver.py --export-only   # compile C solver & sanity check
  python3 scripts/mpcc_solver.py                 # run ROS 2 MPCC node (requires ROS 2)
"""

import argparse
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

# Prevent BLAS thread contention at 50 Hz control rate
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import casadi as ca
import numpy as np
import yaml
from acados_template import AcadosOcp, AcadosOcpSolver

from export_quadrotor_model import (
    NP,
    NU,
    NX,
    CirclePath,
    HoverPath,
    LinePath,
    build_quadrotor_model,
)

BENCH_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = BENCH_ROOT / "config" / "controller_params.yaml"
DEFAULT_OCP_DIR = Path(__file__).resolve().parent / "acados_ocp"


def load_mpcc_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["mpcc"]


def build_ocp(
    params: Optional[Dict[str, Any]] = None,
    export_dir: Path = DEFAULT_OCP_DIR,
) -> AcadosOcp:
    """Configure the Free-Speed MPCC acados Optimal Control Problem."""
    cfg = params if params is not None else load_mpcc_config()
    n_horizon = int(cfg["horizon_N"])
    dt = float(cfg["dt"])
    gravity = float(cfg["gravity"])
    tau_att = float(cfg["tau_att"])
    k_linear = float(cfg["k_linear"])
    max_angle_rad = math.radians(float(cfg["max_angle_deg"]))
    uz_min, uz_max = [float(v) for v in cfg["uz_bounds"]]
    vs_min, vs_max = [float(v) for v in cfg["vs_bounds"]]
    dvs_min, dvs_max = [float(v) for v in cfg["dvs_bounds"]]

    model, exprs = build_quadrotor_model(
        tau_att=tau_att, k_linear=k_linear, gravity=gravity
    )

    ocp = AcadosOcp()
    ocp.model = model
    ocp.dims.N = n_horizon
    ocp.dims.np = NP

    ocp.cost.cost_type = "NONLINEAR_LS"
    ocp.cost.cost_type_e = "NONLINEAR_LS"

    ocp.model.cost_y_expr = ca.vertcat(
        exprs["e_c_vec"],
        exprs["e_l"],
        exprs["v_perp_x"],
        exprs["v_perp_y"],
        exprs["vz"],
        exprs["vs"],
        model.u,
    )
    ocp.model.cost_y_expr_e = ca.vertcat(
        exprs["e_c_vec"],
        exprs["e_l"],
        exprs["v_perp_x"],
        exprs["v_perp_y"],
        exprs["vz"],
        exprs["vs"],
    )

    ocp.dims.ny = 12
    ocp.dims.ny_e = 8

    q_diag = np.array(
        [
            float(cfg["Qc"]),
            float(cfg["Qc"]),
            float(cfg["Qc_z"]),
            float(cfg["Ql"]),
            float(cfg["Q_perp"]),
            float(cfg["Q_perp"]),
            float(cfg["Q_vz"]),
            float(cfg["W_vs_reg"]),
        ],
        dtype=float,
    )
    r_diag = np.array(
        [
            float(cfg["R_dtheta"]),
            float(cfg["R_dphi"]),
            float(cfg["R_uz"]),
            float(cfg["R_dvs"]),
        ],
        dtype=float,
    )

    ocp.cost.W = np.diag(np.concatenate([q_diag, r_diag]))
    ocp.cost.W_e = np.diag(q_diag)

    ocp.cost.yref = np.zeros(12, dtype=float)
    ocp.cost.yref[10] = gravity
    ocp.cost.yref_e = np.zeros(8, dtype=float)

    ocp.parameter_values = np.zeros(NP, dtype=float)

    # Hard box bounds on inputs u = [dtheta, dphi, uz, dvs] and states [theta_cmd, phi_cmd, vs]
    ocp.constraints.idxbu = np.array([0, 1, 2, 3])
    ocp.constraints.lbu = np.array([-5.0, -5.0, uz_min, dvs_min], dtype=float)
    ocp.constraints.ubu = np.array([5.0, 5.0, uz_max, dvs_max], dtype=float)

    ocp.constraints.idxbx = np.array([9, 10, 11])
    ocp.constraints.lbx = np.array(
        [-max_angle_rad, -max_angle_rad, vs_min], dtype=float
    )
    ocp.constraints.ubx = np.array(
        [max_angle_rad, max_angle_rad, vs_max], dtype=float
    )

    ocp.constraints.x0 = np.zeros(NX, dtype=float)

    ocp.solver_options.tf = n_horizon * dt
    ocp.solver_options.integrator_type = "ERK"
    ocp.solver_options.nlp_solver_type = "SQP_RTI"
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.qp_solver_cond_N = max(1, n_horizon // 4)
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"

    export_dir.mkdir(parents=True, exist_ok=True)
    ocp.code_export_directory = str(export_dir / "c_generated_code")
    return ocp


def export_solver(
    config_path: Path = DEFAULT_CONFIG_PATH,
    export_dir: Path = DEFAULT_OCP_DIR,
    sanity_check: bool = True,
) -> AcadosOcpSolver:
    """Generate and compile the acados C solver JSON + shared library."""
    cfg = load_mpcc_config(config_path)
    ocp = build_ocp(cfg, export_dir=export_dir)
    json_file = str(export_dir / f"acados_ocp_{ocp.model.name}.json")
    solver = AcadosOcpSolver(ocp, json_file=json_file)

    if sanity_check:
        n_horizon = int(cfg["horizon_N"])
        solver.set(0, "x", np.zeros(NX))
        for k in range(n_horizon):
            yref = np.zeros(12, dtype=float)
            yref[10] = float(cfg["gravity"])
            solver.set(k, "yref", yref)
            solver.set(k, "p", np.zeros(NP, dtype=float))
        solver.set(n_horizon, "yref", np.zeros(8, dtype=float))
        solver.set(n_horizon, "p", np.zeros(NP, dtype=float))
        status = solver.solve()
        u0 = solver.get(0, "u")
        print(
            f"Exported solver to {export_dir} | sanity_status={status} | u0={np.round(u0, 4)}"
        )
    return solver


def run_ros_node(config_path: Path = DEFAULT_CONFIG_PATH, ocp_dir: Path = DEFAULT_OCP_DIR) -> None:
    """Launch the ROS 2 Free-Speed MPCC controller node."""
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray

    cfg = load_mpcc_config(config_path)
    gravity = float(cfg["gravity"])

    class FreeSpeedMPCCNode(Node):
        def __init__(self) -> None:
            super().__init__("cf_mpcc_node")
            self.declare_parameter("target_x", 0.0)
            self.declare_parameter("target_y", 0.0)
            self.declare_parameter("target_z", 1.0)
            self.declare_parameter("reference_path", "circle")
            self.declare_parameter("circle_radius", 1.0)
            self.declare_parameter("line_end_x", 1.0)
            self.declare_parameter("line_end_y", 0.0)
            self.declare_parameter("line_end_z", 1.0)
            self.declare_parameter("hover_wait_sec", 20.0)

            self.tx = float(self.get_parameter("target_x").value)
            self.ty = float(self.get_parameter("target_y").value)
            self.tz = float(self.get_parameter("target_z").value)
            self.hover_wait_sec = float(self.get_parameter("hover_wait_sec").value)

            self.N = int(cfg["horizon_N"])
            self.dt = float(cfg["dt"])
            self.Thover = float(cfg["Thover"])
            self.Qc_track = float(cfg["Qc"])
            self.Qc_z_track = float(cfg["Qc_z"])
            self.Ql_track = float(cfg["Ql"])
            self.Q_perp = float(cfg["Q_perp"])
            self.Q_vz = float(cfg["Q_vz"])
            self.W_vs_reg = float(cfg["W_vs_reg"])
            self.progress_reward = float(cfg["progress_reward"])
            self.r_track = np.array(
                [
                    float(cfg["R_dtheta"]),
                    float(cfg["R_dphi"]),
                    float(cfg["R_uz"]),
                    float(cfg["R_dvs"]),
                ],
                dtype=float,
            )

            path_name = str(self.get_parameter("reference_path").value)
            if path_name == "circle":
                self.ref_path = CirclePath(
                    self.tx, self.ty, self.tz, float(self.get_parameter("circle_radius").value)
                )
            elif path_name == "line":
                end = np.array(
                    [
                        float(self.get_parameter("line_end_x").value),
                        float(self.get_parameter("line_end_y").value),
                        float(self.get_parameter("line_end_z").value),
                    ]
                )
                self.ref_path = LinePath(np.array([self.tx, self.ty, self.tz]), end)
            else:
                self.ref_path = HoverPath(self.tx, self.ty, self.tz)

            json_file = ocp_dir / "acados_ocp_crazyflie_mpcc.json"
            if not json_file.exists():
                export_solver(config_path=config_path, export_dir=ocp_dir, sanity_check=False)
            self.solver = AcadosOcpSolver(
                None, json_file=str(json_file), generate=False, build=False
            )

            # Hover / takeoff cost matrices (zero tangent trick turns MPCC into point regulation)
            q_ground = np.array([0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0, 1.0])
            r_ground = np.array([10.0, 10.0, float(cfg["R_uz"]), 10.0])
            self.W_stage_ground = np.diag(np.concatenate([q_ground, r_ground]))
            self.W_term_ground = np.diag(q_ground)

            q_takeoff = np.array([0.0, 0.0, 50.0, 0.0, 100.0, 100.0, 500.0, 1.0])
            r_takeoff = np.array([5.0, 0.5, 0.5, 10.0])
            self.W_stage_takeoff = np.diag(np.concatenate([q_takeoff, r_takeoff]))
            self.W_term_takeoff = np.diag(q_takeoff)

            q_hover = np.array([20.0, 20.0, 50.0, 20.0, 2500.0, 2500.0, 700.0, 1.0])
            q_hover_e = np.array([20.0, 20.0, 50.0, 20.0, 2000.0, 2000.0, 700.0, 1.0])
            r_hover = np.array([5.0, 5.0, float(cfg["R_uz"]), float(cfg["R_dvs"])])
            self.W_stage_hover = np.diag(np.concatenate([q_hover, r_hover]))
            self.W_term_hover = np.diag(q_hover_e)

            self._phase = "takeoff"
            self.hover_start_time = None
            self.track_start_time = None
            self._pd_capture_active = False
            self._integral_x = 0.0
            self._integral_y = 0.0
            self._smoothed_vx = 0.0
            self._smoothed_vy = 0.0
            self.target_yaw_deg = 0.0

            self.s = 0.0
            self.last_theta_cmd = 0.0
            self.last_phi_cmd = 0.0
            self.last_vs_opt = 0.0
            self._prev_roll_deg = 0.0
            self._prev_pitch_deg = 0.0
            self._cb_count = 0
            self._solver_times = []
            self._latest_odom: Optional[Odometry] = None

            self.create_subscription(Odometry, "/cf/odometry", self._odom_cb, 1)
            self.mpcc_pub = self.create_publisher(Float32MultiArray, "/mpcc_cmd", 1)
            self.create_timer(self.dt, self._control_loop)

        def _odom_cb(self, msg: Odometry) -> None:
            self._latest_odom = msg

        @staticmethod
        def _quat_to_euler(q: Any) -> tuple[float, float, float]:
            x, y, z, w = q.x, q.y, q.z, q.w
            roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
            pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            return roll, pitch, yaw

        @staticmethod
        def _rotate_body_to_global(v: list[float], q: Any) -> tuple[float, float, float]:
            qx, qy, qz, qw = q.x, q.y, q.z, q.w
            vx, vy, vz = v
            tx = 2.0 * (qy * vz - qz * vy)
            ty = 2.0 * (qz * vx - qx * vz)
            tz = 2.0 * (qx * vy - qy * vx)
            rx = vx + qw * tx + (qy * tz - qz * ty)
            ry = vy + qw * ty + (qz * tx - qx * tz)
            rz = vz + qw * tz + (qx * ty - qy * tx)
            return rx, ry, rz

        def _control_loop(self) -> None:
            if self._latest_odom is None:
                return
            msg = self._latest_odom
            pos = msg.pose.pose.position
            q = msg.pose.pose.orientation
            roll, pitch, yaw = self._quat_to_euler(q)
            actual_yaw_deg = math.degrees(yaw)

            v_body = [
                msg.twist.twist.linear.x,
                msg.twist.twist.linear.y,
                msg.twist.twist.linear.z,
            ]
            vx_g, vy_g, vz_g = self._rotate_body_to_global(v_body, q)

            x_state = np.array(
                [
                    pos.x, pos.y, pos.z,
                    vx_g, vy_g, vz_g,
                    self.s, pitch, roll,
                    self.last_theta_cmd, self.last_phi_cmd, self.last_vs_opt,
                ],
                dtype=float,
            )

            vel_mag = float(np.linalg.norm([vx_g, vy_g, vz_g]))
            pos_err = float(np.linalg.norm([pos.x - self.tx, pos.y - self.ty, pos.z - self.tz]))

            if pos.z < 0.3 and self._phase != "takeoff":
                self._phase = "takeoff"
                self.last_vs_opt = 0.0

            if self._phase == "takeoff" and pos.z >= self.tz - 0.05 and abs(vz_g) < 0.15:
                self._phase = "hover"
                self.hover_start_time = self.get_clock().now()

            if self._phase == "hover" and self.get_parameter("reference_path").value != "hover":
                if self.hover_start_time is not None:
                    elapsed_h = (self.get_clock().now() - self.hover_start_time).nanoseconds / 1e9
                    if elapsed_h >= self.hover_wait_sec:
                        self._phase = "track"
                        self.track_start_time = self.get_clock().now()
                        self.s = self.ref_path.project(np.array([pos.x, pos.y, pos.z]), 0.0)

            if self._phase == "track":
                self._pd_capture_active = False
                elapsed_track = 0.0
                if self.track_start_time is not None:
                    elapsed_track = (self.get_clock().now() - self.track_start_time).nanoseconds / 1e9
                alpha = 0.3 + 0.7 * min(max(elapsed_track / 10.0, 0.0), 1.0)
                q_diag_track = np.array(
                    [
                        self.Qc_track * alpha,
                        self.Qc_track * alpha,
                        self.Qc_z_track,
                        self.Ql_track * alpha,
                        self.Q_perp,
                        self.Q_perp,
                        self.Q_vz,
                        self.W_vs_reg,
                    ],
                    dtype=float,
                )
                w_stage = np.diag(np.concatenate([q_diag_track, self.r_track]))
                w_term = np.diag(q_diag_track)
            elif self._phase == "takeoff":
                if pos.z < 0.25:
                    w_stage, w_term = self.W_stage_ground, self.W_term_ground
                else:
                    w_stage, w_term = self.W_stage_takeoff, self.W_term_takeoff
            else:
                w_stage, w_term = self.W_stage_hover, self.W_term_hover

            s_pred = self.s
            cos_tilt = max(math.cos(roll) * math.cos(pitch), 0.5)
            vs_yref = (self.progress_reward / self.W_vs_reg) if self._phase == "track" else 0.0
            is_circle = self._phase == "track" and self.get_parameter("reference_path").value == "circle"

            for k in range(self.N):
                if self._phase == "takeoff":
                    n_t = np.zeros(3)
                    p_ref = np.array([pos.x, pos.y, self.tz]) if pos.z < 0.25 else np.array([self.tx, self.ty, self.tz])
                elif self._phase == "hover":
                    n_t = np.zeros(3)
                    p_ref = np.array([self.tx, self.ty, self.tz])
                else:
                    p_ref = self.ref_path.position(s_pred)
                    n_t = self.ref_path.tangent(s_pred)

                p_meta = (
                    [1.0, self.ref_path.cx, self.ref_path.cy, self.ref_path.radius]
                    if is_circle
                    else [0.0, 0.0, 0.0, 0.0]
                )
                self.solver.set(k, "p", np.concatenate(([self.ref_path.z_ddot(s_pred)], p_ref, n_t, p_meta)))

                yref = np.zeros(12, dtype=float)
                yref[7] = vs_yref
                yref[10] = gravity / cos_tilt
                self.solver.cost_set(k, "W", w_stage)
                self.solver.set(k, "yref", yref)
                if self._phase == "track":
                    s_pred += self.dt * self.last_vs_opt

            if self._phase == "takeoff":
                n_t_e, p_ref_e = np.zeros(3), np.array([pos.x, pos.y, self.tz])
            elif self._phase == "hover":
                n_t_e, p_ref_e = np.zeros(3), np.array([self.tx, self.ty, self.tz])
            else:
                p_ref_e = self.ref_path.position(s_pred)
                n_t_e = self.ref_path.tangent(s_pred)

            p_meta_e = (
                [1.0, self.ref_path.cx, self.ref_path.cy, self.ref_path.radius]
                if is_circle
                else [0.0, 0.0, 0.0, 0.0]
            )
            self.solver.set(self.N, "p", np.concatenate(([0.0], p_ref_e, n_t_e, p_meta_e)))
            yref_e = np.zeros(8, dtype=float)
            yref_e[7] = vs_yref
            self.solver.cost_set(self.N, "W", w_term)
            self.solver.set(self.N, "yref", yref_e)

            self.solver.set(0, "lbx", x_state)
            self.solver.set(0, "ubx", x_state)
            if self._cb_count > 0:
                for k in range(self.N):
                    self.solver.set(k, "x", self.solver.get(k + 1, "x"))
                    if k < self.N - 1:
                        self.solver.set(k, "u", self.solver.get(k + 1, "u"))
                self.solver.set(self.N, "x", self.solver.get(self.N, "x"))
            else:
                for k in range(self.N + 1):
                    self.solver.set(k, "x", x_state)

            t0 = time.perf_counter()
            status = self.solver.solve()
            self._solver_times.append((time.perf_counter() - t0) * 1000.0)

            if status != 0:
                theta_opt, phi_opt, uz_opt, vs_opt = 0.0, 0.0, gravity, 0.0
            else:
                x1_opt = self.solver.get(1, "x")
                u0_opt = self.solver.get(0, "u")
                theta_opt = float(x1_opt[9])
                phi_opt = float(x1_opt[10])
                vs_opt = float(x1_opt[11])
                uz_opt = float(u0_opt[2])
                self.last_theta_cmd = theta_opt
                self.last_phi_cmd = phi_opt

            roll_deg = math.degrees(phi_opt)
            pitch_deg = -math.degrees(theta_opt)

            if self._phase == "takeoff" and abs(uz_opt - gravity) > 3.0:
                roll_deg, pitch_deg = 0.0, 0.0
            elif self._phase == "hover":
                cap = 10.0
                roll_deg = float(np.clip(roll_deg, -cap, cap))
                pitch_deg = float(np.clip(pitch_deg, -cap, cap))
                if pos_err < 1.5 and vel_mag < 0.5 and not self._pd_capture_active:
                    self._pd_capture_active = True
                    self.target_yaw_deg = actual_yaw_deg
                if self._pd_capture_active:
                    self._smoothed_vx = 0.2 * self._smoothed_vx + 0.8 * vx_g
                    self._smoothed_vy = 0.2 * self._smoothed_vy + 0.8 * vy_g
                    ex, ey = self.tx - pos.x, self.ty - pos.y
                    self._integral_x = float(np.clip(self._integral_x + ex * self.dt, -5.0, 5.0))
                    self._integral_y = float(np.clip(self._integral_y + ey * self.dt, -5.0, 5.0))
                    fx = 2.0 * ex + 0.1 * self._integral_x - 4.0 * self._smoothed_vx
                    fy = 2.0 * ey + 0.1 * self._integral_y - 4.0 * self._smoothed_vy
                    yr = math.radians(self.target_yaw_deg)
                    fxb = fx * math.cos(yr) + fy * math.sin(yr)
                    fyb = -fx * math.sin(yr) + fy * math.cos(yr)
                    roll_deg = float(np.clip(-fyb, -cap, cap))
                    pitch_deg = float(np.clip(-fxb, -cap, cap))
                else:
                    roll_deg = 0.5 * roll_deg + 0.5 * self._prev_roll_deg
                    pitch_deg = 0.5 * pitch_deg + 0.5 * self._prev_pitch_deg

            self._prev_roll_deg = roll_deg
            self._prev_pitch_deg = pitch_deg

            if self._pd_capture_active:
                thrust_pwm = float(
                    np.clip(self.Thover + 20000.0 * (self.tz - pos.z) - 5000.0 * vz_g, 33000.0, 60000.0)
                )
            else:
                thrust_pwm = float(np.clip(self.Thover * (np.clip(uz_opt, 1.0, 18.0) / gravity), 33000.0, 60000.0))

            vs_clamped = float(np.clip(vs_opt, 0.0, 3.0)) if self._phase == "track" else 0.0
            self.last_vs_opt = vs_clamped
            new_s = self.s + self.dt * vs_clamped
            self.s = new_s if self.ref_path.is_periodic() else float(np.clip(new_s, 0.0, self.ref_path.length()))

            cmd_msg = Float32MultiArray()
            cmd_msg.data = [roll_deg, pitch_deg, self.target_yaw_deg, thrust_pwm]
            self.mpcc_pub.publish(cmd_msg)
            self._cb_count += 1

    rclpy.init()
    node = FreeSpeedMPCCNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Crazyflie Free-Speed MPCC acados solver")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--ocp-dir", type=Path, default=DEFAULT_OCP_DIR)
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Compile C solver library and run sanity check without starting ROS 2",
    )
    args = parser.parse_args()

    if args.export_only:
        export_solver(config_path=args.config, export_dir=args.ocp_dir, sanity_check=True)
    else:
        run_ros_node(config_path=args.config, ocp_dir=args.ocp_dir)


if __name__ == "__main__":
    main()
