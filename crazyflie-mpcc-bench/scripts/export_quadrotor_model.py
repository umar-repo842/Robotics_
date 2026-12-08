#!/usr/bin/env python3
"""
export_quadrotor_model.py
=========================
CasADi symbolic 12-state quadrotor dynamics, path parameterization helpers,
and MPCC contouring/lag/perpendicular-velocity residual expressions for acados.

State vector (NX = 12):
  x = [px, py, pz, vx, vy, vz, s, theta_act, phi_act, theta_cmd, phi_cmd, vs]^T

Control vector (NU = 4):
  u = [dtheta_cmd, dphi_cmd, uz, dvs]^T

Stage parameter vector (NP = 11):
  p = [z_ref_ddot, p_ref_x, p_ref_y, p_ref_z, n_t_x, n_t_y, n_t_z, path_type, cx, cy, r]^T
"""

import math
from typing import Any, Dict, Tuple

import casadi as ca
import numpy as np
from acados_template import AcadosModel

NX = 12
NU = 4
NP = 11
DEFAULT_GRAVITY = 9.81


class HoverPath:
    """Stationary 3D hover setpoint."""

    def __init__(self, x: float, y: float, z: float) -> None:
        self.target = np.array([x, y, z], dtype=float)

    def position(self, s: float) -> np.ndarray:
        return self.target.copy()

    def tangent(self, s: float) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0], dtype=float)

    def z_ddot(self, s: float) -> float:
        return 0.0

    def project(self, pos: np.ndarray, current_s: float) -> float:
        return 0.0

    def is_periodic(self) -> bool:
        return False

    def length(self) -> float:
        return 1.0


class LinePath:
    """Finite straight 3D segment parameterized by arc length s."""

    def __init__(self, start: np.ndarray, end: np.ndarray) -> None:
        self.start = np.array(start, dtype=float)
        self.end = np.array(end, dtype=float)
        self.L = float(np.linalg.norm(self.end - self.start))
        if self.L < 1e-3:
            self.L = 1.0
        self.direction = (self.end - self.start) / self.L

    def position(self, s: float) -> np.ndarray:
        s_clipped = float(np.clip(s, 0.0, self.L))
        return self.start + (s_clipped / self.L) * (self.end - self.start)

    def tangent(self, s: float) -> np.ndarray:
        return self.direction.copy()

    def z_ddot(self, s: float) -> float:
        return 0.0

    def project(self, pos: np.ndarray, current_s: float) -> float:
        s_proj = float(np.dot(pos - self.start, self.direction))
        return float(np.clip(s_proj, 0.0, self.L))

    def is_periodic(self) -> bool:
        return False

    def length(self) -> float:
        return self.L


class CirclePath:
    """Horizontal circle starting at (start_x, start_y, z) with center (start_x - radius, start_y)."""

    def __init__(self, start_x: float, start_y: float, z: float, radius: float) -> None:
        self.cx = float(start_x - radius)
        self.cy = float(start_y)
        self.z = float(z)
        self.radius = float(radius)
        self.L = 2.0 * math.pi * self.radius

    def position(self, s: float) -> np.ndarray:
        angle = s / self.radius
        x = self.cx + self.radius * math.cos(angle)
        y = self.cy + self.radius * math.sin(angle)
        return np.array([x, y, self.z], dtype=float)

    def tangent(self, s: float) -> np.ndarray:
        angle = s / self.radius
        return np.array([-math.sin(angle), math.cos(angle), 0.0], dtype=float)

    def z_ddot(self, s: float) -> float:
        return 0.0

    def project(self, pos: np.ndarray, current_s: float) -> float:
        angle = math.atan2(pos[1] - self.cy, pos[0] - self.cx)
        new_s = angle * self.radius
        diff_fwd = (new_s - current_s) % self.L
        if diff_fwd > 0.75 * self.L:
            diff_fwd -= self.L
        return current_s + diff_fwd

    def is_periodic(self) -> bool:
        return True

    def length(self) -> float:
        return self.L


def build_quadrotor_model(
    tau_att: float = 0.18,
    k_linear: float = 0.01,
    gravity: float = DEFAULT_GRAVITY,
) -> Tuple[AcadosModel, Dict[str, Any]]:
    """Build CasADi dynamics and symbolic MPCC error expressions."""
    model = AcadosModel()
    model.name = "crazyflie_mpcc"

    # States
    px = ca.MX.sym("px")
    py = ca.MX.sym("py")
    pz = ca.MX.sym("pz")
    vx = ca.MX.sym("vx")
    vy = ca.MX.sym("vy")
    vz = ca.MX.sym("vz")
    s = ca.MX.sym("s")
    theta_act = ca.MX.sym("theta_act")
    phi_act = ca.MX.sym("phi_act")
    theta_cmd = ca.MX.sym("theta_cmd")
    phi_cmd = ca.MX.sym("phi_cmd")
    vs = ca.MX.sym("vs")
    x = ca.vertcat(
        px, py, pz, vx, vy, vz, s, theta_act, phi_act, theta_cmd, phi_cmd, vs
    )

    # Controls
    dtheta = ca.MX.sym("dtheta")
    dphi = ca.MX.sym("dphi")
    uz = ca.MX.sym("uz")
    dvs = ca.MX.sym("dvs")
    u = ca.vertcat(dtheta, dphi, uz, dvs)

    # Stage parameters
    z_ref_ddot = ca.MX.sym("z_ref_ddot")
    p_ref_in = ca.MX.sym("p_ref_in", 3)
    n_t_in = ca.MX.sym("n_t_in", 3)
    path_type = ca.MX.sym("path_type")
    cx = ca.MX.sym("cx")
    cy = ca.MX.sym("cy")
    r = ca.MX.sym("r")
    p = ca.vertcat(z_ref_ddot, p_ref_in, n_t_in, path_type, cx, cy, r)

    # Translational dynamics in ENU world frame with first-order inner-loop lag
    vx_dot = uz * (ca.cos(phi_act) * ca.sin(theta_act)) - k_linear * vx
    vy_dot = uz * (-ca.sin(phi_act)) - k_linear * vy
    vz_dot = uz * (ca.cos(phi_act) * ca.cos(theta_act)) - gravity - k_linear * vz

    f_expl = ca.vertcat(
        vx,
        vy,
        vz,
        vx_dot,
        vy_dot,
        vz_dot,
        vs,
        (theta_cmd - theta_act) / tau_att,
        (phi_cmd - phi_act) / tau_att,
        dtheta,
        dphi,
        dvs,
    )

    xdot = ca.MX.sym("xdot", NX)
    model.x = x
    model.u = u
    model.p = p
    model.xdot = xdot
    model.f_expl_expr = f_expl
    model.f_impl_expr = xdot - f_expl

    # Symbolic circle parameterization over predicted arc length s (or fallback p_ref_in/n_t_in)
    r_safe = ca.if_else(r < 0.001, 1.0, r)
    angle = s / r_safe
    p_ref_circle = ca.vertcat(cx + r * ca.cos(angle), cy + r * ca.sin(angle), p_ref_in[2])
    n_t_circle = ca.vertcat(-ca.sin(angle), ca.cos(angle), 0.0)

    p_ref = ca.if_else(path_type > 0.5, p_ref_circle, p_ref_in)
    n_t = ca.if_else(path_type > 0.5, n_t_circle, n_t_in)

    pos = ca.vertcat(px, py, pz)
    e_raw = pos - p_ref
    e_l = ca.dot(e_raw, n_t)
    e_c_vec = e_raw - e_l * n_t

    # Perpendicular-only XY velocity: v_xy - (v_xy . n_t_xy) n_t_xy
    # When n_t = [0, 0, 0] (hover / takeoff), reduces to full [vx, vy].
    v_par_xy = vx * n_t[0] + vy * n_t[1]
    v_perp_x = vx - v_par_xy * n_t[0]
    v_perp_y = vy - v_par_xy * n_t[1]

    exprs: Dict[str, Any] = {
        "e_c_vec": e_c_vec,
        "e_l": e_l,
        "v_perp_x": v_perp_x,
        "v_perp_y": v_perp_y,
        "vz": vz,
        "vs": vs,
    }
    return model, exprs


if __name__ == "__main__":
    quad_model, quad_exprs = build_quadrotor_model()
    print(f"Built CasADi model '{quad_model.name}' (nx={NX}, nu={NU}, np={NP})")
    print("Stage residual expressions:", list(quad_exprs.keys()))
