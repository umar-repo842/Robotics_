#!/usr/bin/env python3
"""
pid_controller.py
=================
Baseline 4-stage cascaded PID controller using Crazyflie firmware bindings
(cffirmware.controllerPid) for the Webots Crazyflie benchmark.

Loops inside cffirmware.controllerPid (sub-stepped at 500 Hz / 2 ms):
  Position -> Velocity -> Attitude -> Attitude Rate -> Motor Mixing
"""

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

BENCH_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = BENCH_ROOT / "config" / "controller_params.yaml"


def load_pid_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["pid_baseline"]


def _import_cffirmware() -> Any:
    fw_build = os.environ.get("CFFIRMWARE_BUILD_DIR", "")
    if fw_build and fw_build not in sys.path:
        sys.path.insert(0, fw_build)
    import cffirmware  # type: ignore

    return cffirmware


def rotate_vector_by_quaternion(v: list[float], q: Any) -> tuple[float, float, float]:
    qx, qy, qz, qw = q.x, q.y, q.z, q.w
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return rx, ry, rz


def interpolate_angle(a: float, b: float, alpha: float) -> float:
    diff = (b - a + math.pi) % (2.0 * math.pi) - math.pi
    return a + diff * alpha


def run_pid_node(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    import rclpy
    from actuator_msgs.msg import Actuators
    from nav_msgs.msg import Odometry
    from rclpy.node import Node

    cffirmware = _import_cffirmware()
    cfg = load_pid_config(config_path)

    class DroneControllerCFFirmware(Node):
        def __init__(self) -> None:
            super().__init__("drone_controller")
            self.declare_parameter("x_d", float(cfg["target_x"]))
            self.declare_parameter("y_d", float(cfg["target_y"]))
            self.declare_parameter("z_d", float(cfg["target_z"]))
            self.declare_parameter("yaw_d", float(cfg["yaw_d"]))
            self.declare_parameter("motor_max_clamp", 600.0)
            self.declare_parameter("circle_mode", True)
            self.declare_parameter("circle_radius", float(cfg["circle_radius"]))
            self.declare_parameter("circle_speed", float(cfg["circle_speed"]))
            self.declare_parameter("hover_wait_sec", float(cfg["hover_wait_sec"]))

            self._circle_phase = "takeoff"
            self._hover_start_time = None
            self._track_start_time = None

            cffirmware.controllerPidInit()
            self.past_time = None
            self.tick = 0
            self.prev_pos = None
            self.prev_vel_global = None
            self.prev_roll = None
            self.prev_pitch = None
            self.prev_yaw = None
            self.prev_omega_body = None

            self.create_subscription(Odometry, "/cf/odometry", self.odometry_callback, 10)
            self.motor_pub = self.create_publisher(Actuators, "/cf/command/motor_speed", 10)

        @staticmethod
        def quaternion_to_euler(q: Any) -> tuple[float, float, float]:
            x, y, z, w = q.x, q.y, q.z, q.w
            roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
            pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            return roll, pitch, yaw

        def odometry_callback(self, msg: Odometry) -> None:
            now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            pos = msg.pose.pose.position
            q = msg.pose.pose.orientation
            vel_body = [msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z]
            omega_body = msg.twist.twist.angular

            vel_global = rotate_vector_by_quaternion(vel_body, q)
            roll, pitch, yaw = self.quaternion_to_euler(q)

            if self.past_time is None:
                self.past_time = now
                self.prev_pos = pos
                self.prev_vel_global = vel_global
                self.prev_roll = roll
                self.prev_pitch = pitch
                self.prev_yaw = yaw
                self.prev_omega_body = omega_body
                return

            dt = now - self.past_time
            if dt <= 0.0:
                return

            x_d = float(self.get_parameter("x_d").value)
            y_d = float(self.get_parameter("y_d").value)
            z_d = float(self.get_parameter("z_d").value)
            yaw_d = float(self.get_parameter("yaw_d").value)
            motor_max = float(self.get_parameter("motor_max_clamp").value)

            if self.get_parameter("circle_mode").value:
                if self._circle_phase == "takeoff" and pos.z >= z_d - 0.05 and abs(vel_global[2]) < 0.15:
                    self._circle_phase = "hover"
                    self._hover_start_time = self.get_clock().now()
                if self._circle_phase == "hover" and self._hover_start_time is not None:
                    elapsed_h = (self.get_clock().now() - self._hover_start_time).nanoseconds / 1e9
                    if elapsed_h >= float(self.get_parameter("hover_wait_sec").value):
                        self._circle_phase = "track"
                        self._track_start_time = self.get_clock().now()
                if self._circle_phase == "track" and self._track_start_time is not None:
                    t_track = (self.get_clock().now() - self._track_start_time).nanoseconds / 1e9
                    r = float(self.get_parameter("circle_radius").value)
                    v_c = float(self.get_parameter("circle_speed").value)
                    angle = (v_c * t_track) / r
                    x_d = (x_d - r) + r * math.cos(angle)
                    y_d = y_d + r * math.sin(angle)

            n_sub = max(1, int(round(dt / 0.002)))
            control = cffirmware.control_t()

            for i in range(1, n_sub + 1):
                alpha = float(i) / float(n_sub)
                self.tick += 2

                state = cffirmware.state_t()
                state.position.x = self.prev_pos.x + alpha * (pos.x - self.prev_pos.x)
                state.position.y = self.prev_pos.y + alpha * (pos.y - self.prev_pos.y)
                state.position.z = self.prev_pos.z + alpha * (pos.z - self.prev_pos.z)
                state.velocity.x = self.prev_vel_global[0] + alpha * (vel_global[0] - self.prev_vel_global[0])
                state.velocity.y = self.prev_vel_global[1] + alpha * (vel_global[1] - self.prev_vel_global[1])
                state.velocity.z = self.prev_vel_global[2] + alpha * (vel_global[2] - self.prev_vel_global[2])
                state.attitude.roll = math.degrees(interpolate_angle(self.prev_roll, roll, alpha))
                state.attitude.pitch = -math.degrees(interpolate_angle(self.prev_pitch, pitch, alpha))
                state.attitude.yaw = math.degrees(interpolate_angle(self.prev_yaw, yaw, alpha))

                setpoint = cffirmware.setpoint_t()
                setpoint.mode.x = cffirmware.modeAbs
                setpoint.mode.y = cffirmware.modeAbs
                setpoint.mode.z = cffirmware.modeAbs
                setpoint.mode.yaw = cffirmware.modeAbs
                setpoint.position.x = x_d
                setpoint.position.y = y_d
                setpoint.position.z = z_d
                setpoint.attitude.yaw = math.degrees(yaw_d)
                setpoint.velocity_body = False

                sensors = cffirmware.sensorData_t()
                sensors.gyro.x = math.degrees(self.prev_omega_body.x + alpha * (omega_body.x - self.prev_omega_body.x))
                sensors.gyro.y = math.degrees(self.prev_omega_body.y + alpha * (omega_body.y - self.prev_omega_body.y))
                sensors.gyro.z = math.degrees(self.prev_omega_body.z + alpha * (omega_body.z - self.prev_omega_body.z))

                cffirmware.controllerPid(control, setpoint, sensors, state, self.tick)

            self.past_time = now
            self.prev_pos = pos
            self.prev_vel_global = vel_global
            self.prev_roll = roll
            self.prev_pitch = pitch
            self.prev_yaw = yaw
            self.prev_omega_body = omega_body

            cmd_roll = math.radians(control.roll)
            cmd_pitch = math.radians(control.pitch)
            cmd_yaw = -math.radians(control.yaw)
            cmd_thrust = control.thrust

            # Motor mixing converted to Webots rotor angular velocity [rad/s]
            m1 = float(np.clip((cmd_thrust - cmd_roll + cmd_pitch + cmd_yaw) / 1000.0, 0.0, motor_max))
            m2 = float(np.clip((cmd_thrust - cmd_roll - cmd_pitch - cmd_yaw) / 1000.0, 0.0, motor_max))
            m3 = float(np.clip((cmd_thrust + cmd_roll - cmd_pitch + cmd_yaw) / 1000.0, 0.0, motor_max))
            m4 = float(np.clip((cmd_thrust + cmd_roll + cmd_pitch - cmd_yaw) / 1000.0, 0.0, motor_max))

            motor_msg = Actuators()
            motor_msg.header.stamp = msg.header.stamp
            motor_msg.velocity = [m1, m2, m3, m4]
            self.motor_pub.publish(motor_msg)

    rclpy.init()
    node = DroneControllerCFFirmware()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    run_pid_node()


if __name__ == "__main__":
    main()
