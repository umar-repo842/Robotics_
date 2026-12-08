# Crazyflie Free-Speed MPCC Benchmark

Velocity-agnostic Nonlinear **Model Predictive Contouring Control (MPCC)** vs. **Baseline 4-Stage Cascaded PID** (`cffirmware.controllerPid`) on a simulated Bitcraze Crazyflie 2.1 quadrotor in identical Webots physics (`r = 1.0 m` horizontal circle at `Z = 1.0 m`, 65 s full flight envelope: takeoff + 20 s hover + circular track).

Unlike fixed-speed tracking controllers, this **Free-Speed MPCC** formulation removes any target tangential velocity setpoint (`v_prog_nominal = None`) and lets the optimizer autonomously pick the physically optimal cornering speed (`~0.933 m/s`) by maximizing forward arc progress (`-mu * vs`) subject to actuator smoothness, perpendicular-only velocity damping (`Q_perp`), and first-order attitude dynamics (`tau_att = 0.18 s`).

---

## Architecture Overview

| Component | Baseline Cascaded PID | Free-Speed MPCC (acados SQP-RTI) |
| :--- | :--- | :--- |
| **Control Philosophy** | Time-indexed position tracking at fixed `v_ref = 0.30 m/s` | Velocity-agnostic contouring control with linear progress reward (`mu = 0.20`) |
| **Outer Loop** | Position + Velocity PID (`cffirmware`) | 12-state Nonlinear OCP (`N = 60`, `dt = 0.02 s`, `1.2 s` horizon) at **50 Hz** |
| **Inner Loop Interface** | Coupled Attitude + Rate PID at 500 Hz (`ctrl_roll, pitch, yaw, thrust`) | First-order attitude lag model (`tau = 0.18 s`) outputs desired `[roll_cmd, pitch_cmd, thrust_pwm]` |
| **Damping Formulation** | Fixed reference frame position/velocity gains | Perpendicular-only XY damping `Q_perp * \|\|v_xy - (v_xy . n_t) n_t\|\|^2` (kills sideslip without penalizing speed) |
| **Virtual Progress (`s`)** | Time-synchronized circle setpoint `(x_d(t), y_d(t))` | Free virtual arc progress (`vs in [0, 3] m/s`), tethered softly via `Ql` (`15.0 * alpha`) |

---

## Quantitative Comparison (`r = 1.0 m` Circle, Z = `1.0 m`)

| Controller | Mean Contouring Error ($e_c$) | Mean Lag Error ($\lvert e_l\rvert$) | Peak Error | Steady Tangential Speed | Total Arc / Laps Covered | Computation Time per Step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard 4-PID Cascade** | `7.76 cm` | `103.23 cm` *(time-setpoint lag)* | `12.39 cm` | `0.293 m/s` *(0.30 m/s ref)* | `10.45 m` (`1.66 laps` in `36.4 s`) | `< 0.5 ms` |
| **Free-Speed MPCC (acados SQP-RTI)** | `4.02 cm` *(3.72 cm 3D geom)* | `7.67 cm` *(rabbit tether)* | `4.90 cm` *(4.58 cm 3D)* | **`0.933 m/s`** *(self-selected)* | **`33.97 m` (`5.41 laps`** in `39.1 s`) | **`0.87 ms` mean / `2.57 ms` max** |

Key takeaways:
- **>3x Faster Autonomous Speed with ~2x Tighter Contouring:** Without any prescribed speed reference, Free-Speed MPCC accelerates to `0.933 m/s` steady state (banking `~5.6 deg` continuously) while holding `4.02 cm` mean contouring error (`4.90 cm` peak) — nearly half the error of 4-PID (`7.76 cm` mean, `12.39 cm` peak) running at `0.293 m/s`.
- **No Time-Indexed Windup:** Whereas 4-PID accumulates `-103.23 cm` of arc lag against its moving time reference, MPCC adapts `vs` smoothly in real time to stay within `-7.67 cm` of its virtual progress coordinate.
- **Zero-Drift Altitude & Real-Time Compute:** `0.87 ms` average `SQP_RTI` solve time (`2.57 ms` worst-case, comfortably inside the `20 ms` / 50 Hz budget) with `0.25 cm` mean altitude offset during circle tracking vs. `3.09 cm` mean offset under PID.

---

## Visual Results

### 3D Trajectory, Top-Down XY & Altitude Hold
![3D and XY Trajectory Comparison](assets/trajectory_comparison.png)

### Contouring Error ($e_c$), Lag Error ($e_l$), and Arc Progress
![Contouring and Lag Errors](assets/contouring_lag_errors.png)

### Attitude Commands, Thrust, and Autonomous Speed Selection
![Control Inputs and Speed Selection](assets/control_inputs.png)

---

## Repository Structure

```text
crazyflie-mpcc-bench/
├── .gitignore
├── README.md
├── requirements.txt
├── config/
│   ├── controller_params.yaml      # OCP cost weights (Qc, Ql, Q_perp, mu, R), bounds, PID config
│   └── track_reference.csv         # 201 waypoints on r=1.0 m circle (x, y, z, arc_length)
├── scripts/
│   ├── export_quadrotor_model.py   # CasADi 12-state quadrotor dynamics & MPCC residuals
│   ├── mpcc_solver.py              # acados SQP-RTI OCP setup, C-code export & ROS 2 MPCC node
│   ├── pid_controller.py           # Baseline 4-stage cascaded PID controller node (cffirmware)
│   ├── simulation_runner.py        # Benchmark launcher & solver export CLI
│   └── plot_results.py             # Metric computation & high-resolution figure generation
└── assets/
    ├── trajectory_comparison.png
    ├── contouring_lag_errors.png
    └── control_inputs.png
```

---

## Execution Instructions

```bash
# 1. Install Python dependencies (requires acados installed with ACADOS_SOURCE_DIR set)
pip install -r requirements.txt

# 2. Export and compile the acados C solver (runs a quick SQP-RTI sanity solve)
python3 scripts/simulation_runner.py --controller mpcc --export-only

# 3. Run the Free-Speed MPCC or baseline PID benchmark (inside a sourced ROS 2 + Webots env)
python3 scripts/simulation_runner.py --controller mpcc --use-ros-launch --duration 65
python3 scripts/simulation_runner.py --controller pid  --use-ros-launch --duration 65

# 4. Regenerate benchmark plots from logs
python3 scripts/plot_results.py --mpcc-log <path/to/mpcc.log> --pid-csv <path/to/pid.csv>
```

---

## Hardware Implementation (In Progress)

Physical Crazyflie 2.1 validation is currently underway in an indoor motion-capture arena:
- **Pose Feedback:** High-rate 6-DoF rigid-body pose streaming via OptiTrack (`vrpn_mocap` / Crazyswarm bridge) replacing Webots odometry.
- **Onboard Interface:** Streaming outer-loop 50 Hz MPCC roll/pitch attitude setpoints and thrust commands directly to the Crazyflie firmware inner rate/attitude stabilization loop, using the identical `acados` SQP-RTI formulation and `tau_att = 0.18 s` actuator identification validated here.
