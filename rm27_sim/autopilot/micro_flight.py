"""Simulation-only single-vehicle takeoff, hover, return and dock landing gate."""

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import select
import socket
import subprocess
import time
import numpy as np
from pymavlink import mavutil
from ..simulation.micro_plant import MicroPlant, ROOT, BRIDGE_ROOT
from .bridge.bridge import Bridge
from .bridge.frames import to_ap
from .bridge.launch import EXPECTED_PARAMS

EKF_READY_MASK = 0x0B


def read_params(path):
    """Parse an ArduPilot `.parm` file into a `{name: float}` mapping."""
    result = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, value = line.split()
            result[name] = float(value)
    return result


@dataclass(frozen=True)
class FlightMissionConfig:
    """Unified flight-gate thresholds for dock hover and optional route missions."""

    physics_deadline: float = 160.0
    takeoff_settle_s: float = 2.0
    pre_route_hover_s: float = 10.0
    return_settle_s: float = 6.0
    return_xy_m: float = 0.004
    return_speed_m_s: float = 0.01
    descent_rate_m_s: float = 0.04
    alignment_hold_s: float = 0.75
    final_descent_rate_m_s: float = 0.03
    max_takeoff_to_dock_s: float | None = None

    @classmethod
    def from_route(cls, route):
        """Build thresholds from an optional `RouteExperiment` instance."""
        if route is None:
            return cls()
        mission = route.mission
        return cls(
            physics_deadline=route.physics_deadline,
            takeoff_settle_s=mission["takeoff_settle_s"],
            pre_route_hover_s=mission["pre_route_hover_s"],
            return_settle_s=mission["return_settle_s"],
            return_xy_m=0.015,
            return_speed_m_s=0.08,
            descent_rate_m_s=mission["descent_reference_speed_m_s"],
            alignment_hold_s=mission["alignment_hold_s"],
            final_descent_rate_m_s=mission["final_descent_reference_speed_m_s"],
            max_takeoff_to_dock_s=mission["maximum_takeoff_to_dock_contact_s"],
        )


def compute_position_target(
    target,
    local_position,
    vel_nwu,
    telemetry,
    t,
    *,
    phase,
    position_integral,
    last_setpoint_time,
    horizontal_limit=0.06,
    vertical_limit=0.0,
    velocity_feedforward=None,
    position_gain=0.8,
    vertical_position_gain=None,
):
    """Compute NED position target, EKF-compensated velocity, and updated integral."""
    if t - telemetry.get("local_time", -100) > 0.5:
        raise RuntimeError("Stale LOCAL_POSITION_NED for precision return")
    measured = np.array(telemetry["local_position"], dtype=float)
    measured += np.array(telemetry["local_velocity"], dtype=float) * (
        t - telemetry["local_time"]
    )
    position_error = np.asarray(target, dtype=float) - np.asarray(local_position, dtype=float)
    target_ned = measured + to_ap(position_error)
    dt = 0.0 if last_setpoint_time is None else t - last_setpoint_time
    updated_integral = position_integral.copy()
    if phase in ("RETURN", "DESCEND", "ALIGN", "FINAL_DESCEND"):
        updated_integral = np.clip(
            updated_integral + 0.1 * position_error[:2] * dt, -0.015, 0.015
        )
    desired_velocity = (
        np.zeros(3)
        if velocity_feedforward is None
        else np.asarray(velocity_feedforward, dtype=float).copy()
    )
    desired_velocity[:2] += position_gain * position_error[:2] + updated_integral
    v_gain = position_gain if vertical_position_gain is None else vertical_position_gain
    desired_velocity[2] += v_gain * position_error[2]
    desired_velocity[:2] = np.clip(desired_velocity[:2], -horizontal_limit, horizontal_limit)
    desired_velocity[2] = np.clip(desired_velocity[2], -vertical_limit, vertical_limit)
    # Compensate the EKF velocity discrepancy in the commanded feed-forward.
    # This changes setpoints only; the sensor stream and physical state remain real.
    velocity_ff = np.array(telemetry["local_velocity"], dtype=float) - to_ap(vel_nwu)
    if np.linalg.norm(velocity_ff) > 0.25:
        raise RuntimeError(
            "Estimated/true velocity discrepancy exceeds precision-test bound"
        )
    commanded_velocity = velocity_ff + to_ap(desired_velocity)
    return target_ned, commanded_velocity, updated_integral


def check_frame_safety(
    plant,
    t,
    local,
    speed,
    tilt,
    contacts,
    phase,
    telemetry,
    *,
    route,
    physics_deadline,
):
    """Validate physics invariants, flight envelope, inactive vehicles, and contacts.

    Returns `(max_force_seen, max_penetration_seen, max_inactive_drift_seen)`.
    """
    if not np.isfinite(
        np.r_[plant.data.qpos, plant.data.qvel, plant.data.qacc]
    ).all():
        raise RuntimeError("Nonfinite physics state")
    maximum_tilt = (
        math.radians(route.maximum_tilt_deg) if phase == "ROUTE" else math.radians(25)
    )
    maximum_speed = route.maximum_speed_m_s if phase == "ROUTE" else 2
    if (
        tilt > maximum_tilt
        or (phase != "ROUTE" and local[2] > 1.1)
        or (phase != "ROUTE" and np.linalg.norm(local[:2]) > 0.5)
        or speed > maximum_speed
    ):
        raise RuntimeError(
            f"Flight envelope exceeded: local={local}, speed={speed}, tilt={math.degrees(tilt)}"
        )
    if phase == "ROUTE":
        route.check(plant.qpos[:3])
        if any(not route.contact_allowed(c) for c in contacts):
            raise RuntimeError("Unexpected contact on armor route")

    max_inactive_drift = 0.0
    for qa, va, initial in plant.inactive:
        drift = float(np.linalg.norm(plant.data.qpos[qa : qa + 2] - initial[:2]))
        max_inactive_drift = max(max_inactive_drift, drift)
        if drift > 0.001 or abs(plant.data.qpos[qa + 2] - initial[2]) > 0.002:
            raise RuntimeError("Inactive vehicle moved/lifted")
        if t > 1 and np.max(np.abs(plant.data.qvel[va : va + 6])) > 0.001:
            raise RuntimeError("Inactive vehicle is not resting")
        q = plant.data.qpos[qa + 3 : qa + 7]
        if 1 - 2 * (q[1] ** 2 + q[2] ** 2) < math.cos(math.radians(1)):
            raise RuntimeError("Inactive vehicle tilted")
    inactive_motors = np.setdiff1d(np.arange(plant.model.nu), plant.motors)
    if np.any(plant.data.ctrl[inactive_motors]) or np.any(
        plant.data.actuator_force[inactive_motors]
    ):
        raise RuntimeError("Inactive vehicle received thrust")
    if phase in ("OFFSET", "RETURN", "ALIGN") and contacts:
        raise RuntimeError("Unexpected contact during airborne translation")

    max_force = 0.0
    max_penetration = 0.0
    for c in contacts:
        max_force = max(max_force, c["force_N"])
        max_penetration = max(max_penetration, -c["distance_m"])
        if "rm27_dock_collision_bottom" not in c["geoms"] and not (
            phase == "ROUTE" and route.contact_allowed(c)
        ):
            raise RuntimeError(f"Unintended contact: {c['geoms']}")
        if "rm27_dock_collision_bottom" in c["geoms"] and (
            c["force_N"] > 10 or c["distance_m"] < -0.005
        ):
            raise RuntimeError("Unstable landing contact")

    if phase != "INITIALIZE":
        if t - telemetry.get("heartbeat_time", 0) > 2:
            raise RuntimeError("Stale armed/mode telemetry")
        if phase not in ("LAND", "POST") and (
            not telemetry["armed"] or telemetry["mode"] != "GUIDED"
        ):
            raise RuntimeError("Unexpected disarm or mode change")
    if t > physics_deadline:
        raise RuntimeError("Physics deadline")
    return max_force, max_penetration, max_inactive_drift


@dataclass
class FlightStateMachine:
    """Single-vehicle flight-gate phase machine decoupled from socket/process I/O."""

    config: FlightMissionConfig
    expected_params: dict
    origin_nwu: np.ndarray
    route: object = None
    phase: str = "INITIALIZE"
    phase_start: float = 0.0
    stable_since: float | None = None
    next_action: float = 15.0
    next_send: float = 0.0
    position_integral: np.ndarray = field(default_factory=lambda: np.zeros(2))
    last_setpoint_time: float | None = None
    hover_samples: list = field(default_factory=list)
    landing: dict | None = None
    takeoff_time: float | None = None
    land_mode_observed: bool = False
    parameters_verified: bool = False
    passed: bool = False
    route_summary: dict | None = None
    events: list = field(default_factory=list)

    def record_event(self, _physics_time, _event_name, **fields):
        row = {"physics_time": float(_physics_time), "event": _event_name, **fields}
        self.events.append(row)
        print(json.dumps(row), flush=True)

    def transition(self, t, name):
        self.phase = name
        self.phase_start = float(t)
        self.stable_since = None
        if name == "TAKEOFF":
            self.takeoff_time = self.phase_start
        if name == "RETURN":
            self.position_integral[:] = 0
        self.record_event(t, name)

    def _setpoint(self, t, target, local, vel_nwu, telemetry, actions, **kwargs):
        if t < self.next_send:
            return
        target_ned, commanded_velocity, updated_integral = compute_position_target(
            target,
            local,
            vel_nwu,
            telemetry,
            t,
            phase=self.phase,
            position_integral=self.position_integral,
            last_setpoint_time=self.last_setpoint_time,
            **kwargs,
        )
        self.position_integral = updated_integral
        self.next_send = t + 0.05
        self.last_setpoint_time = t
        actions.append(("setpoint", target_ned, commanded_velocity))

    def step(
        self,
        t,
        *,
        local,
        world_pos,
        vel_nwu,
        speed,
        tilt,
        contacts,
        telemetry,
        params,
        motor_forces,
    ):
        """Advance the state machine for one physics frame and return autopilot actions."""
        actions = []
        if self.phase == "INITIALIZE":
            self._step_initialize(t, telemetry, params, actions)
        elif self.phase == "TAKEOFF":
            self._step_takeoff(t, local, speed)
        elif self.phase == "HOVER":
            self._step_hover(t, local, vel_nwu, speed, tilt, contacts, telemetry, actions)
        elif self.phase == "ROUTE":
            self._step_route(t, local, world_pos, vel_nwu, speed, contacts, telemetry, actions)
        elif self.phase == "OFFSET":
            self._step_offset(t, local, vel_nwu, speed, telemetry, actions)
        elif self.phase == "RETURN":
            self._step_return(t, local, vel_nwu, speed, telemetry, actions)
        elif self.phase == "DESCEND":
            self._step_descend(t, local, vel_nwu, telemetry, actions)
        elif self.phase == "ALIGN":
            self._step_align(t, local, vel_nwu, telemetry, actions)
        elif self.phase == "FINAL_DESCEND":
            self._step_final_descend(t, local, vel_nwu, speed, tilt, contacts, telemetry, actions)
        elif self.phase == "LAND":
            self._step_land(t, local, contacts, telemetry, actions)
        elif self.phase == "POST":
            self._step_post(t, local, speed, contacts, telemetry, motor_forces, actions)
        return actions

    def _step_initialize(self, t, telemetry, params, actions):
        if t > 50 and not self.parameters_verified:
            mismatch = {
                k: {"expected": v, "received": params.get(k)}
                for k, v in self.expected_params.items()
                if k not in params or not math.isclose(params[k], v, abs_tol=1e-6)
            }
            raise RuntimeError(f"Parameter verification failed: {mismatch}")
        if not self.parameters_verified and all(
            k in params and math.isclose(params[k], v, abs_tol=1e-6)
            for k, v in self.expected_params.items()
        ):
            self.parameters_verified = True
            self.record_event(
                t,
                "parameters_verified",
                values={k: params[k] for k in self.expected_params},
            )
        if (
            (t >= self.next_action or telemetry["armed"])
            and self.parameters_verified
            and telemetry["ready"]
        ):
            self.next_action = t + 2
            if telemetry["mode"] != "GUIDED":
                actions.append(("set_mode", "GUIDED"))
            elif not telemetry["armed"]:
                if telemetry["ekf_flags"] & EKF_READY_MASK == EKF_READY_MASK:
                    actions.append(("arm",))
                    self.record_event(t, "request_ARM")
            else:
                self.record_event(t, "ARMED")
                actions.append(("takeoff", 0.6))
                self.transition(t, "TAKEOFF")

    def _step_takeoff(self, t, local, speed):
        if abs(local[2] - 0.6) < 0.08 and speed < 0.08:
            if self.stable_since is None:
                self.stable_since = t
            if t - self.stable_since >= self.config.takeoff_settle_s:
                self.transition(t, "HOVER")
        else:
            self.stable_since = None
        if t - self.phase_start > 20:
            raise RuntimeError("Takeoff failed to settle")

    def _step_hover(self, t, local, vel_nwu, speed, tilt, contacts, telemetry, actions):
        self._setpoint(t, [0, 0, 0.6], local, vel_nwu, telemetry, actions)
        if contacts or abs(local[2] - 0.6) > 0.1 or speed > 0.15:
            raise RuntimeError("Hover bound violated")
        self.hover_samples.append([t, *local, speed, math.degrees(tilt)])
        if t - self.hover_samples[0][0] >= self.config.pre_route_hover_s:
            self.transition(t, "OFFSET" if self.route is None else "ROUTE")

    def _step_route(self, t, local, world_pos, vel_nwu, speed, contacts, telemetry, actions):
        target = self.route.target(t, world_pos, speed, contacts, vel_nwu)
        if target is None:
            self.route_summary = {
                "passed": True,
                "visited": self.route.visited,
                "max_path_error_m": self.route.max_path_error,
                "impact": self.route.impact,
            }
            self.transition(t, "RETURN")
            return
        self._setpoint(
            t,
            target - self.origin_nwu,
            local,
            vel_nwu,
            telemetry,
            actions,
            horizontal_limit=self.route.horizontal_command_limit_m_s,
            vertical_limit=self.route.vertical_command_limit_m_s,
            velocity_feedforward=self.route.reference_velocity,
            position_gain=self.route.mission["truth_position_gain_s_inv"],
            vertical_position_gain=self.route.mission["truth_vertical_position_gain_s_inv"],
        )

    def _step_offset(self, t, local, vel_nwu, speed, telemetry, actions):
        target_x = min(0.12, 0.04 * (t - self.phase_start))
        self._setpoint(t, [target_x, 0, 0.6], local, vel_nwu, telemetry, actions)
        if (
            t - self.phase_start > 6
            and np.linalg.norm(local - [0.12, 0, 0.6]) < 0.015
            and speed < 0.02
        ):
            self.record_event(t, "offset_reached", position_local_nwu=local.tolist())
            self.transition(t, "RETURN")
        if t - self.phase_start > 20:
            raise RuntimeError("Offset did not settle")

    def _step_return(self, t, local, vel_nwu, speed, telemetry, actions):
        return_x = (
            0.0 if self.route is not None else max(0.0, 0.12 - 0.04 * (t - self.phase_start))
        )
        self._setpoint(t, [return_x, 0, 0.6], local, vel_nwu, telemetry, actions)
        if (
            t - self.phase_start > self.config.return_settle_s
            and np.linalg.norm(local[:2]) < self.config.return_xy_m
            and abs(local[2] - 0.6) < 0.015
            and speed < self.config.return_speed_m_s
        ):
            self.record_event(t, "returned_over_slot", position_local_nwu=local.tolist())
            self.transition(t, "DESCEND")
        if t - self.phase_start > 25:
            raise RuntimeError("Return alignment failed")

    def _step_descend(self, t, local, vel_nwu, telemetry, actions):
        rate = self.config.descent_rate_m_s
        self._setpoint(
            t,
            [0, 0, max(0.12, 0.6 - rate * (t - self.phase_start))],
            local,
            vel_nwu,
            telemetry,
            actions,
            vertical_limit=rate,
        )
        if abs(local[2] - 0.12) < 0.005 and abs(vel_nwu[2]) < 0.01:
            self.transition(t, "ALIGN")
        elif t - self.phase_start > 25:
            raise RuntimeError("Approach did not settle above dock rim")

    def _step_align(self, t, local, vel_nwu, telemetry, actions):
        self._setpoint(t, [0, 0, 0.12], local, vel_nwu, telemetry, actions)
        if (
            np.linalg.norm(local[:2]) < 0.003
            and np.linalg.norm(vel_nwu[:2]) < 0.006
            and abs(local[2] - 0.12) < 0.005
        ):
            if self.stable_since is None:
                self.stable_since = t
            if t - self.stable_since >= self.config.alignment_hold_s:
                self.transition(t, "FINAL_DESCEND")
        else:
            self.stable_since = None
        if t - self.phase_start > 20:
            raise RuntimeError("Final dock alignment did not remain stable")

    def _step_final_descend(self, t, local, vel_nwu, speed, tilt, contacts, telemetry, actions):
        rate = self.config.final_descent_rate_m_s
        self._setpoint(
            t,
            [0, 0, max(-0.02, 0.12 - rate * (t - self.phase_start))],
            local,
            vel_nwu,
            telemetry,
            actions,
            vertical_limit=rate,
        )
        if local[2] < 0.1 and np.linalg.norm(local[:2]) > 0.006:
            raise RuntimeError("Dock alignment lost near rim")
        if contacts:
            landing = {
                "physics_time": t,
                "local_position": local.tolist(),
                "speed_m_s": speed,
                "tilt_deg": math.degrees(tilt),
                "contacts": contacts,
            }
            if speed > 0.15:
                raise RuntimeError("Landing too fast")
            if self.route is not None:
                mission_duration = t - self.takeoff_time
                landing["takeoff_to_dock_contact_s"] = mission_duration
                limit = self.config.max_takeoff_to_dock_s
                if mission_duration > limit:
                    raise RuntimeError(
                        f"Mission deadline exceeded ({limit:.3f} s): {mission_duration:.3f} s"
                    )
            self.landing = landing
            self.record_event(t, "touchdown", **landing)
            actions.append(("set_mode", "LAND"))
            self.next_action = t + 1
            self.transition(t, "LAND")
        if t - self.phase_start > 25:
            raise RuntimeError("Descent failed to contact dock")

    def _step_land(self, t, local, contacts, telemetry, actions):
        if telemetry["mode"] == "LAND" and telemetry["armed"]:
            self.land_mode_observed = True
        if telemetry["mode"] not in ("GUIDED", "LAND"):
            raise RuntimeError("Unexpected landing mode")
        if t >= self.next_action and telemetry["mode"] != "LAND":
            actions.append(("set_mode", "LAND"))
            self.next_action = t + 1
        if (
            not contacts
            or np.linalg.norm(local[:2]) > 0.007
            or abs(local[2] - 0.02) > 0.005
        ):
            raise RuntimeError("Landing did not remain in assigned slot")
        if not telemetry["armed"]:
            if not self.land_mode_observed or telemetry["mode"] != "LAND":
                raise RuntimeError("Disarmed without an observed normal LAND sequence")
            self.transition(t, "POST")
        elif t - self.phase_start > 15:
            raise RuntimeError("Normal landing auto-disarm timed out")

    def _step_post(self, t, local, speed, contacts, telemetry, motor_forces, actions):
        if telemetry["mode"] != "LAND":
            raise RuntimeError("Unexpected mode after landing")
        if (
            telemetry["armed"]
            or not contacts
            or speed > 0.01
            or np.linalg.norm(local[:2]) > 0.007
            or abs(local[2] - 0.02) > 0.005
        ):
            raise RuntimeError("Disarmed resting gate failed")
        if t - self.phase_start >= 1 and np.max(np.abs(motor_forces)) < 1e-5:
            self.passed = True
            self.record_event(
                t,
                "complete",
                position_local_nwu=local.tolist(),
                actual_thrust_N=motor_forces.tolist(),
            )
            actions.append(("complete",))


def _dispatch_actions(connection, actions, t, initial_yaw):
    """Send MAVLink commands requested by `FlightStateMachine`."""
    m = mavutil.mavlink
    mask = (
        m.POSITION_TARGET_TYPEMASK_AX_IGNORE
        | m.POSITION_TARGET_TYPEMASK_AY_IGNORE
        | m.POSITION_TARGET_TYPEMASK_AZ_IGNORE
        | m.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE
    )
    for action in actions:
        kind = action[0]
        if kind == "setpoint":
            _, target_ned, commanded_velocity = action
            connection.mav.set_position_target_local_ned_send(
                int(t * 1000),
                1,
                1,
                m.MAV_FRAME_LOCAL_NED,
                mask,
                *target_ned,
                *commanded_velocity,
                0,
                0,
                0,
                -initial_yaw,
                0,
            )
        elif kind == "set_mode":
            connection.set_mode(action[1])
        elif kind == "arm":
            connection.mav.command_long_send(
                1, 1, m.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0
            )
        elif kind == "takeoff":
            connection.mav.command_long_send(
                1, 1, m.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, action[1]
            )


def _drain_mavlink(connection, t, telemetry, params, requested, messages_log, event_fn):
    """Read pending MAVLink packets, update telemetry/params, and return `requested`."""
    while True:
        msg = connection.recv_match(blocking=False)
        if msg is None:
            break
        kind = msg.get_type()
        if kind == "BAD_DATA":
            continue
        messages_log.write(
            json.dumps({"physics_time": t, "message": msg.to_dict()}, default=str) + "\n"
        )
        if kind == "HEARTBEAT":
            telemetry.update(
                mode=mavutil.mode_string_v10(msg),
                armed=bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED),
                heartbeat_time=t,
            )
            if not requested:
                connection.mav.request_data_stream_send(
                    1, 1, mavutil.mavlink.MAV_DATA_STREAM_ALL, 20, 1
                )
                connection.mav.param_request_list_send(1, 1)
                requested = True
        elif kind == "LOCAL_POSITION_NED":
            telemetry.update(
                local_position=[msg.x, msg.y, msg.z],
                local_velocity=[msg.vx, msg.vy, msg.vz],
                local_time=t,
            )
        elif kind == "EKF_STATUS_REPORT":
            telemetry["ekf_flags"] = msg.flags
        elif kind == "PARAM_VALUE":
            params[msg.param_id] = msg.param_value
        elif kind == "STATUSTEXT":
            event_fn(t, "STATUSTEXT", text=msg.text)
            if msg.text == "ArduPilot Ready":
                telemetry["ready"] = True
        elif kind == "COMMAND_ACK":
            event_fn(t, "COMMAND_ACK", command=msg.command, result=msg.result)
    return requested


def _build_metadata(command, scene, binary, defaults, ap, plant, view, speedup, dynamics, output, route):
    """Snapshot SITL, scene, and model provenance before launching."""
    if dynamics is not None:
        import copy
        from ..experiments.calibration import load_profile

        profile = copy.deepcopy(load_profile(dynamics))
        for evidence in profile["evidence"]:
            evidence["path"] = str((Path(dynamics).resolve().parent / evidence["path"]).resolve())
        (output / "dynamics.json").write_text(json.dumps(profile, indent=2))
    metadata = {
        "command": command,
        "scene": str(scene),
        "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "parameter_files": {str(p): p.read_text() for p in defaults},
        "scope": "single-vehicle dock takeoff/hover/return/land/disarm; no target mission",
        "guidance": "ArduPilot GUIDED, simulation-truth position and velocity correction for precision return",
        "origin_nwu": plant.origin.tolist(),
        "vehicle": "drone_1",
        "ardupilot_source_commit": subprocess.check_output(
            ["git", "-C", str(ap), "rev-parse", "HEAD"], text=True
        ).strip(),
        "mass_kg": float(plant.model.body_mass[plant.body]),
        "inertia_kg_m2": plant.model.body_inertia[plant.body].tolist(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "live_view": view,
        "requested_speedup": speedup,
    }
    if dynamics is not None:
        metadata["dynamics_profile"] = "dynamics.json"
        metadata["dynamics_profile_sha256"] = hashlib.sha256(
            (output / "dynamics.json").read_bytes()
        ).hexdigest()
    if route is not None:
        metadata["scope"] = "Red-dock single-vehicle blue-armor contact and return; simulation truth assisted"
        metadata["route_audit"] = route.audit
        metadata["mission"] = route.mission
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))


def run(scene, output, instance=31, *, view=False, speedup=None, dynamics=None, route=None):
    speedup = (1.0 if view else 5.0) if speedup is None else speedup
    if not math.isfinite(speedup) or speedup <= 0:
        raise ValueError("speedup must be finite and greater than zero")
    scene, output = Path(scene).resolve(), Path(output).resolve()
    plant = MicroPlant(scene, dynamics_profile=dynamics)
    bridge = Bridge(plant)
    if route is not None and np.linalg.norm(route.points[0] - (plant.origin + [0, 0, 0.6])) > 0.001:
        raise ValueError("Route must start at the tested dock hover position")
    if plant.data.ncon:
        raise ValueError("Initial scene contact requires review")
    mission_config = FlightMissionConfig.from_route(route)
    from rm27_sim.paths import resolve_asset
    ap = resolve_asset("rm27/autopilot/vendor/ardupilot")
    binary = ap / "build/sitl/bin/arducopter"
    micro_params = ROOT / "configs/micro_hover.parm"
    expected = dict(EXPECTED_PARAMS, **read_params(micro_params))
    defaults = [
        ap / "Tools/autotest/default_params/copter.parm",
        ap / "Tools/autotest/default_params/copter-X.parm",
        BRIDGE_ROOT / "hover.parm",
        micro_params,
    ]
    command = [
        str(binary),
        "--model",
        "JSON:127.0.0.1",
        "--rate",
        "500",
        "--speedup",
        f"{speedup:g}",
        "--instance",
        str(instance),
        "--defaults",
        ",".join(map(str, defaults)),
        "--home",
        "-35.363261,149.165230,584,0",
        "--wipe",
    ]
    output.mkdir(parents=True, exist_ok=False)
    _build_metadata(command, scene, binary, defaults, ap, plant, view, speedup, dynamics, output, route)

    fsm = FlightStateMachine(mission_config, expected, plant.origin, route=route)
    summary = {"passed": False, "failure": None, "events": fsm.events, "parameters_verified": False}
    telemetry = {"mode": None, "armed": False, "ready": False, "ekf_flags": 0}
    params = {}
    next_heartbeat = 0.0
    requested = False
    initial_yaw = math.atan2(
        plant.data.xmat[plant.body].reshape(3, 3)[1, 0],
        plant.data.xmat[plant.body].reshape(3, 3)[0, 0],
    )
    max_tilt = max_force = max_penetration = max_inactive_drift = 0.0
    process = connection = viewer = pacing_start = None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    started = time.monotonic()

    try:
        if view:
            from ..simulation.live_view import FlightView

            viewer = FlightView(plant)
            viewer.update(fsm.phase, telemetry, force=True)
        # Viewer initialization is outside the SITL startup timeout.
        started = time.monotonic()
        sock.bind(("127.0.0.1", 9002 + 10 * instance))
        sock.setblocking(False)
        wall_budget = max(
            120,
            mission_config.physics_deadline / speedup + 120
            if route is not None
            else 160 / speedup + 30,
        )
        with (output / "sitl.log").open("w") as sitl_log, (
            output / "frames.jsonl"
        ).open("w") as frames, (output / "mavlink.jsonl").open("w") as messages:
            process = subprocess.Popen(
                command, cwd=output, stdout=sitl_log, stderr=subprocess.STDOUT
            )
            while connection is None:
                if time.monotonic() - started > 15 or process.poll() is not None:
                    raise RuntimeError("SITL startup failed/timed out")
                try:
                    connection = mavutil.mavlink_connection(
                        f"tcp:127.0.0.1:{5760+10*instance}", source_system=255
                    )
                except OSError:
                    time.sleep(0.05)
            while time.monotonic() - started < wall_budget:
                if viewer is not None and not viewer.is_running():
                    raise RuntimeError("Live viewer closed; flight cancelled")
                if process.poll() is not None:
                    raise RuntimeError("SITL exited")
                if not select.select([sock], [], [], 0.1)[0]:
                    continue
                payload, address = sock.recvfrom(1024)
                reply, row = bridge.process(payload)
                sock.sendto(reply, address)
                t = float(plant.data.time)
                if viewer is not None:
                    if pacing_start is None:
                        pacing_start = time.monotonic() - t / speedup
                    delay = pacing_start + t / speedup - time.monotonic()
                    if delay > 0:
                        time.sleep(min(delay, 0.05))
                requested = _drain_mavlink(
                    connection, t, telemetry, params, requested, messages, fsm.record_event
                )
                if t >= next_heartbeat:
                    connection.mav.heartbeat_send(
                        mavutil.mavlink.MAV_TYPE_GCS,
                        mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                        0,
                        0,
                        0,
                    )
                    next_heartbeat = t + 1
                if row is None:
                    continue
                local = plant.qpos[:3] - plant.origin
                speed = float(np.linalg.norm(plant.qvel[:3]))
                rotation = plant.data.xmat[plant.body].reshape(3, 3)
                tilt = math.acos(float(np.clip(rotation[2, 2], -1, 1)))
                max_tilt = max(max_tilt, tilt)
                contacts = plant.contacts()
                row.update(
                    phase=fsm.phase,
                    telemetry=telemetry.copy(),
                    contacts=contacts,
                    all_qpos=plant.data.qpos.tolist(),
                    all_qvel=plant.data.qvel.tolist(),
                    all_motor_thrust_N=plant.data.actuator_force.tolist(),
                )
                frames.write(json.dumps(row, allow_nan=False) + "\n")
                if viewer is not None:
                    viewer.update(fsm.phase, telemetry)
                frame_force, frame_pen, frame_drift = check_frame_safety(
                    plant,
                    t,
                    local,
                    speed,
                    tilt,
                    contacts,
                    fsm.phase,
                    telemetry,
                    route=route,
                    physics_deadline=mission_config.physics_deadline,
                )
                max_force = max(max_force, frame_force)
                max_penetration = max(max_penetration, frame_pen)
                max_inactive_drift = max(max_inactive_drift, frame_drift)
                actions = fsm.step(
                    t,
                    local=local,
                    world_pos=plant.qpos[:3],
                    vel_nwu=plant.qvel[:3],
                    speed=speed,
                    tilt=tilt,
                    contacts=contacts,
                    telemetry=telemetry,
                    params=params,
                    motor_forces=plant.data.actuator_force[plant.motors],
                )
                _dispatch_actions(connection, actions, t, initial_yaw)
                if fsm.passed:
                    break
            if not fsm.passed:
                raise RuntimeError("Wall-clock deadline")
    except (Exception, KeyboardInterrupt) as error:
        summary["failure"] = f"{type(error).__name__}: {error}"
        fsm.record_event(plant.data.time, "failure", reason=summary["failure"])
    finally:
        if connection is not None:
            connection.close()
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        sock.close()
        if viewer is not None:
            summary["viewer_updates"] = viewer.updates
            if viewer.is_running():
                viewer.update(
                    "PASS" if fsm.passed else "STOPPED", telemetry, force=True
                )
            viewer.close()
        summary["passed"] = fsm.passed
        summary["parameters_verified"] = fsm.parameters_verified
        if fsm.route_summary is not None:
            summary["route"] = fsm.route_summary
        if any(bridge.stats[k] for k in ("duplicates", "missing", "resets", "invalid")):
            summary.update(passed=False, failure="Communication integrity gate failed")
        summary.update(
            phase=fsm.phase,
            physics_seconds=float(plant.data.time),
            wall_seconds=time.monotonic() - started,
            communication=bridge.stats,
            max_tilt_deg=math.degrees(max_tilt),
            max_contact_force_N=max_force,
            max_penetration_m=max_penetration,
            max_inactive_xy_drift_m=max_inactive_drift,
            final_local_position=(plant.qpos[:3] - plant.origin).tolist(),
            final_telemetry=telemetry,
            landing=fsm.landing,
            hover_samples=len(fsm.hover_samples),
            final_all_qpos=plant.data.qpos.tolist(),
            final_all_qvel=plant.data.qvel.tolist(),
            final_all_motor_thrust_N=plant.data.actuator_force.tolist(),
        )
        if fsm.hover_samples:
            h = np.array(fsm.hover_samples)
            summary["hover"] = {
                "duration_s": float(h[-1, 0] - h[0, 0]),
                "height_min_m": float(h[:, 3].min()),
                "height_max_m": float(h[:, 3].max()),
                "speed_max_m_s": float(h[:, 4].max()),
                "tilt_max_deg": float(h[:, 5].max()),
            }
        (output / "parameters.json").write_text(json.dumps(params, indent=2))
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instance", type=int, default=31)
    parser.add_argument("--dynamics", type=Path, help="Must match the compiled scene; simulation only")
    parser.add_argument("--view", action="store_true", help="Watch the live flight")
    parser.add_argument(
        "--speedup",
        type=float,
        help="Requested speed: default 1 with --view, otherwise 5",
    )
    args = parser.parse_args()
    return run(
        args.scene, args.output, args.instance, view=args.view, speedup=args.speedup, dynamics=args.dynamics
    )


if __name__ == "__main__":
    raise SystemExit(main())
