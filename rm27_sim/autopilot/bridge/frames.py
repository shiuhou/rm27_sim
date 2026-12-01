"""Explicit NWU→NED world and FLU→FRD body basis transformations."""

import mujoco
import numpy as np

BASIS = np.diag([1.0, -1.0, -1.0])
GRAVITY = np.array([0.0, 0.0, -9.81])


def to_ap(vector):
    return BASIS @ np.asarray(vector, dtype=float)


def attitude_to_ap(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-12:
        raise ValueError("expected finite nonzero WXYZ quaternion")
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, q / np.linalg.norm(q))
    transformed = BASIS @ rotation.reshape(3, 3) @ BASIS.T
    result = np.empty(4)
    mujoco.mju_mat2Quat(result, transformed.ravel())
    return result


def specific_force(rotation_body_to_world, acceleration_world, gravity=GRAVITY):
    return to_ap(
        np.asarray(rotation_body_to_world).T
        @ (np.asarray(acceleration_world) - gravity)
    )


def extract_ap_state(
    model,
    data,
    body_id,
    qpos,
    qvel,
    linear_accel_world,
    origin=None,
):
    """Build the ArduPilot JSON sensor payload for a MuJoCo free body."""
    rotation = data.xmat[body_id].reshape(3, 3)
    position_nwu = qpos[:3] if origin is None else qpos[:3] - origin
    return {
        "timestamp": float(data.time),
        "imu": {
            "gyro": to_ap(qvel[3:6]).tolist(),
            "accel_body": specific_force(
                rotation, linear_accel_world, model.opt.gravity
            ).tolist(),
        },
        "position": to_ap(position_nwu).tolist(),
        "velocity": to_ap(qvel[:3]).tolist(),
        "quaternion": attitude_to_ap(qpos[3:7]).tolist(),
    }


def extract_truth(data, qpos, qvel, motors=slice(None)):
    """Build the NWU/FLU truth record for a MuJoCo free body and its motors."""
    return {
        "position_nwu": qpos[:3].tolist(),
        "velocity_nwu": qvel[:3].tolist(),
        "quaternion_flu_to_nwu": qpos[3:7].tolist(),
        "body_rates_flu": qvel[3:6].tolist(),
        "command_thrust_n": data.ctrl[motors].tolist(),
        "actual_thrust_n": data.actuator_force[motors].tolist(),
    }
