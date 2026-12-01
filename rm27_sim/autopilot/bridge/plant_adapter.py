"""Direct actuator access; no invocation of the custom controller."""

from pathlib import Path
import mujoco
import numpy as np
from .actuators import PLANT_ROTORS, pwm_to_thrust
from .frames import extract_ap_state, extract_truth

MODEL = Path(__file__).resolve().parents[1] / "models/quadrotor_m1.xml"


class Plant:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = mujoco.MjData(self.model)
        self.body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "quadrotor")
        names = tuple(
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(self.model.nu)
        )
        if names != PLANT_ROTORS or self.model.opt.timestep != 0.002:
            raise ValueError("plant actuator layout or timestep changed")
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def step(self, pwm):
        self.data.ctrl[:] = pwm_to_thrust(pwm)
        mujoco.mj_step(self.model, self.data)
        # Synchronize derived dynamics with the post-integration pose/time.
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def state(self):
        d = self.data
        return extract_ap_state(
            self.model, d, self.body, d.qpos, d.qvel, d.qacc[:3]
        )

    def truth(self):
        return extract_truth(self.data, self.data.qpos, self.data.qvel)
