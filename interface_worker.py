"""Synthetic JSONL interface endpoint. No hardware, backend estimator or training is started."""
import contextlib
import importlib.metadata
import json
from pathlib import Path
import sys

def identity():
    modules = {n: str(Path(m.__file__).resolve()) for n, m in sys.modules.items()
               if getattr(m, "__file__", None) and (n == "interface_worker" or n.startswith(("rm27.", "rm27_contact_")))}
    versions = {}
    for name in ("numpy", "scipy", "mujoco", "pymavlink", "torch", "gymnasium", "stable-baselines3"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"source": SOURCE, "worker": str(Path(__file__).resolve()), "python": sys.executable,
            "python_version": sys.version, "modules": modules, "versions": versions,
            "qualification": "SYNTHETIC_INTERFACE_ONLY"}

SOURCE = "sim"

import numpy as np
from dataclasses import asdict
from rm27_contact_physics.model import VehicleEstimate
from rm27_contact_physics.teacher_interface import RateThrust, apply_proxy
from rm27_contact_physics.control import motor_mixer

def handle(kind, p):
    if kind == "hello": return identity()
    if kind == "state":
        state = VehicleEstimate(**{k: np.array(v, float) if isinstance(v, list) else v for k,v in p.items()})
        if (state.position.shape != (3,) or state.velocity.shape != (3,) or state.omega_body.shape != (3,)
                or state.rotation.shape != (3,3) or not np.isfinite(np.r_[state.position,state.velocity,state.omega_body,state.rotation.ravel(),state.timestamp]).all()
                or not np.allclose(state.rotation.T @ state.rotation,np.eye(3)) or not np.isclose(np.linalg.det(state.rotation),1)):
            raise ValueError("invalid VehicleEstimate")
        return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in asdict(state).items()}
    if kind == "ctbr":
        if p.get("frame") != "FLU" or p.get("units") != ["N", "rad/s"]: raise ValueError("control units/frame mismatch")
        v=np.asarray(p["action"],float)
        if v.shape != (4,) or not np.isfinite(v).all() or not 0<=v[0]<=p["maximum_collective_N"]: raise ValueError("invalid CTBR")
        action=RateThrust(v[1:],float(v[0]))
        m=p["mapping"]
        motors,saturated=apply_proxy(action,np.asarray(m["omega"]),np.asarray(m["inertia"]),
                                    np.linalg.inv(motor_mixer(m["arm_m"],m["yaw_coefficient_m"])),
                                    m["rate_gain"],p["maximum_collective_N"]/4,return_saturation=True)
        return {"motors_N":motors.tolist(),"saturated":bool(saturated),"physics_stepped":False}
    raise ValueError("unsupported kind")

def main():
    previous = -1
    for line in sys.stdin:
        request = None
        try:
            request = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
            if (type(request.get("version")) is not int or request.get("version") != 1 or request.get("source") != "coordinator"
                    or type(request.get("seq")) is not int or request["seq"] <= previous
                    or request.get("input_kind") != "synthetic"):
                raise ValueError("invalid envelope/source/sequence/input_kind")
            previous = request["seq"]
            with contextlib.redirect_stdout(sys.stderr):
                result = handle(request["kind"], request["payload"])
            reply = {"version": 1, "source": SOURCE, "seq": request["seq"],
                     "input_kind": "synthetic", "kind": request["kind"], "ok": True, "payload": result}
        except Exception as exc:
            reply = {"version": 1, "source": SOURCE, "seq": request.get("seq") if isinstance(request, dict) else None,
                     "input_kind": "synthetic", "kind": request.get("kind") if isinstance(request, dict) else None,
                     "ok": False, "error": str(exc), "error_type": type(exc).__name__}
        print(json.dumps(reply, allow_nan=False), flush=True)

if __name__ == "__main__":
    main()
