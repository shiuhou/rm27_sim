"""Aircraft adapter checks; no firmware launch or simulation campaign."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from rm27_sim.autopilot.first_flight import Aircraft, sha


def test_invalid_registered_xml_hash_is_rejected_before_model_compilation(tmp_path):
    source = tmp_path / "model.xml"
    source.write_text("not a model; identity must be checked before parsing")
    (tmp_path / "plant.json").write_text("{}")
    (tmp_path / "provenance.json").write_text(json.dumps({"payload_sha256": "0" * 64}))
    registry = dict(aircraft="ASM2", release="1.0.0", mujoco_proxy="0.1.0", mass_kg=.142,
                    mujoco_version=mujoco.__version__, plant_metadata="plant.json",
                    provenance="provenance.json", archive_payload_sha256="0" * 64,
                    entries={"default": dict(path="model.xml", sha256="0" * 64)})
    path = tmp_path / "aircraft.json"
    path.write_text(json.dumps(registry))
    with pytest.raises(ValueError, match="Aircraft or MuJoCo identity mismatch"):
        Aircraft(path, tmp_path)
    assert not (tmp_path / "scene.xml").exists()


@pytest.fixture(scope="module")
def registered_aircraft(tmp_path_factory):
    # Optional local payload is intentionally not bundled in a standalone clone.
    integration = Path(os.environ.get("RM27_INTEGRATION_ROOT", Path(__file__).resolve().parents[3]))
    path = integration / "data/shared_aircraft/aircraft.json"
    if not path.is_file():
        pytest.skip("Registered ASM2 payload unavailable; configure the shared aircraft assets")
    registry = json.loads(path.read_text())
    source = path.parent / registry["entries"]["default"]["path"]
    metadata_path = path.parent / registry["plant_metadata"]
    provenance_path = path.parent / registry["provenance"]
    if not all(p.is_file() for p in (source, metadata_path, provenance_path)):
        pytest.skip("Registered ASM2 model/metadata/provenance payload missing")
    provenance = json.loads(provenance_path.read_text())
    if any(not (provenance_path.parent / name).is_file() for name in provenance["files"]):
        pytest.skip("Registered ASM2 payload is incomplete; compile check requires its recorded assets")
    if mujoco.__version__ != registry["mujoco_version"]:
        pytest.skip(f"Registered ASM2 requires MuJoCo {registry['mujoco_version']}, found {mujoco.__version__}")
    before = sha(source)
    baseline = mujoco.MjModel.from_xml_path(str(source))
    aircraft = Aircraft(path, tmp_path_factory.mktemp("first-flight-aircraft"))
    assert sha(source) == before
    return aircraft, baseline, json.loads(metadata_path.read_text())


def test_registered_mass_full_inertia_geometry_and_actuators_are_preserved(registered_aircraft):
    aircraft, baseline, metadata = registered_aircraft
    current, body = aircraft.model, aircraft.body
    old_body = baseline.body(aircraft.name).id
    assert current.body_mass[body] == pytest.approx(.142, abs=1e-12)
    np.testing.assert_array_equal(current.body_ipos[body], baseline.body_ipos[old_body])
    np.testing.assert_array_equal(current.body_inertia[body], baseline.body_inertia[old_body])
    np.testing.assert_array_equal(current.body_iquat[body], baseline.body_iquat[old_body])
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, current.body_iquat[body])
    rotation = rotation.reshape(3, 3)
    tensor = rotation @ np.diag(current.body_inertia[body]) @ rotation.T
    # Exact compiled-baseline equality above is the preservation check. The
    # independently supplied metadata retains more decimal digits than the XML tensor.
    np.testing.assert_allclose(tensor, metadata["inertia_body_kg_m2"], atol=5e-14, rtol=0)
    assert abs(tensor[0, 2]) > 1e-6  # The material off-diagonal CAD term is retained.
    now = np.flatnonzero(current.geom_bodyid == body)
    old = np.flatnonzero(baseline.geom_bodyid == old_body)
    colliders = (current.geom_contype[now] | current.geom_conaffinity[now]) != 0
    assert np.count_nonzero(colliders) == 3522
    for field in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_contype", "geom_conaffinity",
                  "geom_friction", "geom_solref", "geom_solimp"):
        np.testing.assert_array_equal(getattr(current, field)[now], getattr(baseline, field)[old])
    np.testing.assert_array_equal(current.mesh_vert, baseline.mesh_vert)
    np.testing.assert_array_equal(current.mesh_face, baseline.mesh_face)
    for field in ("actuator_gear", "actuator_ctrlrange", "actuator_dyntype", "actuator_dynprm"):
        np.testing.assert_array_equal(getattr(current, field), getattr(baseline, field))
    assert current.opt.timestep == metadata["free_flight_dt_s"] == .001
    assert baseline.opt.timestep == metadata["contact_dt_s"] == .0001
    assert aircraft.data.time == 0  # Compile/forward only; no integration was run.


def test_aircraft_state_uses_ned_frd_while_native_values_remain_unchanged():
    aircraft = Aircraft.__new__(Aircraft)
    aircraft.body = 0
    aircraft.qadr = aircraft.dadr = 0
    half = np.sqrt(.5)
    aircraft.data = SimpleNamespace(time=12.5, qpos=np.array([1., 2., 3., half, 0., 0., half]),
        qvel=np.array([4., 5., 6., .1, .2, .3]), qacc=np.array([.2, .3, .4, 0., 0., 0.]),
        xmat=np.array([[0., -1., 0., 1., 0., 0., 0., 0., 1.]]))
    native_qpos, native_qvel = aircraft.data.qpos.copy(), aircraft.data.qvel.copy()
    state = aircraft.state()
    assert state["timestamp"] == 12.5
    assert state["position"] == [1., -2., -3.]
    assert state["velocity"] == [4., -5., -6.]
    np.testing.assert_allclose(state["quaternion"], [half, 0., 0., -half], atol=1e-15)
    assert state["imu"]["gyro"] == [.1, -.2, -.3]
    np.testing.assert_allclose(state["imu"]["accel_body"], [.3, .2, -10.21], atol=1e-12)
    np.testing.assert_array_equal(aircraft.data.qpos, native_qpos)
    np.testing.assert_array_equal(aircraft.data.qvel, native_qvel)


@pytest.mark.parametrize('steps', [1, 4])
def test_normalized_rotors_route_to_registered_actuators_and_reject_invalid_inputs(monkeypatch, steps):
    aircraft = Aircraft.__new__(Aircraft)
    aircraft.model = object()
    aircraft.data = SimpleNamespace(ctrl=np.full(5, -1.))
    aircraft.motors = np.array([3, 0, 2, 1])
    aircraft.maximum = np.array([2., 4., 6., 8.])
    calls = []
    monkeypatch.setattr(mujoco, "mj_step", lambda model, data: calls.append("step"))
    monkeypatch.setattr(mujoco, "mj_forward", lambda model, data: calls.append("forward"))
    advance = aircraft.step_normalized if steps == 1 else lambda values: aircraft.step_normalized_batch(values, steps)
    advance([0., .25, .5, 1.])
    np.testing.assert_array_equal(aircraft.data.ctrl, [1., 8., 3., 0., -1.])
    expected_calls = ["step"] * steps + ["forward"]
    assert calls == expected_calls
    previous = aircraft.data.ctrl.copy()
    for invalid in ([], [0, 0, 0], [[0, 0, 0, 0]], [0, 0, 0, -.01], [0, 0, 0, 1.01],
                    [0, 0, 0, float("nan")], [0, 0, 0, float("inf")]):
        with pytest.raises(ValueError, match="Invalid normalized rotor command"):
            advance(invalid)
        np.testing.assert_array_equal(aircraft.data.ctrl, previous)
        assert calls == expected_calls
    for invalid_count in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match='positive integer'):
            aircraft.step_normalized_batch([0., 0., 0., 0.], invalid_count)
        np.testing.assert_array_equal(aircraft.data.ctrl, previous)
        assert calls == expected_calls
