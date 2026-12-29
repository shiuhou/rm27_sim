"""Shared outcome policy: historical results and actual no-contact time."""
import pytest
from rm27_sim.simulation.asm2 import ContactOutcomePolicy


def test_contact_profile_rejects_unknown_and_preserves_default():
    policy = ContactOutcomePolicy()
    assert policy.profile == policy.LEGACY
    assert not policy.qualified([])
    assert policy.blocks_recovery(False, True)
    with pytest.raises(ValueError, match='UNKNOWN_CONTACT_OUTCOME_PROFILE'):
        ContactOutcomePolicy('typo')


def test_incidental_contact_does_not_veto_but_restarts_hold():
    policy = ContactOutcomePolicy(ContactOutcomePolicy.OUTCOME)
    assert not policy.blocks_recovery(False, True)
    assert policy.blocks_recovery(True, False)
    assert policy.blocks_recovery(True, True)
    # A later touch interrupts an established window. Even a long control
    # interval ending >30ms after contact cannot include contact in its hold.
    last_contact, since = 1., None
    for start, active, contact, expected_since in [
        (1.04, False, None, 1.04), (1.08, False, None, 1.04),
        (1.12, True, 1.121, None), (1.16, False, None, 1.16)]:
        if contact is not None:
            last_contact = contact
        interval = dict(start_s=start, end_s=start+.04, active_contact=active)
        stable = policy.contact_free_window(interval, last_contact)
        since = (start if since is None else since) if stable else None
        assert since == expected_since
    assert not policy.contact_free_window(dict(start_s=2., active_contact=False), 1.98)
    assert policy.contact_free_window(dict(start_s=2.01, active_contact=False), 1.98)
    assert not policy.contact_free_window(dict(start_s=2., active_contact=False), None)


def test_interval_stream_retains_missing_clearance_and_geometry_counts():
    from types import SimpleNamespace
    import mujoco
    from rm27_sim.simulation.asm2 import ContactScorer

    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <asset><mesh name="pad" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/></asset>
          <worldbody>
            <geom type="sphere" size=".1" name="plate"/>
            <body pos="0 0 2"><freejoint/><geom type="mesh" mesh="pad" name="contact"/></body>
          </worldbody>
        </mujoco>""")
    scorer = ContactScorer(
        SimpleNamespace(model=model, body=1),
        dict(armor_surface_center_m=[0, 0, 0], armor_normal=[0, 0, 1],
             slope_axis=[1, 0, 0], across_axis=[0, 1, 0],
             contact_region_halfsize_slope_across_m=[1, 1], registered_contact_geoms=['plate']),
        dict(contact_patches=[dict(name='contact')]), dict(front_plate_backing_indices=[]))
    row = scorer.interval_stream_row(mujoco.MjData(model), SimpleNamespace(timestamp=1.),
                                     SimpleNamespace(timestamp=1.001), [], finite=True,
                                     compute_target_clearance=False)
    assert row['registered_target_clearance_m'] is None
    assert row['aircraft_collision_geometry_count'] == 1
    assert row['registered_collision_geometry_count'] == 2
    assert not row['active_contact']
