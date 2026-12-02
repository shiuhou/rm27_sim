from copy import deepcopy

import numpy as np
import pytest

from rm27_sim.experiments import sysid_motor_demo as demo


def result():
    return dict(tau_s=.02666666666666667,
                thrust_coefficients=[[0, .5281299188733624, .37441130225630276]] * 4,
                I_xx=-5.144e-6, I_yy=3.112e-5, I_zz=2.440e-5, K_tau=7.567e-5)


@pytest.mark.parametrize('mutation', ['tau', 'shape', 'different_motors', 'idle', 'nonmonotone', 'nonfinite'])
def test_rejects_unsupported_motor_fits(mutation):
    fit = deepcopy(result())
    if mutation == 'tau':
        fit['tau_s'] = 0
    elif mutation == 'shape':
        fit['thrust_coefficients'] = [[0, 1, 1]]
    elif mutation == 'different_motors':
        fit['thrust_coefficients'][1] = [0, 1, 1]
    elif mutation == 'idle':
        fit['thrust_coefficients'] = [[.1, 1, 1]] * 4
    elif mutation == 'nonmonotone':
        fit['thrust_coefficients'] = [[0, -1, 1]] * 4
    else:
        fit['tau_s'] = float('nan')
    with pytest.raises(ValueError):
        demo.motor_fit(fit)


@pytest.mark.parametrize('curve', [[0, .5281299188733624, .37441130225630276], [0, .9, 0]])
def test_command_inverse_reproduces_forces_for_linear_and_quadratic_fits(curve):
    force = np.linspace(0, sum(curve), 101)
    command = demo.command_for_force(force, curve)
    np.testing.assert_allclose(np.polynomial.polynomial.polyval(command, curve), force, atol=1e-15)
    assert command[0] == 0
    assert command[-1] == pytest.approx(1)


def test_doublet_returns_to_trim_and_hover_has_no_pulse():
    times = [0, 1, 1.3999, 1.4, 1.7999, 1.8, 4]
    assert [demo.collective_scale(t, 'pulse') for t in times] == [1, 1.08, 1.08, .92, .92, 1, 1]
    assert all(demo.collective_scale(t, 'hover') == 1 for t in times)


def test_existing_output_is_preserved(tmp_path):
    with pytest.raises(ValueError, match='already exists'):
        demo.run(tmp_path / 'missing.py', tmp_path / 'missing.json', tmp_path)
