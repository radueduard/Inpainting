import numpy as np
import pytest

from hmi_infill.ccsds122 import dwt
from hmi_infill.ccsds122.dwt_linear import forward_lin, inverse_lin, inverse_lin_adjoint


@pytest.mark.parametrize("shape", [(16, 16), (64, 128), (40, 72)])
def test_adjoint_dot_product(shape):
    rng = np.random.default_rng(0)
    c, y = rng.normal(size=shape), rng.normal(size=shape)
    a, b = np.vdot(inverse_lin(c), y), np.vdot(c, inverse_lin_adjoint(y))
    assert abs(a - b) < 1e-10 * np.linalg.norm(c) * np.linalg.norm(y)


def test_linear_roundtrip():
    x = np.random.default_rng(1).normal(size=(64, 96)) * 1000
    assert np.allclose(inverse_lin(forward_lin(x)), x, atol=1e-9)


def test_matches_integer_transform_within_rounding():
    rng = np.random.default_rng(2)
    c = rng.integers(-5000, 5000, (128, 128))
    assert np.abs(inverse_lin(c) - dwt.inverse(c)).max() < 6
    x = rng.integers(-5000, 5000, (128, 128))
    assert np.abs(forward_lin(x) - dwt.forward(x)).max() < 6


def test_input_not_modified():
    c = np.ones((32, 32))
    inverse_lin(c), inverse_lin_adjoint(c), forward_lin(c)
    assert np.all(c == 1)
