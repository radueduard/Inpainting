import numpy as np
import pytest

from hmi_infill.geometry import DiskWCS, derotate, derotation_map, diff_rot_rate, heliographic
from hmi_infill.geometry.derotate import _parse_time, _project


def test_rotation_rate_decreases_towards_the_poles():
    assert diff_rot_rate(0) == pytest.approx(14.307)
    assert diff_rot_rate(30) > diff_rot_rate(60) and diff_rot_rate(-30) == diff_rot_rate(30)


@pytest.mark.parametrize("crota,b0", [(0, 0), (180.07, -3.2), (35, 7)])
def test_projection_roundtrip(crota, b0):
    w = DiskWCS(127.3, 126.1, 110, crota, b0)
    x, y = np.random.default_rng(0).uniform(60, 190, (2, 500))
    x2, y2 = _project(w, *heliographic(w, x, y))
    assert np.allclose(x2, x) and np.allclose(y2, y)
    lat, lon = heliographic(w, 127.3, 126.1)
    assert lat == pytest.approx(b0) and lon == pytest.approx(0, abs=1e-9)
    assert np.isnan(heliographic(w, 127.3 + 111, 126.1)[0])


def test_direction_and_size_of_the_motion():
    """Solar west is right for CROTA2 = 0: features move right, so they came from the left."""
    w = DiskWCS(1023.5, 1023.5, 940)
    sx, sy = derotation_map(w, w, np.array([1023.5]), np.array([1023.5]), dt=36 * 60)
    assert 1023.5 - sx[0] == pytest.approx(940 * np.deg2rad((14.307 - 0.9856) * 0.025), rel=0.01)   # 5.5 px
    assert sy[0] == pytest.approx(1023.5)
    flipped = DiskWCS(1023.5, 1023.5, 940, crota=180)
    assert derotation_map(flipped, flipped, np.array([1023.5]), np.array([1023.5]), dt=2160)[0][0] > 1023.5


def test_carrington_longitudes_match_earth_orbit():
    a = DiskWCS(500, 500, 450, l0=2.0, time=0.0)
    b = DiskWCS(500, 500, 450, l0=2.0 - (14.1844 - 0.9856) + 360, time=86400.0)
    x, y = np.array([430.0, 600.0]), np.array([520.0, 300.0])
    with_l0 = derotation_map(a, b, x, y)
    without = derotation_map(DiskWCS(500, 500, 450), DiskWCS(500, 500, 450), x, y, dt=86400.0)
    assert np.allclose(with_l0, without, atol=1e-6)


def test_parse_time():
    assert _parse_time("2024.05.09_09:12:00_TAI") - _parse_time("2024-05-09T08:36:00") == 2160


def test_holes_do_not_leak(pmi_frames):
    img, h0 = pmi_frames[0][0]["icnt"], pmi_frames[0][1]
    ok = np.isfinite(img)
    ok[100:108] = False
    bad = np.where(ok, img, 1e9)
    out, good = derotate(bad, h0, pmi_frames[1][1], ok=ok)
    assert out[good].max() < 1e6 and 0.8 < good.sum() / np.isfinite(img).sum() < 1


def test_derotation_reduces_the_frame_difference(pmi_frames):
    """Milestone 4: derotated frame k-1 is closer to frame k than the unwarped one."""
    (p0, h0), (p1, h1) = pmi_frames[0], pmi_frames[1]
    warped, ok = derotate(p0["blos"], h0, h1)
    ok &= np.isfinite(p1["blos"]) & np.isfinite(p0["blos"])
    rms = lambda a: np.sqrt(np.mean((a - p1["blos"])[ok] ** 2))
    assert rms(warped) < 0.5 * rms(p0["blos"])


def test_beyond_the_limb_is_fixed_to_the_disk():
    """No rotation off the sphere, but the pointing, size and roll of the source frame still apply."""
    a, b = DiskWCS(500, 500, 450, crota=10), DiskWCS(510, 495, 459, crota=13)
    ang = np.linspace(0, 2 * np.pi, 13)
    x, y = 510 + 1.02 * 459 * np.cos(ang), 495 + 1.02 * 459 * np.sin(ang)
    sx, sy = derotation_map(a, b, x, y, dt=2160)
    assert np.allclose(np.hypot(sx - 500, sy - 500), 1.02 * 450)
    # continuous with the map of the surface across the limb at the poles, where nothing rotates away
    w = DiskWCS(500, 500, 450, crota=10)
    for s, d in ((w, b),):
        pole = np.deg2rad(90 - d.crota)
        px, py = (d.x0 + d.r * f * np.cos(pole) for f in (0.999, 1.001)), (d.y0 + d.r * f * np.sin(pole) for f in (0.999, 1.001))
        mx, my = derotation_map(s, d, np.array(list(px)), np.array(list(py)), dt=2160)
        assert np.hypot(mx[1] - mx[0], my[1] - my[0]) < 3
