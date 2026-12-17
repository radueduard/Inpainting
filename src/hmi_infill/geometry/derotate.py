"""Solar differential rotation as a motion model between full-disk images.

A pixel of the destination frame is lifted to heliographic coordinates, rotated
to the time of the source frame and projected back, which gives the source
position to sample. Perspective (finite observer distance), the B0 angle, the
roll angle (CROTA2, about 180 deg for HMI) and the observer's own motion
(through its Carrington longitude) are all taken from the FITS header, so the
same code holds for a viewpoint away from the Earth such as L5.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np
from numba import njit

from ..prep import disk_geometry

# Sidereal rate A + B sin^2(lat) + C sin^4(lat), deg/day.
ROTATION_LAWS = {
    "snodgrass_magnetic": (14.307, -1.980, -2.150),   # Snodgrass (1983), Mt Wilson magnetograms
    "snodgrass_ulrich": (14.713, -2.396, -1.787),     # Snodgrass & Ulrich (1990), Doppler features
    "rigid": (14.1844, 0.0, 0.0),                     # Carrington
}
CARRINGTON = 14.1844           # sidereal Carrington rotation, deg/day
EARTH_ORBIT = 0.9856           # mean motion of an Earth-bound observer, deg/day
RSUN_M = 6.96e8
AU_IN_RSUN = 1.495978707e11 / RSUN_M


def diff_rot_rate(lat, law: str = "snodgrass_magnetic"):
    """Sidereal rotation rate [deg/day] at heliographic latitude `lat` [deg]."""
    a, b, c = ROTATION_LAWS[law]
    s2 = np.sin(np.deg2rad(lat)) ** 2
    return a + b * s2 + c * s2 ** 2


def _parse_time(s: str) -> float:
    """JSOC ('2024.05.09_08:36:00_TAI') or ISO time string -> seconds (arbitrary epoch)."""
    s = str(s).strip()
    for suffix in ("_TAI", "_UTC", "Z"):
        s = s.removesuffix(suffix)
    if "_" in s:
        d, t = s.split("_", 1)
        s = d.replace(".", "-") + "T" + t
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


@dataclass(frozen=True)
class DiskWCS:
    """What is needed to map pixels to the solar surface (angles in deg, time in s)."""
    x0: float
    y0: float
    r: float
    crota: float = 0.0
    b0: float = 0.0
    l0: float | None = None              # Carrington longitude of the observer
    dist: float = AU_IN_RSUN             # observer distance in solar radii
    time: float | None = None

    @classmethod
    def from_header(cls, h) -> "DiskWCS":
        x0, y0, r = disk_geometry(h)
        rsun = float(h.get("RSUN_REF", RSUN_M))
        t = next((_parse_time(h[k]) for k in ("T_REC", "T_OBS", "DATE-OBS") if h.get(k)), None)
        l0 = h.get("CRLN_OBS")
        return cls(float(x0), float(y0), float(r), float(h.get("CROTA2", 0.0)), float(h.get("CRLT_OBS", 0.0)),
                   None if l0 is None else float(l0),
                   float(h["DSUN_OBS"]) / rsun if "DSUN_OBS" in h else AU_IN_RSUN, t)

    to_dict = asdict


def as_wcs(h) -> DiskWCS:
    """Accept a DiskWCS, its dict form (Trial.meta["wcs"]) or a FITS header."""
    if isinstance(h, DiskWCS):
        return h
    return DiskWCS(**h) if type(h) is dict else DiskWCS.from_header(h)


def heliographic(wcs: DiskWCS, x, y):
    """Pixel -> (latitude, longitude from the central meridian) [deg]; NaN off the disk."""
    ca, sa = np.cos(np.deg2rad(wcs.crota)), np.sin(np.deg2rad(wcs.crota))
    u, v = (np.asarray(x, float) - wcs.x0) / wcs.r, (np.asarray(y, float) - wcs.y0) / wcs.r
    d = wcs.dist
    limb = 1.0 / np.sqrt(d * d - 1.0)                 # tangent of the apparent radius
    tx, ty = (u * ca - v * sa) * limb, (u * sa + v * ca) * limb
    q = 1.0 + tx ** 2 + ty ** 2
    with np.errstate(invalid="ignore"):
        s = (d - np.sqrt(d * d - q * (d * d - 1.0))) / q      # ray / sphere, nearest intersection
        X, Y, Z = tx * s, ty * s, d - s
        cb, sb = np.cos(np.deg2rad(wcs.b0)), np.sin(np.deg2rad(wcs.b0))
        lat = np.arcsin(np.clip(Y * cb + Z * sb, -1, 1))
        lon = np.arctan2(X, Z * cb - Y * sb)
    return np.rad2deg(lat), np.rad2deg(lon)


def _project(wcs: DiskWCS, lat, lon):
    """(lat, lon from CM) [deg] -> pixel; NaN for points behind the limb."""
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    cb, sb = np.cos(np.deg2rad(wcs.b0)), np.sin(np.deg2rad(wcs.b0))
    X = np.cos(la) * np.sin(lo)
    Yh, Zh = np.sin(la), np.cos(la) * np.cos(lo)
    Y, Z = Yh * cb - Zh * sb, Yh * sb + Zh * cb
    d = wcs.dist
    f = np.sqrt(d * d - 1.0) / (d - Z)
    tx, ty = X * f, Y * f
    ca, sa = np.cos(np.deg2rad(wcs.crota)), np.sin(np.deg2rad(wcs.crota))
    u, v = tx * ca + ty * sa, -tx * sa + ty * ca
    with np.errstate(invalid="ignore"):
        hidden = ~(Z >= 1.0 / d)
    return (np.where(hidden, np.nan, wcs.x0 + wcs.r * u), np.where(hidden, np.nan, wcs.y0 + wcs.r * v))


def derotation_map(src, dst, x, y, dt: float | None = None, law: str = "snodgrass_magnetic"):
    """Position in frame `src` of the solar feature seen at pixel (x, y) of frame `dst`.

    `dt` = t_dst - t_src in seconds (default: from the headers).

    Pixels beyond the limb (the HMI images reach 1.04 solar radii) do not see
    the surface: what they contain is fixed to the disk, so they map to the same
    position relative to the disk. Points of the surface that were behind the
    limb in `src` give NaN.
    """
    src, dst = as_wcs(src), as_wcs(dst)
    if dt is None:
        if src.time is None or dst.time is None:
            raise ValueError("no time in the headers: pass dt")
        dt = dst.time - src.time
    lat, lon = heliographic(dst, x, y)
    days = dt / 86400.0
    if src.l0 is not None and dst.l0 is not None:
        # Carrington longitudes: the observer's motion is exact, whatever its orbit
        shift = (dst.l0 - src.l0 + 180.0) % 360.0 - 180.0
        lon_src = lon + shift - (diff_rot_rate(lat, law) - CARRINGTON) * days
    else:
        lon_src = lon - (diff_rot_rate(lat, law) - EARTH_ORBIT) * days
    sx, sy = _project(src, lat, lon_src)
    beyond = np.isnan(lat)
    if np.any(beyond):
        k, turn = src.r / dst.r, np.deg2rad(dst.crota - src.crota)
        u, v = (np.asarray(x, float) - dst.x0) * k, (np.asarray(y, float) - dst.y0) * k
        sx = np.where(beyond, src.x0 + u * np.cos(turn) - v * np.sin(turn), sx)
        sy = np.where(beyond, src.y0 + u * np.sin(turn) + v * np.cos(turn), sy)
    return sx, sy


@njit(cache=True)
def _keys(t):
    """Cubic convolution weights (a = -1/2) for taps -1, 0, 1, 2."""
    t2, t3 = t * t, t * t * t
    return (-0.5 * t + t2 - 0.5 * t3, 1 - 2.5 * t2 + 1.5 * t3, 0.5 * t + 2 * t2 - 1.5 * t3,
            -0.5 * t2 + 0.5 * t3)


@njit(cache=True)
def warp(img, ok, sx, sy):
    """Sample `img` at (sx, sy), using only pixels flagged in `ok`.

    Bicubic (cubic convolution, whose 4x4 support never smears a hole further
    than that) where all taps are usable, else bilinear, else the nearest
    pixel. Returns (values, validity).
    """
    H, W = img.shape
    out = np.zeros(sx.shape)
    val = np.zeros(sx.shape, np.bool_)
    for i in range(sx.shape[0]):
        for j in range(sx.shape[1]):
            x, y = sx[i, j], sy[i, j]
            if not (x > -0.5 and y > -0.5 and x < W - 0.5 and y < H - 0.5):     # also rejects NaN
                continue
            ix, iy = int(np.floor(x)), int(np.floor(y))
            fx, fy = x - ix, y - iy
            full = ix >= 1 and iy >= 1 and ix + 2 < W and iy + 2 < H
            if full:
                for a in range(-1, 3):
                    for b in range(-1, 3):
                        if not ok[iy + a, ix + b]:
                            full = False
            if full:
                wx, wy = _keys(fx), _keys(fy)
                s = 0.0
                for a in range(4):
                    for b in range(4):
                        s += wy[a] * wx[b] * img[iy + a - 1, ix + b - 1]
                out[i, j], val[i, j] = s, True
                continue
            if (ix >= 0 and iy >= 0 and ix + 1 < W and iy + 1 < H and ok[iy, ix] and ok[iy, ix + 1]
                    and ok[iy + 1, ix] and ok[iy + 1, ix + 1]):
                out[i, j] = ((1 - fy) * ((1 - fx) * img[iy, ix] + fx * img[iy, ix + 1])
                             + fy * ((1 - fx) * img[iy + 1, ix] + fx * img[iy + 1, ix + 1]))
                val[i, j] = True
                continue
            nx, ny = min(max(int(np.floor(x + 0.5)), 0), W - 1), min(max(int(np.floor(y + 0.5)), 0), H - 1)
            if ok[ny, nx]:
                out[i, j], val[i, j] = img[ny, nx], True
    return out, val


def derotate(img, hdr_src, hdr_dst, dt: float | None = None, ok=None, law: str = "snodgrass_magnetic",
             rows: tuple[int, int] | None = None):
    """Warp `img` (frame src) onto the grid of frame dst. Returns (warped, validity).

    ok: usable source pixels (on disk, received); NaNs are excluded anyway.
    rows: only compute rows [a, b) of the output (the result then has b - a rows).
    """
    img = np.ascontiguousarray(img, np.float64)
    finite = np.isfinite(img)
    ok = finite if ok is None else (np.asarray(ok, bool) & finite)
    a, b = rows or (0, img.shape[0])
    yy, xx = np.mgrid[a:b, : img.shape[1]].astype(float)
    sx, sy = derotation_map(hdr_src, hdr_dst, xx, yy, dt, law)
    return warp(np.where(finite, img, 0.0), np.ascontiguousarray(ok), sx, sy)
