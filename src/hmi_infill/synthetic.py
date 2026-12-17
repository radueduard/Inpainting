"""Synthetic HMI-like images, for tests and for running the notebooks without data."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _random_field(shape, sigma, rng):
    f = ndimage.gaussian_filter(rng.standard_normal(shape), sigma)
    return f / f.std()


def sequence(n_frames: int = 6, size: int = 512, kind: str = "continuum",
             shift_px: float = 1.5, seed: int = 0) -> list[np.ndarray]:
    """Frames of a synthetic disk whose features drift by `shift_px` per frame.

    kind: "continuum" (limb darkening, granulation, spots, ~DN) or
          "magnetogram" (bipolar regions plus 10 G noise, Gauss).
    Off-disk pixels are NaN, like real HMI data.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size)).astype(float)
    c, r = size / 2, 0.45 * size
    rho2 = ((xx - c) ** 2 + (yy - c) ** 2) / r ** 2
    disk = rho2 <= 1
    mu = np.sqrt(np.clip(1 - rho2, 0, 1))

    pad = int(np.ceil(shift_px * n_frames)) + 8
    big = (size, size + pad)
    gran = _random_field(big, 1.5, rng)
    meso = _random_field(big, 12, rng)
    spots = [(rng.uniform(0.3, 0.7) * size, rng.uniform(0.3, 0.6) * size, rng.uniform(6, 14) * size / 512)
             for _ in range(3)]

    frames = []
    for t in range(n_frames):
        dx = t * shift_px
        coords = [yy, xx + pad - dx - 4]
        g = ndimage.map_coordinates(gran, coords, order=3, mode="nearest")
        m = ndimage.map_coordinates(meso, coords, order=3, mode="nearest")
        if kind == "continuum":
            img = 50000 * (1 - 0.6 * (1 - mu)) * (1 + 0.03 * g + 0.01 * m)
            for (sy, sx, sr) in spots:
                d2 = (yy - sy) ** 2 + (xx - sx - dx) ** 2
                img *= 1 - 0.7 * np.exp(-d2 / (2 * sr ** 2)) - 0.2 * np.exp(-d2 / (2 * (2.2 * sr) ** 2))
            img += rng.normal(0, 30, img.shape)
        elif kind == "magnetogram":
            img = 15 * m * mu
            for k, (sy, sx, sr) in enumerate(spots):
                for sign, off in ((1, -2.5), (-1, 2.5)):
                    d2 = (yy - sy) ** 2 + (xx - sx - dx - off * sr) ** 2
                    img += sign * (-1) ** k * 2500 * mu * np.exp(-d2 / (2 * sr ** 2))
            img += rng.normal(0, 10, img.shape)
        else:
            raise ValueError(kind)
        frames.append(np.where(disk, img, np.nan))
    return frames


def pmi_sequence(n_frames: int = 6, size: int = 512, seed: int = 0, cadence_s: float | None = None,
                 b0: float = -3.0, crota: float = 180.0):
    """Six coupled PMI-like products of a differentially rotating Sun, with FITS headers.

    Returns a list of (products, header) per frame, products being a dict
    icnt, blos, vlos, bmag, binc, bazi in physical units (NaN off the disk).
    The default cadence keeps the motion in pixels of 36 min at 2048 px.

    Persistent, slowly evolving: active regions, network, supergranulation.
    Renewed in every frame: granulation, oscillations, noise. Fixed to the disk:
    limb darkening, rotation velocity, spacecraft velocity. The field rotates
    0.1 deg/day faster than the default law of `geometry` and drifts polewards,
    so derotation is never perfect. B_los and the inverted vector have
    independent noise and a 5 % scale difference.
    """
    from astropy.io import fits

    from .geometry.derotate import CARRINGTON, DiskWCS, diff_rot_rate, heliographic

    rng = np.random.default_rng(seed)
    cadence_s = 36 * 60 * 2048 / size if cadence_s is None else cadence_s
    r, c = 0.46 * size, size / 2 - 0.3
    yy, xx = np.indices((size, size)).astype(float)
    ppd = r * np.pi / 180                                   # pixels per degree at disk centre
    grid = (int(180 * ppd), int(360 * ppd))

    def field(sigma_px):
        f = ndimage.gaussian_filter(rng.standard_normal(grid), sigma_px, mode=("nearest", "wrap"))
        return f / f.std()

    net = [field(2.0) for _ in range(2)]
    sup = [field(6.0) for _ in range(2)]
    spots = [(rng.choice([-1, 1]) * rng.uniform(8, 25), rng.uniform(-60, 60), rng.uniform(2.0, 4.0),
              rng.choice([-1, 1])) for _ in range(6)]
    l_ref, frames = 120.0, []
    for k in range(n_frames):
        t = k * cadence_s
        days = t / 86400
        l0 = (l_ref - (CARRINGTON - 0.9856) * days) % 360
        stamp = np.datetime64("2024-05-09T08:36:00") + np.timedelta64(int(round(t)), "s")
        h = fits.Header()
        arcsec = 945.0 / r
        for key, v in (("CRPIX1", c + 1), ("CRPIX2", c + 1), ("CRVAL1", 0.0), ("CRVAL2", 0.0),
                       ("CDELT1", arcsec), ("CDELT2", arcsec), ("CROTA2", crota), ("CRLT_OBS", b0),
                       ("CRLN_OBS", l0), ("DSUN_OBS", 1.511e11), ("RSUN_REF", 6.96e8), ("RSUN_OBS", 945.0),
                       ("R_SUN", r), ("T_REC", str(stamp).replace("-", ".").replace("T", "_") + "_TAI")):
            h[key] = v
        lat, lon = heliographic(DiskWCS.from_header(h), xx, yy)
        disk = np.isfinite(lat)
        la, lo = np.where(disk, lat, 0.0), np.where(disk, lon, 0.0)
        mu = np.sqrt(np.clip(1 - ((xx - c) ** 2 + (yy - c) ** 2) / r ** 2, 0, 1))
        la0 = la - 0.15 * np.sign(la) * days
        lo0 = lo + l0 - l_ref - (diff_rot_rate(la) + 0.1 - CARRINGTON) * days    # longitude at t = 0
        lo0 = (lo0 + 180) % 360 - 180
        pos = [(la0 + 90) * ppd, (lo0 + 180) * ppd]
        th = 0.10 * k                                        # slow evolution of the persistent pattern

        def persistent(pair):
            f = np.cos(th) * pair[0] + np.sin(th) * pair[1]
            return ndimage.map_coordinates(f, pos, order=3, mode=("nearest"))

        def renewed(sigma):
            f = ndimage.gaussian_filter(rng.standard_normal((size, size)), sigma)
            return f / f.std()

        n = persistent(net)
        br = 120 * np.sign(n) * np.clip(np.abs(n) - 1.3, 0, None)
        for (slat, slon, rad, sgn) in spots:
            for pol, off in ((1, -1.1), (-1, 1.1)):
                d2 = (la0 - slat + 0.2 * pol * rad) ** 2 + ((lo0 - slon - off * rad) * np.cos(np.deg2rad(la0))) ** 2
                br += sgn * pol * 2600 * np.exp(-(d2 / (0.75 * rad) ** 2) ** 1.5) * (1 + 0.05 * n)
        bz = np.where(disk, br * mu, 0.0)
        # horizontal components of the potential field with this vertical component
        ky, kx = np.fft.fftfreq(size)[:, None], np.fft.fftfreq(size)[None, :]
        kk = np.hypot(kx, ky)
        kk[0, 0] = 1
        F = np.fft.fft2(bz)
        bx, by = (np.real(np.fft.ifft2(-1j * q / kk * F)) for q in (kx, ky))

        blos = bz + rng.normal(0, 6, bz.shape)
        bl = bz / 1.05 + rng.normal(0, 12, bz.shape)
        bx, by = bx + rng.normal(0, 45, bz.shape), by + rng.normal(0, 45, bz.shape)
        bt = np.hypot(bx, by)
        bmag = np.hypot(bl, bt)
        strong = np.clip(np.hypot(bz, np.hypot(bx, by)) / 2200, 0, 1)
        u, v = (xx - c) / r, (yy - c) / r
        icnt = (50000 * (1 - 0.6 * (1 - mu)) * (1 - 0.75 * strong ** 2)
                * (1 + 0.03 * renewed(1.0) * (1 - strong)) + rng.normal(0, 60, bz.shape))
        vlos = (-1950 * u * (1 - 0.2 * v ** 2) + 1500 * np.sin(2 * np.pi * days) + 300 * (1 - mu)
                + (200 * renewed(1.3) + 80 * renewed(5)) * (1 - 0.8 * strong)
                + 250 * np.sqrt(1 - mu ** 2) * persistent(sup) + rng.normal(0, 15, bz.shape))
        prod = {"icnt": icnt, "blos": blos, "vlos": vlos, "bmag": bmag,
                "binc": np.rad2deg(np.arctan2(bt, bl)),
                "bazi": np.mod(np.rad2deg(np.arctan2(by, bx)), 180.0)}
        frames.append(({p: np.where(disk, d, np.nan) for p, d in prod.items()}, h))
    return frames
