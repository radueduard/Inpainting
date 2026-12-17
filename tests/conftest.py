import pytest

from hmi_infill import prep, synthetic
from hmi_infill.ccsds122 import CodecParams
from hmi_infill.channel import GilbertElliott
from hmi_infill.geometry import DiskWCS
from hmi_infill.pipeline import simulate_sequence


@pytest.fixture(scope="session")
def pmi_frames():
    return synthetic.pmi_sequence(5, 256, seed=3)


@pytest.fixture(scope="session")
def pmi_trials(pmi_frames):
    """product -> trials of a 5-frame, 256 px sequence with losses."""
    out = {}
    for j, (p, scale) in enumerate(prep.PRODUCT_SCALE.items()):
        q = [prep.to_int(f[p], scale=scale, content=p) for f, _ in pmi_frames]
        ts = simulate_sequence([a for a, _, _ in q], codec=CodecParams(32), seed=j, max_packet_len=142,
                               channel=GilbertElliott.from_mean(0.04, 5), valid=[v for _, v, _ in q],
                               extra_meta={"prep": q[0][2].to_dict(), "product": p,
                                           "period": 18000.0 if p == "bazi" else None})
        for t, (_, h) in zip(ts, pmi_frames):
            t.meta["wcs"] = DiskWCS.from_header(h).to_dict()
        assert any(t.meta["blocks_lost"] for t in ts)
        out[p] = ts
    return out
