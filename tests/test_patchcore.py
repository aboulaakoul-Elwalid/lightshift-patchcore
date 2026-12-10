import math

import torch

from lightshift.patchcore import greedy_coreset, image_scores


def _unit(angles_deg):
    a = torch.deg2rad(torch.tensor(angles_deg, dtype=torch.float32))
    return torch.stack([torch.cos(a), torch.sin(a)], dim=1)


def test_worked_example_scores_match_report():
    bank = _unit([0.0, 90.0, 180.0])
    raw = _unit([10.0, 80.0, 135.0]).unsqueeze(0)  # (1 image, 3 patches, 2 dims)
    s = image_scores(raw, bank)[0]
    assert math.isclose(s, 2 - 2 * math.cos(math.radians(45)), rel_tol=1e-5)  # 0.5858


def test_scale_invariance_of_l2_normalisation():
    bank = _unit([0.0, 90.0])
    raw = _unit([20.0, 70.0]).unsqueeze(0)
    assert math.isclose(image_scores(raw, bank)[0], image_scores(raw * 7.0, bank)[0], rel_tol=1e-5)


def test_greedy_coreset_covers_both_clusters():
    pts = torch.tensor([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    c = greedy_coreset(pts, frac=0.5, seed=0, proj_dim=1)
    assert c.shape[0] == 3
    radius = torch.cdist(pts, c).min(dim=1).values.max()
    assert radius <= 2.0 + 1e-5  # random-start greedy still covers both clusters within 2


def test_coreset_returns_all_when_frac_one():
    pts = torch.randn(20, 5)
    assert greedy_coreset(pts, 1.0).shape == pts.shape


def test_padim_scores_shifted_features_higher():
    import torch

    from lightshift.padim import PaDiM

    torch.manual_seed(0)
    x = torch.randn(40, 16, 64)
    m = PaDiM(d=20).fit(x)
    assert m.scores(x[:5] + 3).min() > 3 * m.scores(x[:5]).max()


def test_health_and_metrics_endpoints():
    import sys
    from pathlib import Path

    from fastapi.testclient import TestClient

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    import main  # noqa: E402

    c = TestClient(main.app)
    h = c.get("/health").json()
    assert h["status"] in ("ok", "degraded") and "uptime_s" in h
    m = c.get("/metrics").json()
    assert {"calls", "latency", "sessions", "bank_patches"} <= set(m)


def test_corruptions_keep_size_and_are_deterministic():
    import numpy as np
    from PIL import Image

    from lightshift.corrupt import KINDS, corrupt

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8))
    for kind in KINDS:
        a, b = corrupt(img, kind, 3, seed=1), corrupt(img, kind, 3, seed=1)
        assert a.size == img.size and np.array_equal(np.asarray(a), np.asarray(b))
        assert not np.array_equal(np.asarray(a), np.asarray(img))


def test_aupro_separates_good_from_random_maps():
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import pixel_shift as ps

    rng = np.random.default_rng(0)
    m = np.zeros((4, 64, 64), bool)
    m[:, 20:30, 20:30] = True
    good = rng.random((4, 64, 64)) * 0.5
    good[m] += 1.0
    assert ps.aupro(good, m) > 0.9
    assert ps.aupro(rng.random((4, 64, 64)), m) < 0.3
