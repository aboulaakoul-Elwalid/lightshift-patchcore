import torch

from lightshift.b2 import Moments, align, image_moments, pool


def _moments(x):
    return pool([image_moments(i) for i in x])


def test_identity_when_no_shift():
    torch.manual_seed(0)
    x = torch.randn(10, 64, 8) * 2 + 1
    m = _moments(x)
    assert torch.allclose(align(x, "mean", m, m), x, atol=1e-5)
    assert torch.allclose(align(x, "meanstd", m, m), x, atol=1e-4)


def test_mean_alignment_removes_pure_offset():
    torch.manual_seed(0)
    ref = torch.randn(20, 64, 8)
    off = torch.linspace(-1, 1, 8)
    tgt = ref + off
    out = align(tgt, "mean", _moments(tgt), _moments(ref))
    assert torch.allclose(out.mean((0, 1)), ref.mean((0, 1)), atol=1e-5)


def test_meanstd_matches_reference_moments_on_affine_shift():
    torch.manual_seed(0)
    ref = torch.randn(20, 64, 8) * 1.5 + 0.3
    tgt = ref * 0.5 + 2.0  # contrast + brightness style affine drift
    out = align(tgt, "meanstd", _moments(tgt), _moments(ref))
    r, o = _moments(ref), _moments(out)
    assert torch.allclose(o.mean, r.mean, atol=1e-4)
    assert torch.allclose(o.var, r.var, rtol=1e-3, atol=1e-4)


def test_unknown_mode_and_missing_moments():
    x = torch.zeros(4, 2)
    for bad in (lambda: align(x, "nope"), lambda: align(x, "mean")):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_instance_matches_reference_moments_per_image():
    import torch

    from lightshift import b2

    torch.manual_seed(0)
    ref = b2.Moments(torch.zeros(8), torch.ones(8) * 4.0)
    x = torch.randn(3, 500, 8) * 7 + 5
    y = b2.align(x, "instance", None, ref)
    assert torch.allclose(y.mean(1), torch.zeros(3, 8), atol=1e-4)
    assert torch.allclose(y.var(1, unbiased=False), torch.full((3, 8), 4.0), rtol=1e-3)


def test_coral_recovers_reference_covariance():
    import torch

    from lightshift import b2

    torch.manual_seed(0)
    c = 6
    a = torch.randn(c, c)
    cr = a @ a.T + torch.eye(c)
    ref_x = torch.randn(20000, c) @ torch.linalg.cholesky(cr).T
    b = torch.randn(c, c) * 0.5 + torch.eye(c)
    tgt_x = ref_x @ b.T + 3.0  # a linear "lighting" change
    ref = b2.cov_moments([ref_x], shrink=0.0)
    tgt = b2.cov_moments([tgt_x], shrink=0.0)
    out = b2.align(tgt_x, "coral", tgt, ref)
    got = torch.cov(out.T.double())
    assert torch.allclose(got, ref.cov, rtol=0.05, atol=0.15)
    assert torch.allclose(out.mean(0), ref.mean, atol=0.05)
