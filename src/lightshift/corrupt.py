"""Non-photometric corruptions for QR6 "limits" (sujet 3, QR6): blur, perspective, rotation.

Severity levels 2, 3, 4 map to fixed parameters (registered here, not tuned). Deterministic given the seed.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

KINDS = ("blur", "perspective", "rotation")
BLUR_SIGMA = {1: 1.0, 2: 2.0, 3: 4.0, 4: 6.0, 5: 9.0}  # pixels for a 1000-px side (scaled with the image size)
PERSPECTIVE = {1: 0.01, 2: 0.02, 3: 0.04, 4: 0.06, 5: 0.09}  # corner jitter as a fraction of the side
ROTATION = {1: 2.0, 2: 5.0, 3: 10.0, 4: 20.0, 5: 30.0}  # degrees


def corrupt(img: Image.Image, kind: str, severity: int, seed: int = 0) -> Image.Image:
    img = img.convert("RGB")
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(BLUR_SIGMA[severity] * max(img.size) / 1000.0))
    rng = np.random.default_rng(seed)
    w, h = img.size
    if kind == "rotation":
        a = ROTATION[severity] * float(rng.choice([-1.0, 1.0]))
        return img.rotate(a, resample=Image.BILINEAR, fillcolor=tuple(int(x) for x in np.median(np.asarray(img).reshape(-1, 3), 0)))
    if kind == "perspective":
        j = PERSPECTIVE[severity]
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [(x + rng.uniform(-j, j) * w, y + rng.uniform(-j, j) * h) for x, y in src]
        # PIL maps output -> input; solve the 8 homography coefficients from dst -> src
        A, b = [], []
        for (xd, yd), (xs, ys) in zip(dst, src):
            A += [[xd, yd, 1, 0, 0, 0, -xs * xd, -xs * yd], [0, 0, 0, xd, yd, 1, -ys * xd, -ys * yd]]
            b += [xs, ys]
        coef = np.linalg.solve(np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64))
        return img.transform((w, h), Image.PERSPECTIVE, coef.tolist(), Image.BILINEAR,
                             fillcolor=tuple(int(x) for x in np.median(np.asarray(img).reshape(-1, 3), 0)))
    raise ValueError(f"unknown corruption {kind!r}")
