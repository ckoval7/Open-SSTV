# SPDX-License-Identifier: GPL-3.0-or-later
"""Find where a decoded picture probably holds text.

Lettering in SSTV pictures is mostly vertical strokes: each stroke edge is a
strong horizontal gradient that repeats on the rows above and below it, and
a word packs many such edges close together. Noise makes strong gradients
too, but they don't line up vertically from one line to the next, because
every line carries independent noise.

``text_map`` returns a soft map in [0, 1]: the density of strong, vertically
persistent gradient edges in a word-sized window, mapped through a ramp.
It runs on the unclipped, still-noisy luma plane, before denoising.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: A gradient counts as a stroke edge above this many noise sigmas.
EDGE_Z = 3.0
#: Window (rows, cols) the edge density is measured over.
WINDOW = (9, 15)
#: Edge density that starts and saturates the map.
DENSITY_LO, DENSITY_HI = 0.06, 0.18


def residual_sigma(plane: NDArray) -> NDArray:
    """Per-row noise from the residual after a 3×3 median, which keeps edges."""
    r = plane - ndimage.median_filter(plane, size=3, mode="nearest")
    return 1.4826 * np.median(np.abs(r), axis=1) / 0.67 + 1.0


def text_map(luma: NDArray, noise_sigma: float | NDArray | None = None) -> NDArray:
    """Soft text mask for a ``(rows, cols)`` luma plane in byte units.

    ``noise_sigma`` is the per-pixel noise level of the plane (a scalar, or
    one value per row); by default it comes from ``residual_sigma``.
    """
    rows, cols = luma.shape
    if rows < 3 or cols < 3:
        return np.zeros_like(luma, dtype=np.float64)
    sm = ndimage.gaussian_filter(luma, (0.0, 0.7))
    gx = np.abs(np.diff(sm, axis=1, append=sm[:, -1:]))
    if noise_sigma is None:
        noise_sigma = residual_sigma(luma)
    sig = np.asarray(noise_sigma, np.float64)
    sig = sig[:, None] if sig.ndim == 1 else sig
    # The smoothed difference of two noisy pixels has about 0.8 σ·√2 spread.
    strong = gx > EDGE_Z * 0.8 * np.sqrt(2.0) * np.maximum(sig, 1e-3)
    # Persistent: also strong within a pixel on the row above or below.
    near = ndimage.maximum_filter(strong, size=(1, 3))
    up = np.zeros_like(near)
    dn = np.zeros_like(near)
    up[1:] = near[:-1]
    dn[:-1] = near[1:]
    edges = strong & (up | dn)
    dens = ndimage.uniform_filter(edges.astype(np.float64), size=WINDOW, mode="nearest")
    m = np.clip((dens - DENSITY_LO) / (DENSITY_HI - DENSITY_LO), 0.0, 1.0)
    return ndimage.maximum_filter(m, size=(3, 5))


__all__ = ["text_map"]
