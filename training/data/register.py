"""Register each meme_sources original to its received decodes.

For every received PNG, find the similarity transform (plus an optional
mirror) that maps the source image onto the decode: SIFT matches with RANSAC
on a lightly denoised decode, then ECC refinement. Writes the warped source
(the reference for scoring), a validity mask and the fit quality to
``$OPEN_SSTV_DATA/derived/register/``, and a summary to ``registration.json``.

    python -m training.data.register
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from training.common import DERIVED, MEMES

OUT = DERIVED / "register"


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _sift_fit(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray | None, int]:
    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(src, None)
    k2, d2 = sift.detectAndCompute(dst, None)
    if d1 is None or d2 is None or len(k1) < 4 or len(k2) < 4:
        return None, 0
    m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < 0.8 * b.distance]
    if len(good) < 6:
        return None, len(good)
    p1 = np.float32([k1[g.queryIdx].pt for g in good])
    p2 = np.float32([k2[g.trainIdx].pt for g in good])
    M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=4.0,
                                         maxIters=5000, confidence=0.999)
    return M, 0 if inl is None else int(inl.sum())


def _ecc(src_g: np.ndarray, dst_g: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, float]:
    a = cv2.GaussianBlur(src_g, (0, 0), 1.0).astype(np.float32)
    b = cv2.GaussianBlur(dst_g, (0, 0), 1.0).astype(np.float32)
    try:
        cc, W = cv2.findTransformECC(b, a, M.astype(np.float32), cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
                                     None, 5)
        return W, float(cc)
    except cv2.error:
        return M, float("nan")


def _ncc(a: np.ndarray, b: np.ndarray, m: np.ndarray | None = None) -> float:
    x = cv2.GaussianBlur(_gray(a).astype(np.float32), (0, 0), 1.5)
    y = cv2.GaussianBlur(_gray(b).astype(np.float32), (0, 0), 1.5)
    if m is None:
        m = (_gray(a) > 0)
    if m.sum() < 100:
        return -1.0
    x, y = x[m] - x[m].mean(), y[m] - y[m].mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))


def register(src_path: Path, rx_path: Path) -> dict:
    rx = cv2.imread(str(rx_path))
    h, w = rx.shape[:2]
    rx_dn = cv2.fastNlMeansDenoisingColored(rx, None, 15, 15, 7, 21)
    rx_g = _gray(rx_dn)
    src0 = cv2.imread(str(src_path))
    best = None
    for mirror in (False, True):
        src = src0[:, ::-1].copy() if mirror else src0
        # Bring the source near decode scale; SIFT copes with the rest.
        s = min(1.0, 2.0 * w / src.shape[1])
        src_s = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        M, inl = _sift_fit(_gray(src_s), rx_g)
        if M is None:
            continue
        cand = (inl, mirror, s, src_s, M)
        if best is None or inl > best[0]:
            best = cand
    if best is None:
        return {"ok": False}
    inl, mirror, s, src_s, M = best
    # ECC maps decode coords → source coords; it is refined on the source grid.
    Minv = cv2.invertAffineTransform(M)
    W, cc = _ecc(_gray(src_s), rx_g, Minv)

    def warp(T: np.ndarray) -> np.ndarray:
        return cv2.warpAffine(src_s, T, (w, h), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT)

    # ECC can diverge without raising; keep whichever fit matches better.
    method = "ecc"
    ok_w = np.all(np.isfinite(W)) and abs(np.linalg.det(W[:, :2])) > 1e-3
    if not ok_w or _ncc(warp(W), rx_dn) < _ncc(warp(Minv), rx_dn):
        W, method = Minv.astype(np.float32), "sift"
    warped = warp(W)
    valid = cv2.warpAffine(np.full(src_s.shape[:2], 255, np.uint8), W, (w, h),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    valid = cv2.erode(valid, np.ones((3, 3), np.uint8))
    # Agreement mask: where the decode looks like the source at all (sender
    # captions, panels and dead rows drop out). Compare on smoothed luma.
    d = np.abs(cv2.GaussianBlur(_gray(warped).astype(np.float32), (0, 0), 2)
               - cv2.GaussianBlur(rx_g.astype(np.float32), (0, 0), 2))
    agree = ((d < 40) & (valid > 0)).astype(np.uint8) * 255
    agree = cv2.morphologyEx(agree, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    stem = rx_path.stem
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / f"{stem}__ref.png"), warped)
    cv2.imwrite(str(OUT / f"{stem}__mask.png"), agree)
    return {
        "ok": True, "source": str(src_path.relative_to(MEMES)), "mirror": mirror,
        "inliers": inl, "ecc": round(cc, 4), "method": method,
        "ncc": round(_ncc(warped, rx_dn, valid > 0), 4),
        "scale": float(s / np.sqrt(abs(np.linalg.det(W[:, :2])))),
        "valid_frac": round(float((valid > 0).mean()), 3),
        "agree_frac": round(float((agree > 0).mean()), 3),
    }


USABLE_NCC = 0.5


def _borrow(rx: Path, sib: Path) -> dict:
    """Reuse ``sib``'s reference for ``rx`` (the same transmission, decoded
    by the other build): shift it by the decode-to-decode translation."""
    a = cv2.fastNlMeansDenoisingColored(cv2.imread(str(rx)), None, 15, 15, 7, 21)
    b = cv2.fastNlMeansDenoisingColored(cv2.imread(str(sib)), None, 15, 15, 7, 21)
    (dx, dy), _ = cv2.phaseCorrelate(np.float32(_gray(b)), np.float32(_gray(a)))
    T = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = a.shape[:2]
    ref = cv2.warpAffine(cv2.imread(str(OUT / f"{sib.stem}__ref.png")), T, (w, h))
    mask = cv2.warpAffine(cv2.imread(str(OUT / f"{sib.stem}__mask.png"), 0), T, (w, h))
    valid = (_gray(ref) > 0)
    d = np.abs(cv2.GaussianBlur(_gray(ref).astype(np.float32), (0, 0), 2)
               - cv2.GaussianBlur(_gray(a).astype(np.float32), (0, 0), 2))
    mask = ((mask > 0) & (d < 40)).astype(np.uint8) * 255
    cv2.imwrite(str(OUT / f"{rx.stem}__ref.png"), ref)
    cv2.imwrite(str(OUT / f"{rx.stem}__mask.png"), mask)
    return {"ok": True, "method": f"borrowed:{sib.stem}", "shift": [round(dx, 2), round(dy, 2)],
            "ncc": round(_ncc(ref, a, valid), 4), "agree_frac": round(float((mask > 0).mean()), 3)}


def main() -> None:
    pairs = {e["received"]: e for e in json.loads((DERIVED / "pairs.json").read_text())}
    res = {}
    rxs = sorted(MEMES.glob("*/received/*.png"))
    for rx in rxs:
        srcs = [p for p in (rx.parent.parent / "source").iterdir()
                if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
        best = None
        for sp in srcs:
            r = register(sp, rx)
            if r.get("ok") and (best is None or r["ncc"] > best["ncc"]):
                best = r
        # Re-run the winner so its files are the ones on disk.
        if best is not None:
            best = register(MEMES / best["source"], rx)
        res[str(rx.relative_to(MEMES))] = best or {"ok": False}
    # A failed decode borrows from a good one of the same transmission (same WAV).
    for rx in rxs:
        k = str(rx.relative_to(MEMES))
        if res[k].get("ncc", -1) >= USABLE_NCC or not pairs.get(k, {}).get("wav"):
            continue
        sibs = [r for r in rxs if r != rx and pairs.get(str(r.relative_to(MEMES)), {}).get("wav")
                == pairs[k]["wav"] and res[str(r.relative_to(MEMES))].get("ncc", -1) >= USABLE_NCC
                and not res[str(r.relative_to(MEMES))].get("method", "").startswith("borrowed")]
        for sib in sibs:
            r = _borrow(rx, sib)
            if r["ncc"] > res[k].get("ncc", -1):
                res[k] = r
    for rx in rxs:
        b = res[str(rx.relative_to(MEMES))]
        b["usable"] = bool(b.get("ok") and b.get("ncc", -1) >= USABLE_NCC
                           and b.get("agree_frac", 0) >= 0.3)
        print(f"{rx.parent.parent.name:34s} {rx.stem[11:]:32s} {str(b.get('method'))[:12]:12s} "
              f"ncc={b.get('ncc')} mir={b.get('mirror')} agree={b.get('agree_frac')} "
              f"{'OK' if b['usable'] else '--'}")
    (DERIVED / "registration.json").write_text(json.dumps(res, indent=1))
    print(sum(r["usable"] for r in res.values()), "of", len(res), "usable")


if __name__ == "__main__":
    main()
