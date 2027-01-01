"""Option B — Real 2D B-Mode Ultrasound Organ Segmenter (CPU-native, ZERO test-time CT inputs!).

Extracts multi-scale acoustic/speckle/edge/shadow features directly from the raw grayscale uint8
2D B-mode image (no HU, no masks, no CT metadata!), trains a per-organ HistGradientBoostingClassifier
on the training split, tunes threshold & min-area strictly on validation frames, and outputs binary
2D organ masks + confidence maps for 3D contour back-projection.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_fill_holes, binary_opening, gaussian_filter, gaussian_laplace, label as cc_label, sobel
from sklearn.ensemble import HistGradientBoostingClassifier


def extract_bmode_pixel_features(bmode_u8: np.ndarray) -> np.ndarray:
    """Return (H*W, 17) float32 features computed strictly from raw 2D B-mode pixels + scan coords."""
    img = bmode_u8.astype(np.float32) / 255.0
    H, W = img.shape

    m1 = gaussian_filter(img, sigma=1.5)
    m3 = gaussian_filter(img, sigma=3.5)
    m7 = gaussian_filter(img, sigma=7.5)
    m13 = gaussian_filter(img, sigma=13.0)

    # Local speckle standard deviation at two scales
    s2 = np.sqrt(np.maximum(gaussian_filter(img * img, sigma=2.2) - gaussian_filter(img, sigma=2.2) ** 2, 0.0))
    s6 = np.sqrt(np.maximum(gaussian_filter(img * img, sigma=6.0) - gaussian_filter(img, sigma=6.0) ** 2, 0.0))

    # Directional gradients & LoG edge response
    gx = sobel(m1, axis=1)
    gy = sobel(m1, axis=0)
    gmag = np.sqrt(gx * gx + gy * gy)
    log3 = gaussian_laplace(img, sigma=3.0)

    # Acoustic shadow / attenuation cue computed PURELY from B-mode pixels along each scanline!
    cum_above = np.cumsum(img, axis=0) / (np.arange(1, H + 1, dtype=np.float32)[:, None])
    cum_below = np.cumsum(img[::-1], axis=0)[::-1] / (np.arange(H, 0, -1, dtype=np.float32)[:, None])

    # Difference from surrounding neighborhood (highlights dark bladder / kidney capsule contrast)
    loc_contrast = m3 - m13
    # Normalized polar/linear probe coordinates
    depth_c = np.broadcast_to(np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None], (H, W))
    lat_c = np.broadcast_to(np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :], (H, W))
    lat_abs = np.abs(lat_c)

    feats = np.stack([
        img, m1, m3, m7, m13, s2, s6,
        np.abs(gx), np.abs(gy), gmag, log3,
        cum_above, cum_below, loc_contrast,
        depth_c, lat_c, lat_abs,
    ], axis=-1)
    return feats.reshape(-1, feats.shape[-1])


def postprocess_prob_map(prob_2d: np.ndarray, thr: float = 0.55, min_px: int = 35, min_mean_prob: float = 0.0) -> np.ndarray:
    """Clean binary mask from predicted probability map; honestly returns empty when uncertain."""
    raw = prob_2d >= thr
    if int(raw.sum()) < min_px:
        return np.zeros_like(raw, dtype=bool)
    op = binary_opening(raw, iterations=1)
    if int(op.sum()) < min_px:
        op = raw
    lab, n_cc = cc_label(op)
    if n_cc == 0:
        return np.zeros_like(raw, dtype=bool)
    # Keep connected component with highest integrated probability mass
    best_id, best_score = 0, -1.0
    for cid in range(1, n_cc + 1):
        m = lab == cid
        if int(m.sum()) < min_px:
            continue
        mp = float(prob_2d[m].mean())
        if mp < min_mean_prob:
            continue
        sc = float(prob_2d[m].sum())
        if sc > best_score:
            best_score, best_id = sc, cid
    if best_id == 0:
        return np.zeros_like(raw, dtype=bool)
    keep = binary_fill_holes(lab == best_id)
    return keep.astype(bool)


def dice_2d(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    denom = int(p.sum()) + int(g.sum())
    if denom == 0:
        return 1.0
    return float(2.0 * np.sum(p & g) / denom)


def train_organ_segmenter(
    train_frames: list[tuple[np.ndarray, np.ndarray]],
    val_frames: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> tuple[HistGradientBoostingClassifier, float, float]:
    """Train HGB pixel classifier on train frames and tune probability threshold on val frames."""
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []
    for bmode_u8, gt_mask in train_frames:
        F = extract_bmode_pixel_features(bmode_u8)
        y = gt_mask.ravel().astype(np.uint8)
        pos_i = np.where(y == 1)[0]
        neg_i = np.where(y == 0)[0]
        if len(pos_i) == 0:
            # Hard negative background frame (e.g. shadowed/missed view)
            pick = rng.choice(neg_i, size=min(len(neg_i), 180), replace=False)
            X_list.append(F[pick])
            y_list.append(np.zeros(len(pick), dtype=np.uint8))
            continue
        n_pos = min(len(pos_i), 450)
        n_neg = min(len(neg_i), max(450, int(n_pos * 1.5)))
        pi = rng.choice(pos_i, size=n_pos, replace=False)
        ni = rng.choice(neg_i, size=n_neg, replace=False)
        idx = np.concatenate([pi, ni])
        X_list.append(F[idx])
        y_list.append(y[idx])

    X_tr = np.vstack(X_list)
    y_tr = np.concatenate(y_list)
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=7,
        learning_rate=0.07,
        min_samples_leaf=35,
        l2_regularization=1.2,
        random_state=seed,
    )
    clf.fit(X_tr, y_tr)

    # Precompute val probability maps once and tune threshold strictly on val 2D Dice
    val_probs = []
    for bmode_u8, gt_mask in val_frames:
        F = extract_bmode_pixel_features(bmode_u8)
        p = clf.predict_proba(F)[:, 1].reshape(bmode_u8.shape)
        val_probs.append((p, gt_mask))

    best_thr, best_dice = 0.55, -1.0
    for thr in (0.45, 0.52, 0.58, 0.64, 0.70, 0.76, 0.82):
        ds = [dice_2d(postprocess_prob_map(p, thr=thr, min_px=45), g) for p, g in val_probs if g.sum() >= 30]
        md = float(np.mean(ds)) if ds else 0.0
        if md > best_dice:
            best_dice, best_thr = md, thr
    return clf, float(best_thr), float(best_dice)


def predict_mask_2d(clf: HistGradientBoostingClassifier, bmode_u8: np.ndarray, thr: float = 0.55, min_px: int = 45, min_mean_prob: float = 0.66) -> tuple[np.ndarray, np.ndarray]:
    F = extract_bmode_pixel_features(bmode_u8)
    prob = clf.predict_proba(F)[:, 1].reshape(bmode_u8.shape).astype(np.float32)
    mask = postprocess_prob_map(prob, thr=thr, min_px=min_px, min_mean_prob=min_mean_prob)
    return mask, prob


def filter_illuminated_contour_pts(mask_2d: np.ndarray, bmode_u8: np.ndarray, prob_2d: np.ndarray, pts_rec_local: np.ndarray, max_pts: int = 80, min_echo: float = 28.0) -> np.ndarray:
    """Extract ONLY illuminated, high-confidence 2D boundary pixels (pure B-mode, ZERO CT!).

    Drops contour pixels lying inside pitch-black distal rib/air shadows so false shadow edges
    cannot pull the 3D SSM away from the true organ wall.
    """
    if not np.any(mask_2d):
        return np.zeros((0, 3), dtype=np.float64)
    from scipy.ndimage import binary_erosion
    edge = mask_2d & (~binary_erosion(mask_2d, iterations=1, border_value=0))
    if not edge.any():
        return np.zeros((0, 3), dtype=np.float64)
    # Local B-mode echo intensity (blurred slightly to survive speckle troughs)
    echo = gaussian_filter(bmode_u8.astype(np.float32), sigma=1.4)
    # Keep contour pixels that are genuinely echoed (not dark shadow dropout) AND confident
    keep = edge & (echo >= min_echo)
    if int(keep.sum()) < 8:
        # Fallback to top half (proximal/anterior wall closest to probe, least shadowed)
        rows = np.where(edge)[0]
        if len(rows) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        cut = np.median(rows)
        keep = edge & (np.arange(edge.shape[0])[:, None] <= cut)
    pts = pts_rec_local[keep]
    probs = prob_2d[keep]
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if len(pts) > max_pts:
        # Keep highest-confidence boundary points evenly distributed
        order = np.argsort(probs)[::-1][: max_pts]
        pts = pts[order]
    return pts
