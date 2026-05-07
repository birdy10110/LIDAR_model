"""Archaeological analysis of the classified point cloud."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


def analyse(points: np.ndarray, pred_labels: np.ndarray,
            true_labels: np.ndarray, intensity: np.ndarray) -> dict:
    """
    Returns a dict with per-class statistics, estimated ship dimensions,
    sediment volume, and a simple preservation index.
    """
    results: dict = {}
    N = len(points)

    # ── Per-class point statistics ────────────────────────────────────────────
    per_class: dict = {}
    for cls_id, cls_name in CLASS_NAMES.items():
        mask = pred_labels == cls_id
        n    = int(mask.sum())
        pts  = points[mask]
        per_class[cls_name] = {
            "count":          n,
            "pct":            round(n / N * 100, 2),
            "z_mean_m":       round(float(pts[:, 2].mean()), 3) if n else 0.0,
            "z_max_m":        round(float(pts[:, 2].max()),  3) if n else 0.0,
            "intensity_mean": round(float(intensity[mask].mean()), 3) if n else 0.0,
        }
    results["per_class"] = per_class

    # ── Ship dimension estimate from hull classification ───────────────────────
    hull_mask = pred_labels == CLS_HULL
    hull_pts  = points[hull_mask]
    if len(hull_pts) > 200:
        results["hull_dimensions"] = _estimate_dimensions(hull_pts)

    # ── Sediment volume (convex hull approximation) ───────────────────────────
    sed_mask = pred_labels == CLS_SEDIMENT
    sed_pts  = points[sed_mask]
    if len(sed_pts) > 50:
        results["sediment_volume_m3"] = _convex_volume(sed_pts)

    # ── Cargo extent ─────────────────────────────────────────────────────────
    cargo_mask = pred_labels == CLS_CARGO
    if cargo_mask.sum() > 20:
        cp = points[cargo_mask]
        results["cargo_spread_m"] = {
            "length": round(float(cp[:, 0].max() - cp[:, 0].min()), 2),
            "width":  round(float(cp[:, 1].max() - cp[:, 1].min()), 2),
        }

    # ── Preservation index (0–100) ────────────────────────────────────────────
    # Fraction of hull vs expected based on original scene size
    expected_hull_frac = N_HULL / (N_SEAFLOOR + N_HULL + N_CARGO + N_CORAL + N_SEDIMENT + N_ARTIFACTS)
    actual_hull_frac   = hull_mask.mean()
    results["preservation_index"] = round(
        min(100.0, (actual_hull_frac / expected_hull_frac) * 100.0), 1
    )

    return results


def _estimate_dimensions(hull_pts: np.ndarray) -> dict:
    """PCA-based ship dimension estimate from predicted hull points."""
    centred = hull_pts - hull_pts.mean(axis=0)
    cov     = np.cov(centred.T)
    _, eigvecs = np.linalg.eigh(cov)    # ascending
    main_axis  = eigvecs[:, 2]           # principal axis → ship long axis

    proj_main  = centred @ main_axis
    length     = float(proj_main.max() - proj_main.min())

    perp = np.array([-main_axis[1], main_axis[0], 0.0])
    perp /= (np.linalg.norm(perp) + 1e-10)
    proj_perp = centred @ perp
    width     = float(proj_perp.max() - proj_perp.min())

    height = float(hull_pts[:, 2].max() - hull_pts[:, 2].min())

    return {
        "length_m": round(length, 2),
        "width_m":  round(width, 2),
        "height_m": round(height, 2),
    }


def _convex_volume(pts: np.ndarray) -> float:
    from scipy.spatial import ConvexHull, QhullError
    try:
        return round(float(ConvexHull(pts).volume), 2)
    except (QhullError, Exception):
        return 0.0
