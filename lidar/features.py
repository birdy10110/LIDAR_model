"""Vectorised geometric feature extraction via KNN covariance."""
import numpy as np
from scipy.spatial import KDTree
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import KNN_K


def extract_features(points: np.ndarray, intensity: np.ndarray) -> np.ndarray:
    """
    Compute 8 geometric + radiometric features per point.

    Features (columns):
      0  Z              — height above seabed
      1  Intensity      — LiDAR return intensity
      2  Roughness      — std dev of Z in KNN
      3  Planarity      — (λ2 − λ3) / λ1   (flat surface → high)
      4  Linearity      — (λ1 − λ2) / λ1   (linear feature → high)
      5  Sphericity     — λ3 / λ1           (isotropic cluster → high)
      6  Verticality    — 1 − |nz|          (0 = flat, 1 = vertical)
      7  Density        — 1 / dist-to-Kth-neighbour  (normalised)

    Returns (N, 8) float32.
    """
    N   = len(points)
    xyz = points[:, :3].astype(np.float64)

    tree = KDTree(xyz)
    # k+1 neighbours; index 0 is the point itself (distance ≈ 0)
    dists, idxs = tree.query(xyz, k=KNN_K + 1)
    kth_dist  = dists[:, -1]                    # distance to K-th neighbour
    idxs      = idxs[:, 1:]                     # (N, K) — exclude self

    # ── Gather neighbour XYZ ─────────────────────────────────────────────────
    nb_xyz   = xyz[idxs]                         # (N, K, 3)
    centered = nb_xyz - nb_xyz.mean(axis=1, keepdims=True)   # (N, K, 3)

    # ── Vectorised covariance (N, 3, 3) ──────────────────────────────────────
    cov = np.einsum('nki,nkj->nij', centered, centered) / max(KNN_K - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)   # ascending eigenvalues
    # eigh returns columns as eigenvectors → eigenvectors[:, :, i] is the i-th
    l3 = eigenvalues[:, 0]    # smallest
    l2 = eigenvalues[:, 1]
    l1 = eigenvalues[:, 2]    # largest
    l1_safe = np.where(l1 < 1e-12, 1e-12, l1)

    planarity  = np.clip((l2 - l3) / l1_safe, 0.0, 1.0)
    linearity  = np.clip((l1 - l2) / l1_safe, 0.0, 1.0)
    sphericity = np.clip(l3 / l1_safe, 0.0, 1.0)

    # Surface normal = eigenvector of smallest eigenvalue → shape (N, 3)
    normal      = eigenvectors[:, :, 0]
    verticality = np.clip(1.0 - np.abs(normal[:, 2]), 0.0, 1.0)

    roughness   = nb_xyz[:, :, 2].std(axis=1)

    # Density: normalised inverse K-th-neighbour distance
    density_raw = 1.0 / (kth_dist + 1e-6)
    d_max       = density_raw.max()
    density     = density_raw / (d_max if d_max > 0 else 1.0)

    features = np.column_stack([
        xyz[:, 2],          # Z
        intensity,
        roughness,
        planarity,
        linearity,
        sphericity,
        verticality,
        density,
    ]).astype(np.float32)

    return features
