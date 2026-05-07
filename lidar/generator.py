"""Synthetic underwater shipwreck point cloud generator.

Scene: Mediterranean merchant galley resting at ~18.5 m depth.
Three cargo hold clusters (amphorae), two iron anchors at the bow,
coral/biofouling on exposed hull timber, sediment fill amidships,
catenary anchor chains on the seabed, and decayed timber zones.

v2: significantly denser point cloud, richer geometry per class.
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


# ─────────────────────────────────────────────────────────────────────────────
#  Coordinate transform: local ship frame → world scene
# ─────────────────────────────────────────────────────────────────────────────

def _to_world(pts_local: np.ndarray) -> np.ndarray:
    """
    Local frame  (x = keel axis, y = beam port→starboard, z = height)
      → lateral tilt around keel
      → heading rotation in XY
      → translate to scene centre
    """
    p = pts_local.astype(float)

    # 1. Lateral tilt (ship listed to starboard)
    tr = np.radians(SHIP_TILT_DEG)
    ct, st = np.cos(tr), np.sin(tr)
    y2 =  p[:, 1] * ct - p[:, 2] * st
    z2 =  p[:, 1] * st + p[:, 2] * ct
    p[:, 1], p[:, 2] = y2, z2

    # Lift so the lowest hull point rests on the seabed (z ≥ 0)
    zmin = p[:, 2].min()
    if zmin < 0.02:
        p[:, 2] += (0.02 - zmin)

    # 2. Heading rotation in XY plane
    hr = np.radians(SHIP_ANGLE_DEG)
    ch, sh = np.cos(hr), np.sin(hr)
    x3 = p[:, 0] * ch - p[:, 1] * sh
    y3 = p[:, 0] * sh + p[:, 1] * ch
    p[:, 0], p[:, 1] = x3, y3

    # 3. Translate to scene position
    p[:, 0] += SHIP_CX
    p[:, 1] += SHIP_CY
    return p


def _to_local(pts_world: np.ndarray) -> np.ndarray:
    """Inverse of _to_world (ignores tilt — good enough for XY proximity tests)."""
    p = pts_world.astype(float).copy()
    p[:, 0] -= SHIP_CX
    p[:, 1] -= SHIP_CY
    hr = np.radians(SHIP_ANGLE_DEG)
    ch, sh = np.cos(hr), np.sin(hr)
    x_l =  p[:, 0] * ch + p[:, 1] * sh
    y_l = -p[:, 0] * sh + p[:, 1] * ch
    p[:, 0], p[:, 1] = x_l, y_l
    return p


# ─────────────────────────────────────────────────────────────────────────────
#  Width / height profiles along the keel (normalised s ∈ [0, 1])
# ─────────────────────────────────────────────────────────────────────────────

def _hw(s: np.ndarray) -> np.ndarray:
    """Hull half-width at normalised position s — narrow at bow & stern."""
    return (SHIP_WIDTH / 2) * np.sin(np.pi * s) ** 0.55


def _hh(s: np.ndarray) -> np.ndarray:
    """Hull max height at normalised position s."""
    return SHIP_HEIGHT * (0.25 + 0.75 * np.sin(np.pi * s) ** 0.45)


# ─────────────────────────────────────────────────────────────────────────────
#  Per-class generators
# ─────────────────────────────────────────────────────────────────────────────

def _seafloor(rng: np.random.Generator):
    x = rng.uniform(0, SCENE_W, N_SEAFLOOR)
    y = rng.uniform(0, SCENE_H, N_SEAFLOOR)

    # Multi-scale rippled seabed (two dominant ripple directions)
    z = (
        0.22 * np.sin(x / 4.5) * np.cos(y / 3.8)
        + 0.12 * np.sin(x / 9.0 + 0.7) * np.sin(y / 7.0 + 1.3)
        + 0.06 * np.sin(x / 2.1 + 1.1) * np.cos(y / 1.9 + 0.4)   # fine-scale
        + 0.03 * np.cos(x / 1.3 + 0.9) * np.sin(y / 1.5 + 2.1)   # micro-ripple
        + rng.normal(0, 0.03, N_SEAFLOOR)
    )

    # Scour depression around hull footprint — centuries of current flow
    hr = np.radians(SHIP_ANGLE_DEG)
    dx, dy = x - SHIP_CX, y - SHIP_CY
    x_loc =  dx * np.cos(hr) + dy * np.sin(hr)
    y_loc = -dx * np.sin(hr) + dy * np.cos(hr)
    scour = 0.18 * np.exp(
        -(x_loc ** 2 / (2 * (SHIP_LENGTH * 0.42) ** 2)
          + y_loc ** 2 / (2 * (SHIP_WIDTH * 0.65) ** 2))
    )
    z -= scour

    # Sediment mound on the upstream (bow) side — current shadow deposit
    bow_pile = 0.10 * np.exp(
        -((x_loc + SHIP_LENGTH * 0.65) ** 2 / (2 * 4.0 ** 2)
          + y_loc ** 2 / (2 * 2.2 ** 2))
    )
    z += bow_pile

    intensity = rng.uniform(0.14, 0.48, N_SEAFLOOR)
    # Slightly higher intensity near scour (coarser lag sediment exposed)
    intensity += 0.08 * scour / 0.18
    intensity = np.clip(intensity, 0.0, 1.0)

    return np.column_stack([x, y, z]), intensity


def _hull(rng: np.random.Generator):
    half_l = SHIP_LENGTH / 2
    parts = []

    # ── Keel / keelson (most durable element) ────────────────────────────────
    n_keel = int(SHIP_LENGTH / 0.08)   # denser sampling
    kx = np.linspace(-half_l, half_l, n_keel)
    # Slight hogging — middle droops from rot and burial
    kz = 0.09 * np.sin(np.pi * (kx + half_l) / SHIP_LENGTH)
    keel = np.column_stack([kx, np.zeros(n_keel), kz])
    keel += rng.normal(0, 0.02, keel.shape)
    parts.append(keel)

    # ── Bilge keelson (longitudinal stringer along bottom) ───────────────────
    for y_off in (-0.35, 0.35):
        bilge = np.column_stack([kx, np.full(n_keel, y_off), kz * 0.9])
        bilge += rng.normal(0, 0.025, bilge.shape)
        parts.append(bilge)

    # ── Stempost (bow vertical timber) ───────────────────────────────────────
    stem_z = np.linspace(0.0, 1.8, 22)
    stem = np.column_stack([
        np.full(22, -half_l) + stem_z * 0.18,   # slight forward rake
        np.zeros(22),
        stem_z,
    ])
    stem += rng.normal(0, 0.03, stem.shape)
    parts.append(stem)

    # ── Sternpost ─────────────────────────────────────────────────────────────
    stern_z = np.linspace(0.0, 1.4, 18)
    sternpost = np.column_stack([
        np.full(18, half_l) - stern_z * 0.12,
        np.zeros(18),
        stern_z,
    ])
    sternpost += rng.normal(0, 0.03, sternpost.shape)
    parts.append(sternpost)

    # ── Mast step (dense timber block amidships) ──────────────────────────────
    n_mast = 80
    mx = rng.uniform(-1.5, 1.5, n_mast)
    my = rng.uniform(-0.4, 0.4, n_mast)
    mz = rng.uniform(0.0, 0.35, n_mast)
    parts.append(np.column_stack([mx, my, mz]))

    # ── Ribs (transverse frames) — denser than before ─────────────────────────
    rib_xs = np.linspace(-half_l + 1.2, half_l - 1.2, 24)  # was 18
    for rx in rib_xs:
        if rng.random() < 0.16:   # ~16 % missing
            continue
        s = (rx + half_l) / SHIP_LENGTH
        hw = _hw(np.array([s]))[0]
        hh = _hh(np.array([s]))[0]
        max_theta = rng.uniform(0.55, 1.0) * (np.pi / 2)
        theta = np.linspace(-max_theta, max_theta, 40)   # was 28
        ry = hw * np.sin(theta)
        kz_here = np.interp(rx, kx, kz)
        rz = kz_here + hh * (1 - np.cos(theta)) * 0.48
        rib = np.column_stack([np.full(40, rx), ry, rz])
        rib += rng.normal(0, 0.04, rib.shape)
        parts.append(rib)

    # ── Deck beams (transverse at top of ribs — partially collapsed) ──────────
    beam_xs = np.linspace(-half_l + 2.5, half_l - 2.5, 10)
    for bx in beam_xs:
        if rng.random() < 0.50:   # half the deck beams have fallen
            continue
        s = (bx + half_l) / SHIP_LENGTH
        hw = _hw(np.array([s]))[0] * 0.90
        hh = _hh(np.array([s]))[0]
        kz_here = np.interp(bx, kx, kz)
        by = np.linspace(-hw, hw, 16)
        bz = np.full(16, kz_here + hh * 0.85) + rng.normal(0, 0.06, 16)
        parts.append(np.column_stack([np.full(16, bx), by, bz]))

    # ── Hull planking (outer surface) ─────────────────────────────────────────
    n_plank = max(N_HULL // 2, N_HULL - sum(len(p) for p in parts))
    n_plank = max(n_plank, 3000)
    px = rng.uniform(-half_l * 0.95, half_l * 0.95, n_plank)
    s_p = (px + half_l) / SHIP_LENGTH
    hw_p = _hw(s_p)
    hh_p = _hh(s_p)
    theta_p = rng.uniform(-np.pi / 2, np.pi / 2, n_plank)
    # Upper planks decay faster; bias survival toward lower hull
    theta_norm = np.abs(theta_p) / (np.pi / 2)
    survive = rng.random(n_plank) < (0.90 - 0.55 * theta_norm)
    px, s_p, hw_p, hh_p, theta_p = (
        px[survive], s_p[survive], hw_p[survive], hh_p[survive], theta_p[survive]
    )
    py = hw_p * np.sin(theta_p)
    kz_interp = np.interp(px, kx, kz)
    pz = kz_interp + hh_p * (1 - np.cos(theta_p)) * 0.48
    planks = np.column_stack([px, py, pz])
    planks += rng.normal(0, 0.06, planks.shape)
    parts.append(planks)

    hull_local = np.vstack(parts)
    hull_world = _to_world(hull_local)
    hull_world[:, 2] = np.maximum(hull_world[:, 2], 0.0)

    # Intensity varies: lower hull (sheltered) retains more wood → higher return
    theta_all = np.arctan2(
        np.abs(hull_local[:len(hull_world), 1]),
        np.maximum(hull_local[:len(hull_world), 2], 0.01),
    )
    theta_all = np.clip(theta_all / (np.pi / 2), 0.0, 1.0)
    intensity = rng.uniform(0.30, 0.60, len(hull_world)) - 0.12 * theta_all
    intensity = np.clip(intensity, 0.20, 0.70)
    return hull_world, intensity


def _cargo(rng: np.random.Generator):
    """Four amphora clusters with prolate-spheroid vessel geometry."""
    parts = []
    # (local_x, local_y, count, spread_x, spread_y)
    configs = [
        (-6.0,  0.3, 2000, 2.2, 1.0),   # main forward hold
        ( 3.5, -0.2, 1800, 2.0, 0.9),   # aft hold
        ( 7.8,  2.6, 1600, 2.6, 1.2),   # spilled through broken port hull
        (-2.0,  1.5,  600, 1.2, 0.6),   # small mid-ship cache
    ]
    for cx_l, cy_l, n, sx, sy in configs:
        n_amps = max(n // 20, 1)
        n_per = n // n_amps
        amp_x = rng.uniform(cx_l - sx, cx_l + sx, n_amps)
        amp_y = rng.uniform(cy_l - sy, cy_l + sy, n_amps)
        amp_z_base = rng.uniform(0.04, 0.55, n_amps)
        for i in range(n_amps):
            # Prolate spheroid: amphora body (rx=ry=0.13, rz=0.38 m)
            theta = rng.uniform(0, np.pi, n_per)
            phi   = rng.uniform(0, 2 * np.pi, n_per)
            tilt  = rng.uniform(-0.5, 0.5)   # each jar tilts differently
            ex = amp_x[i] + 0.13 * np.sin(theta) * np.cos(phi)
            ey = amp_y[i] + 0.13 * np.sin(theta) * np.sin(phi) + tilt * 0.05
            ez = amp_z_base[i] + 0.38 * np.cos(theta) + 0.19  # centre at mid-body
            ez = np.maximum(ez, 0.0)
            # Neck of amphora (upper 15 % of points concentrate near top)
            neck_mask = rng.random(n_per) < 0.12
            ez[neck_mask] = amp_z_base[i] + 0.52 + rng.normal(0, 0.03, neck_mask.sum())
            ex[neck_mask] += rng.normal(0, 0.025, neck_mask.sum())
            ey[neck_mask] += rng.normal(0, 0.025, neck_mask.sum())
            parts.append(np.column_stack([ex, ey, ez]))

    cargo_local = np.vstack(parts)
    cargo_world = _to_world(cargo_local)
    intensity = rng.uniform(0.40, 0.78, len(cargo_world))
    return cargo_world, intensity


def _coral(rng: np.random.Generator, hull_pts: np.ndarray):
    """Coral / biofouling growing outward from exposed hull surfaces."""
    n = N_CORAL
    idx  = rng.integers(0, len(hull_pts), n)
    base = hull_pts[idx].copy()
    # Multi-layer growth: thin encrusting layer + protruding fingers
    offset = rng.normal(0, 0.07, (n, 3))
    # 30 % of points are tall coral fingers
    finger = rng.random(n) < 0.30
    offset[finger, 2] += rng.uniform(0.10, 0.35, finger.sum())
    offset[:, 2] = np.abs(offset[:, 2]) + 0.02
    coral_pts = base + offset
    coral_pts[:, 2] = np.maximum(coral_pts[:, 2], 0.02)
    # Coral is highly reflective (limestone skeleton)
    intensity = rng.uniform(0.60, 0.98, n)
    return coral_pts, intensity


def _sediment(rng: np.random.Generator):
    """Sediment mounds inside hull + thin veneer over outer structure."""
    parts = []
    # Internal mounds (3-layer stratification)
    mounds = [
        ( 0.0,  0.0, 3.0, 0.85, 1800),   # large central fill
        (-4.5,  0.5, 1.6, 0.52,  900),   # forward fill
        ( 5.2, -0.4, 1.9, 0.58,  600),   # aft fill
        ( 1.5,  1.0, 1.0, 0.30,  400),   # starboard pocket
        (-2.0, -0.8, 0.8, 0.22,  300),   # port pocket
    ]
    for cx_l, cy_l, r, h, n in mounds:
        x = rng.normal(cx_l, r * 0.42, n)
        y = rng.normal(cy_l, r * 0.28, n)
        r2 = (x - cx_l) ** 2 + (y - cy_l) ** 2
        # Stratified layers: add a slight second peak (turbidite layer)
        z  = h * np.exp(-r2 / (2 * (r * 0.40) ** 2))
        z += 0.12 * h * np.exp(-r2 / (2 * (r * 0.25) ** 2))
        z += rng.normal(0, 0.03, n)
        z  = np.maximum(z, 0.0)
        parts.append(np.column_stack([x, y, z]))

    sed_local = np.vstack(parts)
    sed_world = _to_world(sed_local)
    intensity = rng.uniform(0.14, 0.42, len(sed_world))
    return sed_world, intensity


def _artifacts(rng: np.random.Generator):
    """Iron anchors (with fluke geometry) + scattered iron fittings / nails."""
    parts = []

    # Two anchors near bow — model flukes, ring, and shank separately
    for ax, ay, n_total in [(-12.4, 1.0, 600), (-12.8, -0.8, 500)]:
        # Shank (rod from ring down to fluke junction)
        shank_len = 1.4
        t = np.linspace(0, 1, 60)
        sx = np.full(60, ax) + rng.normal(0, 0.02, 60)
        sy = np.linspace(ay, ay + 0.3, 60) + rng.normal(0, 0.02, 60)
        sz = t * shank_len * 0.6
        parts.append(np.column_stack([sx, sy, sz]))

        # Two flukes (arms at ~45° from bottom of shank)
        for sign in (-1, 1):
            f_n = 50
            ft = np.linspace(0, 1, f_n)
            fx = ax + ft * 0.55 * sign + rng.normal(0, 0.03, f_n)
            fy = np.full(f_n, ay + 0.08) + rng.normal(0, 0.03, f_n)
            fz = ft * 0.28 + rng.normal(0, 0.025, f_n)
            parts.append(np.column_stack([fx, fy, fz]))

        # Ring at top of shank
        ring_n = 30
        ring_theta = np.linspace(0, 2 * np.pi, ring_n)
        rx_ = ax + 0.12 * np.cos(ring_theta) + rng.normal(0, 0.015, ring_n)
        ry_ = ay + 0.40 + 0.12 * np.sin(ring_theta) + rng.normal(0, 0.015, ring_n)
        rz_ = np.full(ring_n, shank_len * 0.6) + rng.normal(0, 0.02, ring_n)
        parts.append(np.column_stack([rx_, ry_, rz_]))

        # Concretion / encrustation cloud around the anchor
        n_enc = n_total - 60 - 100 - 100 - 30
        ex = rng.normal(ax, 0.35, n_enc)
        ey = rng.normal(ay + 0.15, 0.60, n_enc)
        ez = rng.uniform(0.0, 0.25, n_enc)
        parts.append(np.column_stack([ex, ey, ez]))

    # Scattered iron fittings inside wreck footprint
    n_scatter = N_ARTIFACTS - 1100 - 1000
    n_scatter = max(n_scatter, 200)
    sx = rng.uniform(-SHIP_LENGTH / 2 * 0.85, SHIP_LENGTH / 2 * 0.85, n_scatter)
    sy = rng.uniform(-SHIP_WIDTH  / 2 * 0.70, SHIP_WIDTH  / 2 * 0.70, n_scatter)
    sz = rng.uniform(0.0, 0.22, n_scatter)
    parts.append(np.column_stack([sx, sy, sz]))

    art_local = np.vstack(parts)
    art_world = _to_world(art_local)
    intensity = rng.uniform(0.70, 0.99, len(art_world))
    return art_world, intensity


def _anchor_chain(rng: np.random.Generator):
    """Catenary anchor chains extending along the seabed from each anchor."""
    parts = []

    # Chains run forward (bow direction, local -x) from each anchor
    # anchor bow positions in local frame
    anchor_origins = [(-12.4, 1.0), (-12.8, -0.8)]
    chain_reach = [4.5, 3.8]   # metres forward of bow along seabed

    for (ax, ay), reach in zip(anchor_origins, chain_reach):
        n_seg = N_ANCHOR_CHAIN // 2
        # Chain lies on seabed, curving slightly with each link
        t = np.linspace(0, 1, n_seg)
        # Catenary sag approximation: chain droops then rises near anchor
        cx_local = np.linspace(ax - reach, ax, n_seg)
        cy_local = ay + 0.18 * np.sin(np.pi * t)   # slight lateral sweep
        # Chain is on or just above seabed
        cz_local = 0.04 + 0.06 * np.sin(np.pi * t * 3) * t   # catenary sag
        cz_local += rng.normal(0, 0.015, n_seg)

        # Add link-scale noise (each link ~10 cm long)
        link_noise = rng.normal(0, 0.022, (n_seg, 3))
        chain = np.column_stack([cx_local, cy_local, cz_local]) + link_noise
        parts.append(chain)

    chain_local = np.vstack(parts)
    chain_world = _to_world(chain_local)
    chain_world[:, 2] = np.maximum(chain_world[:, 2], 0.0)
    # Iron chain: high intensity return, similar to artifacts
    intensity = rng.uniform(0.65, 0.92, len(chain_world))
    return chain_world, intensity


def _wood_decay(rng: np.random.Generator, hull_pts: np.ndarray):
    """Decayed / collapsed timber zones: rough, low-intensity scattered points."""
    n = N_WOOD_DECAY
    # Pick decay zone centres along the hull (mid-sections tend to rot most)
    decay_centres_local = np.array([
        [ 4.0,  1.8, 0.6],   # starboard mid-ship collapse
        [-3.5, -2.0, 0.4],   # port forward failure
        [ 8.5,  0.5, 0.3],   # aft section rot
    ])
    # Convert to world to sample near hull
    centres_world = _to_world(decay_centres_local.copy())

    parts = []
    n_per = n // len(decay_centres_local)
    for c in centres_world:
        # Scatter decayed timber as collapsed, rough fragments
        dx = rng.normal(0, 0.80, n_per)
        dy = rng.normal(0, 0.55, n_per)
        dz = rng.uniform(0.0, 0.45, n_per) * np.exp(-np.abs(dx) / 0.6)
        pts = np.column_stack([c[0] + dx, c[1] + dy, c[2] + dz])
        pts[:, 2] = np.maximum(pts[:, 2], 0.0)
        parts.append(pts)

    decay_pts = np.vstack(parts)
    # Decayed wood has very low, erratic intensity
    intensity = rng.uniform(0.08, 0.32, len(decay_pts))
    return decay_pts, intensity


# ─────────────────────────────────────────────────────────────────────────────
#  Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def generate_shipwreck_scene(seed: int = RANDOM_SEED):
    """
    Returns
    -------
    points    : (N, 3) float32  — XYZ in metres (Z = height above seabed)
    labels    : (N,)   int32    — ground-truth class IDs
    intensity : (N,)   float32  — simulated LiDAR return intensity [0, 1]
    """
    rng = np.random.default_rng(seed)

    sf_pts,    sf_i    = _seafloor(rng)
    hull_pts,  hull_i  = _hull(rng)
    cargo_pts, cargo_i = _cargo(rng)
    coral_pts, coral_i = _coral(rng, hull_pts)
    sed_pts,   sed_i   = _sediment(rng)
    art_pts,   art_i   = _artifacts(rng)
    chain_pts, chain_i = _anchor_chain(rng)
    decay_pts, decay_i = _wood_decay(rng, hull_pts)

    points = np.vstack([
        sf_pts, hull_pts, cargo_pts, coral_pts,
        sed_pts, art_pts, chain_pts, decay_pts,
    ]).astype(np.float32)

    labels = np.concatenate([
        np.full(len(sf_pts),    CLS_SEAFLOOR,     dtype=np.int32),
        np.full(len(hull_pts),  CLS_HULL,         dtype=np.int32),
        np.full(len(cargo_pts), CLS_CARGO,        dtype=np.int32),
        np.full(len(coral_pts), CLS_CORAL,        dtype=np.int32),
        np.full(len(sed_pts),   CLS_SEDIMENT,     dtype=np.int32),
        np.full(len(art_pts),   CLS_ARTIFACT,     dtype=np.int32),
        np.full(len(chain_pts), CLS_ANCHOR_CHAIN, dtype=np.int32),
        np.full(len(decay_pts), CLS_WOOD_DECAY,   dtype=np.int32),
    ])

    intensity = np.concatenate([
        sf_i, hull_i, cargo_i, coral_i,
        sed_i, art_i, chain_i, decay_i,
    ]).astype(np.float32)

    return points, labels, intensity
