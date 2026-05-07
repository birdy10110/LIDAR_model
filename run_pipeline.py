"""
GeoScan Marine -- Underwater LiDAR Shipwreck Analysis Pipeline
==============================================================
Synthetic Mediterranean galley (~2nd century CE) at 18.5 m depth.
Stages: generate -> features -> RF classify -> analyse -> visualise.

Usage
-----
    python run_pipeline.py
    python run_pipeline.py --seed 7
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import numpy as np
from config import *
from lidar.generator  import generate_shipwreck_scene
from lidar.features   import extract_features
from lidar.classifier import train_and_predict
from lidar.analysis   import analyse
from viz.renderer import (
    render_3d_interactive,
    render_3d_layered,
    figure_classification_map,
    figure_depth_profile,
    figure_feature_importance,
    figure_class_distribution,
)


def _banner(msg: str):
    print(f"\n{'-' * 60}")
    print(f"  {msg}")
    print('-' * 60)


def main(seed: int = RANDOM_SEED):
    t0 = time.perf_counter()
    out = ROOT / OUTPUT_DIR
    syn = ROOT / SYNTHETIC_DIR
    out.mkdir(parents=True, exist_ok=True)
    syn.mkdir(parents=True, exist_ok=True)

    # -- 1. Generate ----------------------------------------------------------
    _banner("Step 1 / 5  -- Generate synthetic shipwreck scene")
    t = time.perf_counter()
    points, true_labels, intensity = generate_shipwreck_scene(seed)
    print(f"  {len(points):,} points  ({time.perf_counter() - t:.2f} s)")
    for cls_id, name in CLASS_NAMES.items():
        n = int((true_labels == cls_id).sum())
        print(f"    {name:<24}  {n:>6,}  ({n / len(points) * 100:.1f} %)")

    np.savez_compressed(
        syn / "shipwreck_cloud.npz",
        points=points, labels=true_labels, intensity=intensity,
    )
    print(f"  Saved: {syn / 'shipwreck_cloud.npz'}")

    # -- 2. Features ----------------------------------------------------------
    _banner("Step 2 / 5  -- Extract geometric features")
    t = time.perf_counter()
    features = extract_features(points, intensity)
    print(f"  {features.shape[1]} features x {features.shape[0]:,} points  "
          f"({time.perf_counter() - t:.2f} s)")

    # -- 3. Classify ----------------------------------------------------------
    _banner("Step 3 / 5  -- Train Random Forest classifier")
    t = time.perf_counter()
    clf, pred_labels, report, feat_imp, acc = train_and_predict(
        features, true_labels, seed
    )
    print(f"  Trained in {time.perf_counter() - t:.2f} s  |  "
          f"overall accuracy: {acc * 100:.1f} %\n")
    print(report)

    # -- 4. Analyse -----------------------------------------------------------
    _banner("Step 4 / 5  -- Archaeological analysis")
    results = analyse(points, pred_labels, true_labels, intensity)

    if "hull_dimensions" in results:
        d = results["hull_dimensions"]
        print(f"  Estimated hull dimensions : "
              f"{d['length_m']:.1f} m x {d['width_m']:.1f} m x {d['height_m']:.1f} m")

    if "sediment_volume_m3" in results:
        print(f"  Sediment fill volume      : {results['sediment_volume_m3']:.1f} m3")

    if "cargo_spread_m" in results:
        cs = results["cargo_spread_m"]
        print(f"  Cargo scatter extent      : {cs['length']:.1f} m x {cs['width']:.1f} m")

    print(f"  Preservation index        : {results['preservation_index']:.1f} / 100")

    # -- 5. Visualise ---------------------------------------------------------
    _banner("Step 5 / 5  -- Generate visualisations")
    t = time.perf_counter()

    render_3d_interactive(points, pred_labels, str(out / "shipwreck_3d.html"), intensity=intensity)
    render_3d_layered(points, pred_labels, str(out / "shipwreck_layered.html"), intensity=intensity)

    figs = [
        ("classification_map.png", figure_classification_map,
         dict(points=points, labels=pred_labels)),
        ("depth_profile.png", figure_depth_profile,
         dict(points=points, labels=pred_labels)),
        ("feature_importance.png", figure_feature_importance,
         dict(feat_importances=feat_imp, feature_names=FEATURE_NAMES)),
        ("class_distribution.png", figure_class_distribution,
         dict(labels=pred_labels)),
    ]

    for fname, fn, kwargs in figs:
        (out / fname).write_bytes(fn(**kwargs))
        print(f"  OK  {fname}")

    print(f"\n  Figures generated in {time.perf_counter() - t:.2f} s")

    # -- Summary --------------------------------------------------------------
    elapsed = time.perf_counter() - t0
    _banner(f"Complete -- total {elapsed:.1f} s")
    print(f"\n  Output folder : {out}")
    print()
    print("    shipwreck_3d.html        -- open in browser (interactive 3-D)")
    print("    classification_map.png   -- plan view, RF-coloured")
    print("    depth_profile.png        -- longitudinal cross-section")
    print("    feature_importance.png   -- what the RF learned")
    print("    class_distribution.png   -- point counts per class")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GeoScan Marine LiDAR pipeline")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help=f"RNG seed (default {RANDOM_SEED})")
    args = parser.parse_args()
    main(seed=args.seed)
