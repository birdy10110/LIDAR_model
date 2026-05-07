"""Underwater LiDAR shipwreck survey configuration."""

# ── Scene (metres) ────────────────────────────────────────────────────────────
SCENE_W         = 40.0    # X extent
SCENE_H         = 30.0    # Y extent
WATER_DEPTH     = 18.5    # metres below sea surface (for depth display)

# ── Ship: Mediterranean merchant galley, ~2nd century CE ─────────────────────
SHIP_LENGTH     = 26.0    # keel length
SHIP_WIDTH      =  5.8    # maximum beam
SHIP_HEIGHT     =  2.4    # maximum hull height (partially collapsed)
SHIP_CX         = 20.0    # centre X in scene
SHIP_CY         = 15.0    # centre Y in scene
SHIP_ANGLE_DEG  = 15.0    # heading rotation CCW from X-axis
SHIP_TILT_DEG   =  7.0    # lateral tilt to starboard (ship listed on seabed)

# ── Point counts per class ───────────────────────────────────────────────────
N_SEAFLOOR      = 30_000   # was 13 000 — denser seabed mapping
N_HULL          = 20_000   # was  6 500 — finer structural detail
N_CARGO         =  7_000   # was  2 600 — more amphora coverage
N_CORAL         =  9_000   # was  3 200 — fuller biofouling surface
N_SEDIMENT      =  6_000   # was  2 000 — internal stratification
N_ARTIFACTS     =  2_500   # was    700 — more fittings and anchor detail
N_ANCHOR_CHAIN  =  1_200   # new — catenary chain from anchors along seabed
N_WOOD_DECAY    =  2_000   # new — collapsed / rotted timber zones

# ── Class IDs ────────────────────────────────────────────────────────────────
CLS_SEAFLOOR     = 0
CLS_HULL         = 1
CLS_CARGO        = 2
CLS_CORAL        = 3
CLS_SEDIMENT     = 4
CLS_ARTIFACT     = 5
CLS_ANCHOR_CHAIN = 6
CLS_WOOD_DECAY   = 7

CLASS_NAMES = {
    0: "Seafloor",
    1: "Hull Structure",
    2: "Cargo (Amphorae)",
    3: "Coral / Biofouling",
    4: "Sediment Mound",
    5: "Metal Artifacts",
    6: "Anchor Chain",
    7: "Decayed Timber",
}

CLASS_COLORS = {
    0: "#C8AA82",   # sand tan
    1: "#4A8FA8",   # steel teal-blue
    2: "#C87A32",   # amphora ochre
    3: "#D93030",   # coral red
    4: "#A07850",   # sediment brown
    5: "#5A7080",   # metal slate
    6: "#8090A8",   # chain grey-blue
    7: "#3D1F05",   # very dark decayed timber
}

# Marker sizes per class for 3D viewer (smaller classes get bigger dots)
CLASS_MARKER_SIZES = {
    0: 1.2,   # seafloor — tiny, lots of points
    1: 2.0,   # hull
    2: 2.5,   # cargo
    3: 1.8,   # coral
    4: 1.6,   # sediment
    5: 3.5,   # artifacts — few but important
    6: 2.8,   # anchor chain
    7: 2.0,   # decayed timber
}

# ── Feature extraction ────────────────────────────────────────────────────────
KNN_K           = 30   # was 20 — larger neighbourhood for better geometry

FEATURE_NAMES = [
    "Z (height)",
    "Intensity",
    "Roughness",
    "Planarity",
    "Linearity",
    "Sphericity",
    "Verticality",
    "Density",
]

# ── Random Forest ─────────────────────────────────────────────────────────────
RF_N_ESTIMATORS = 300   # was 200
RF_MAX_DEPTH    =  18   # was 15
RF_TEST_SIZE    = 0.25
RANDOM_SEED     = 42

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR      = "."
SYNTHETIC_DIR   = "data/synthetic"
