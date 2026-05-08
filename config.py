"""
Configuration constants for Acoustic Manifold Explorer.
Theme colors, species data, call types, and UMAP presets.
"""

# ═══════════════════════════════════════════════════════════════
# Theme Constants
# ═══════════════════════════════════════════════════════════════
BG          = "#0a0a12"
PANEL_BG    = "#0e0e18"
GRID_C      = "#333355"
LABEL_C     = "#666680"
SUBTITLE_C  = "#8888aa"
TEXT_C      = "#aaaacc"
DIM_C       = "#555570"
EDGE_C      = "#1a1a2e"
ACCENT      = "#6666aa"

# ═══════════════════════════════════════════════════════════════
# Call Type Definitions
# ═══════════════════════════════════════════════════════════════
CALL_TYPES  = ["rattle", "trill", "whistle", "complex"]
CALL_COLORS = {
    "rattle": "#ff3366", 
    "trill": "#00ff88",
    "whistle": "#3399ff", 
    "complex": "#ffaa00"
}
CALL_LABELS = {
    "rattle": "Rattle", 
    "trill": "Trill",
    "whistle": "Whistle", 
    "complex": "Complex Song"
}
CALL_DESC = {
    "rattle":  "Dense pulses → tight clusters",
    "trill":   "Rapid FM → elongated structures",
    "whistle": "Tone sweeps → smooth arcs",
    "complex": "Combined → bridging paths",
}

# ═══════════════════════════════════════════════════════════════
# Species Data
# ═══════════════════════════════════════════════════════════════
SPECIES = [
    {
        "name": "Song Sparrow",
        "latin": "Melospiza melodia",
        "p": {
            "base_freq": 3200, "f_start": 2800, "f_end": 5200,
            "f_low": 2400, "f_high": 4800,
            "trill_rate": 28, "rattle_rate": 45,
            "dist": [0.25, 0.30, 0.20, 0.25]
        }
    },
    {
        "name": "Wood Thrush",
        "latin": "Hylocichla mustelina",
        "p": {
            "base_freq": 2800, "f_start": 2200, "f_end": 6000,
            "f_low": 2000, "f_high": 5000,
            "trill_rate": 18, "rattle_rate": 35,
            "dist": [0.10, 0.15, 0.50, 0.25]
        }
    },
    {
        "name": "Chickadee",
        "latin": "Poecile atricapillus",
        "p": {
            "base_freq": 4500, "f_start": 3500, "f_end": 7000,
            "f_low": 3500, "f_high": 6500,
            "trill_rate": 35, "rattle_rate": 50,
            "dist": [0.20, 0.40, 0.15, 0.25]
        }
    },
    {
        "name": "Common Raven",
        "latin": "Corvus corax",
        "p": {
            "base_freq": 1800, "f_start": 1200, "f_end": 3500,
            "f_low": 1000, "f_high": 2800,
            "trill_rate": 12, "rattle_rate": 25,
            "dist": [0.40, 0.10, 0.15, 0.35]
        }
    },
]

# ═══════════════════════════════════════════════════════════════
# UMAP Parameter Presets
# ═══════════════════════════════════════════════════════════════
UMAP_PRESETS = {
    "Default":        (15, 0.10, 10),
    "Tight Clusters": (5,  0.00,  8),
    "Smooth Flow":    (30, 0.30, 12),
    "Fine Structure": (8,  0.05, 10),
    "Global View":    (50, 0.50, 15),
}

# ═══════════════════════════════════════════════════════════════
# Audio Configuration
# ═══════════════════════════════════════════════════════════════
SAMPLE_RATE = 22050
N_MELS = 40
N_FFT = 512
HOP_LENGTH = 128
PCA_DIMS_DEFAULT = 10
N_CALLS_DEFAULT = 6