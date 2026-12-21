"""Configuration du pilote : zone d'étude, culture et paramètres agronomiques."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = Path(os.environ.get("AGRISENSE_CACHE", DATA_DIR / "cache"))
OUTPUT_DIR = ROOT / "outputs"
DASHBOARD_DIR = ROOT / "docs"


@dataclass(frozen=True)
class Pilot:
    """Zone pilote : périmètre agrumicole autour de Taroudant (Souss-Massa)."""

    name: str = "Taroudant - Souss-Massa"
    crop: str = "agrumes"
    # Emprise (lon_min, lat_min, lon_max, lat_max) en WGS84.
    bbox: tuple[float, float, float, float] = (-8.995, 30.38, -8.80, 30.56)
    # Tuile Sentinel-2 (grille MGRS) qui couvre la zone.
    mgrs_tile: str = "29RNP"
    start: str = "2025-01-01"
    end: str = "2026-12-31"
    max_cloud: float = 40.0  # % de nuages max sur la tuile entière
    resolution: int = 20  # mètres


@dataclass(frozen=True)
class CitrusParams:
    """Paramètres FAO-56 simplifiés pour un verger d'agrumes adulte.

    Valeurs d'ordre de grandeur (FAO-56, tableau 12 ; Er-Raki et al. 2007 pour
    le Tensift). Ce sont des hypothèses de prototype, à recaler avec un agronome.
    """

    kcb_max: float = 0.75  # Kcb d'un couvert dense
    kc_soil: float = 0.15  # évaporation du sol nu entre les rangs
    ndvi_bare: float = 0.15  # NDVI du sol nu
    ndvi_full: float = 0.80  # NDVI d'un couvert complet
    root_depth_m: float = 1.0
    taw_mm_per_m: float = 140.0  # réserve utile d'un sol limoneux (hypothèse)
    depletion_fraction: float = 0.5  # p : part de la réserve utilisable sans stress
    irrigation_efficiency: float = 0.90  # goutte-à-goutte


PILOT = Pilot()
CITRUS = CitrusParams()

# Classes SCL Sentinel-2 L2A gardées (végétation, sol nu).
SCL_VALID = (4, 5)
