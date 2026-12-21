"""Construction du cube NDVI / NDMI de la zone pilote (une couche par scène)."""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import sentinel
from .config import CACHE_DIR, PILOT, SCL_VALID

log = logging.getLogger(__name__)


def _scene_file(scene_id: str) -> Path:
    return CACHE_DIR / "scenes" / f"{scene_id}.npz"


def fetch_scene(scene: sentinel.Scene, bbox=PILOT.bbox, resolution: int = PILOT.resolution) -> Path:
    path = _scene_file(scene.scene_id)
    if path.exists():
        return path
    r = sentinel.read_indices(scene, bbox, resolution, SCL_VALID)
    path.parent.mkdir(parents=True, exist_ok=True)
    # float16 : précision de 1e-3 sur les indices, largement suffisante.
    np.savez_compressed(path, ndvi=r["ndvi"].astype("float16"), ndmi=r["ndmi"].astype("float16"),
                        profile=json.dumps(r["profile"]))
    return path


def build_cube(start: str = PILOT.start, end: str = PILOT.end, max_cloud: float = PILOT.max_cloud,
               min_valid: float = 0.3, workers: int = 6) -> dict:
    """Télécharge les scènes manquantes et empile celles où la zone est assez dégagée."""
    scenes = sentinel.search_scenes(PILOT.mgrs_tile, start, end, max_cloud)
    log.info("%d scènes candidates (nuages tuile <= %.0f %%)", len(scenes), max_cloud)
    with ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(fetch_scene, s): s for s in scenes}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as exc:  # une scène illisible ne bloque pas le reste
                log.warning("scène %s ignorée : %s", futures[fut].scene_id, exc)
            if i % 20 == 0:
                log.info("%d/%d scènes lues", i, len(scenes))
    dates, ids, ndvi, ndmi, profile = [], [], [], [], None
    for s in scenes:
        f = _scene_file(s.scene_id)
        if not f.exists():
            continue
        z = np.load(f)
        valid = np.isfinite(z["ndvi"]).mean()
        if valid < min_valid:  # zone couverte de nuages ou hors fauchée
            continue
        dates.append(s.day)
        ids.append(s.scene_id)
        ndvi.append(z["ndvi"])
        ndmi.append(z["ndmi"])
        profile = json.loads(str(z["profile"]))
    log.info("%d scènes retenues (>= %.0f %% de pixels valides)", len(dates), 100 * min_valid)
    return {"dates": np.array(dates, dtype="datetime64[D]"), "scene_ids": ids, "ndvi": np.stack(ndvi),
            "ndmi": np.stack(ndmi), "profile": profile}
