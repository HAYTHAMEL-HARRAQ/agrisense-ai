"""Accès aux images Sentinel-2 L2A (COG) du jeu de données public AWS Open Data.

Aucune clé ni compte : les fichiers sont lus directement dans le bucket
``sentinel-cogs`` (registre AWS Open Data « Sentinel-2 Cloud-Optimized GeoTIFFs »).
Seules les fenêtres utiles sont téléchargées, grâce au format COG.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date

import numpy as np

BUCKET_URL = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
PREFIX = "sentinel-s2-l2a-cogs"
_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


@dataclass(frozen=True)
class Scene:
    scene_id: str
    day: date
    cloud_cover: float
    base_url: str

    def band_url(self, band: str) -> str:
        return f"{self.base_url}/{band}.tif"


def _get(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - URL fixe
        return resp.read()


def _tile_prefix(tile: str) -> str:
    m = re.fullmatch(r"(\d{1,2})([C-X])([A-Z]{2})", tile)
    if not m:
        raise ValueError(f"Tuile MGRS invalide : {tile}")
    zone, band, square = m.groups()
    return f"{PREFIX}/{int(zone)}/{band}/{square}"


def list_scene_prefixes(tile: str, year: int, month: int) -> list[str]:
    """Liste les dossiers de scènes d'un mois (S3 ListObjectsV2, sans authentification)."""
    prefix = f"{_tile_prefix(tile)}/{year}/{month}/"
    out: list[str] = []
    token = None
    while True:
        url = f"{BUCKET_URL}/?list-type=2&delimiter=/&prefix={prefix}"
        if token:
            url += "&continuation-token=" + urllib.request.quote(token)
        root = ET.fromstring(_get(url))
        out += [p.text for p in root.findall("s3:CommonPrefixes/s3:Prefix", _NS)]
        if root.findtext("s3:IsTruncated", default="false", namespaces=_NS) != "true":
            break
        token = root.findtext("s3:NextContinuationToken", namespaces=_NS)
    return out


def read_scene_metadata(prefix: str) -> Scene:
    scene_id = prefix.rstrip("/").split("/")[-1]
    base = f"{BUCKET_URL}/{prefix.rstrip('/')}"
    item = json.loads(_get(f"{base}/{scene_id}.json"))
    day = date.fromisoformat(item["properties"]["datetime"][:10])
    return Scene(scene_id, day, float(item["properties"].get("eo:cloud_cover", 100.0)), base)


def search_scenes(tile: str, start: str, end: str, max_cloud: float, workers: int = 8) -> list[Scene]:
    """Toutes les scènes de la tuile entre deux dates, sous un seuil de nuages."""
    from concurrent.futures import ThreadPoolExecutor

    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    months = []
    y, m = d0.year, d0.month
    while (y, m) <= (d1.year, d1.month):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    with ThreadPoolExecutor(workers) as ex:
        prefixes = [p for ps in ex.map(lambda ym: list_scene_prefixes(tile, *ym), months) for p in ps]
        scenes = list(ex.map(read_scene_metadata, prefixes))
    # Une seule scène par jour (les retraitements « _1_L2A » remplacent les « _0_L2A »).
    by_day: dict[date, Scene] = {}
    for s in sorted(scenes, key=lambda s: s.scene_id):
        if d0 <= s.day <= d1 and s.cloud_cover <= max_cloud:
            by_day[s.day] = s
    return [by_day[d] for d in sorted(by_day)]


def _gdal_env():
    import rasterio

    ca = os.path.expanduser("~/.ccr/ca-bundle.crt")
    extra = {"CURL_CA_BUNDLE": ca} if os.path.exists(ca) and "CURL_CA_BUNDLE" not in os.environ else {}
    return rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_RETRY_DELAY="2",
        VSI_CACHE="TRUE",
        **extra,
    )


def read_window(url: str, bbox: tuple[float, float, float, float], resolution: int,
                resampling: str = "average") -> tuple[np.ndarray, dict]:
    """Lit une bande sur l'emprise ``bbox`` (WGS84), rééchantillonnée à ``resolution`` m."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    with _gdal_env(), rasterio.open("/vsicurl/" + url) as src:
        left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox)
        # Aligne l'emprise sur la grille de résolution cible.
        left, top = resolution * np.floor(left / resolution), resolution * np.ceil(top / resolution)
        right, bottom = resolution * np.ceil(right / resolution), resolution * np.floor(bottom / resolution)
        window = from_bounds(left, bottom, right, top, transform=src.transform)
        shape = (int(round((top - bottom) / resolution)), int(round((right - left) / resolution)))
        arr = src.read(1, window=window, out_shape=shape, resampling=getattr(Resampling, resampling))
        profile = {
            "crs": src.crs.to_string(),
            "transform": [resolution, 0.0, float(left), 0.0, -resolution, float(top)],
            "bounds_utm": [float(left), float(bottom), float(right), float(top)],
            "shape": shape,
        }
    return arr, profile


def detect_boa_offset(red_dn: np.ndarray) -> float:
    """Détecte si les DN contiennent l'offset BOA de +1000 (baseline >= 04.00).

    Les métadonnées STAC annoncent un offset de -0,1, mais les COG de ce bucket sont
    déjà harmonisés : sans offset, le bleu et le rouge des vergers tombent bien
    au-dessus de zéro, alors qu'avec l'offset ils deviendraient négatifs. On tranche
    donc sur les données : si 1 % des pixels de sol ou de végétation ont un rouge
    sous 950, aucun offset n'est présent.
    """
    if red_dn.size < 100:
        return 0.0
    return 1000.0 if np.percentile(red_dn, 1) >= 950 else 0.0


def read_indices(scene: Scene, bbox, resolution: int = 20, scl_valid=(4, 5)) -> dict:
    """NDVI (vigueur) et NDMI (teneur en eau du couvert) d'une scène, nuages masqués.

    NDMI = (B08 - B11) / (B08 + B11) est l'indice « NDWI » de Gao (1996), sensible à
    l'eau contenue dans les feuilles ; c'est l'indicateur de stress hydrique du rapport.
    """
    red, prof = read_window(scene.band_url("B04"), bbox, resolution)
    nir, _ = read_window(scene.band_url("B08"), bbox, resolution)
    swir, _ = read_window(scene.band_url("B11"), bbox, resolution)
    scl, _ = read_window(scene.band_url("SCL"), bbox, resolution, resampling="nearest")
    has_data = (red > 0) & (nir > 0) & (swir > 0)  # DN = 0 : hors fauchée
    land = np.isin(scl, scl_valid) & has_data
    offset = detect_boa_offset(red[land])
    red, nir, swir = ((b.astype("float32") - offset) / 10000.0 for b in (red, nir, swir))
    valid = land & (red > 0) & (nir > 0) & (swir > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where(valid, (nir - red) / (nir + red), np.nan)
        ndmi = np.where(valid, (nir - swir) / (nir + swir), np.nan)
    return {"ndvi": ndvi.astype("float32"), "ndmi": ndmi.astype("float32"), "valid": valid, "profile": prof}
