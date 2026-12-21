"""Rendu des cartes (PNG/JPEG géoréférencés en WGS84) pour le tableau de bord."""
from __future__ import annotations

import numpy as np
from PIL import Image

# Rampes de couleur (positions 0..1 -> RGB), sans dépendance à matplotlib.
RAMPS = {
    "ndvi": [(0.0, (165, 0, 38)), (0.25, (244, 109, 67)), (0.5, (254, 224, 139)),
             (0.75, (102, 189, 99)), (1.0, (0, 104, 55))],
    "change": [(0.0, (178, 24, 43)), (0.35, (244, 165, 130)), (0.5, (247, 247, 247)),
               (0.65, (146, 197, 222)), (1.0, (33, 102, 172))],
}


def colorize(values: np.ndarray, vmin: float, vmax: float, ramp: str, alpha: int = 210) -> np.ndarray:
    stops = RAMPS[ramp]
    x = np.clip((values - vmin) / (vmax - vmin), 0, 1)
    pos = np.array([p for p, _ in stops])
    rgb = np.stack([np.interp(x, pos, [c[i] for _, c in stops]) for i in range(3)], axis=-1)
    a = np.where(np.isfinite(values), alpha, 0)
    out = np.concatenate([np.nan_to_num(rgb), a[..., None]], axis=-1)
    return out.astype(np.uint8)


def to_wgs84(arr: np.ndarray, profile: dict, nodata=np.nan, resampling: str = "bilinear"):
    """Reprojette une grille UTM vers EPSG:4326 ; renvoie (tableau, [sud, ouest, nord, est])."""
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.warp import calculate_default_transform, reproject

    src_t = Affine(*profile["transform"])
    h, w = arr.shape[-2:]
    left, bottom, right, top = profile["bounds_utm"]
    dst_t, dw, dh = calculate_default_transform(profile["crs"], "EPSG:4326", w, h, left, bottom, right, top)
    bands = arr if arr.ndim == 3 else arr[None]
    out = np.full((bands.shape[0], dh, dw), nodata, dtype=np.float32)
    for i in range(bands.shape[0]):
        reproject(bands[i].astype(np.float32), out[i], src_transform=src_t, src_crs=profile["crs"],
                  dst_transform=dst_t, dst_crs="EPSG:4326", resampling=getattr(Resampling, resampling),
                  src_nodata=nodata, dst_nodata=nodata)
    west, north = dst_t.c, dst_t.f
    east, south = west + dst_t.a * dw, north + dst_t.e * dh
    return (out if arr.ndim == 3 else out[0]), [south, west, north, east]


def save_rgba(rgba: np.ndarray, path) -> None:
    """PNG ou WebP (selon l'extension) ; le WebP avec transparence est 5 à 10 fois plus léger."""
    img = Image.fromarray(rgba, "RGBA")
    if str(path).endswith(".webp"):
        img.save(path, quality=80, method=6)
    else:
        img.save(path, optimize=True)


def save_rgb_jpeg(rgb: np.ndarray, path, quality: int = 82) -> None:
    Image.fromarray(rgb.astype(np.uint8), "RGB").save(path, quality=quality, optimize=True)
