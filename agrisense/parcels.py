"""Détection des vergers et découpage en parcelles d'exemple.

Le prototype n'a pas accès au cadastre ni aux contours dessinés par les
agriculteurs. Il repère donc les vergers à partir de la série Sentinel-2 :
un verger d'agrumes reste vert toute l'année (NDVI médian élevé, faible
amplitude saisonnière), contrairement aux cultures annuelles et aux serres.
Les îlots de verger sont ensuite découpés en blocs de taille agricole.
Ces parcelles sont des exemples générés automatiquement, pas des exploitations réelles.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def orchard_mask(ndvi: np.ndarray, min_obs_frac: float = 0.5, min_median: float = 0.45,
                 min_low: float = 0.35) -> np.ndarray:
    """Pixels de verger probable : vert toute l'année, assez souvent observé.

    Critère : le NDVI médian dépasse ``min_median`` et même le 10e centile (les jours
    les moins verts de la série) reste au-dessus de ``min_low``. Une culture annuelle
    repasse par le sol nu, une serre en plastique a un NDVI faible : elles sont écartées.
    """
    obs = np.isfinite(ndvi).mean(axis=0)
    with np.errstate(all="ignore"):
        low, med = np.nanpercentile(ndvi, [10, 50], axis=0)
    mask = (obs >= min_obs_frac) & (med >= min_median) & (low >= min_low)
    # Fermeture (bouche les trous entre les arbres) puis ouverture (retire les pixels isolés).
    return ndimage.binary_opening(ndimage.binary_closing(mask))


def split_parcels(mask: np.ndarray, block_px: int = 20, min_px: int = 50,
                  min_fill: float = 0.5) -> np.ndarray:
    """Étiquette des parcelles : îlots de verger découpés en blocs de ``block_px`` pixels.

    Avec des pixels de 20 m, un bloc de 20 px fait au plus 400 m x 400 m (16 ha).
    """
    labels = np.zeros(mask.shape, dtype=np.int32)
    comp, n = ndimage.label(mask)
    rows, cols = np.indices(mask.shape)
    block_id = (rows // block_px) * (mask.shape[1] // block_px + 1) + cols // block_px
    key = comp.astype(np.int64) * (block_id.max() + 1) + block_id
    key[~mask] = 0
    uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.reshape(mask.shape)
    next_id = 1
    for k, (u, c) in enumerate(zip(uniq, counts)):
        if u == 0 or c < min_px:
            continue
        sel = inv == k
        r, q = np.nonzero(sel)
        bbox_area = (np.ptp(r) + 1) * (np.ptp(q) + 1)
        if c / bbox_area < min_fill:  # forme trop découpée pour une parcelle
            continue
        labels[sel] = next_id
        next_id += 1
    return labels


def to_geojson(labels: np.ndarray, profile: dict, props: dict[int, dict]) -> dict:
    """Polygones WGS84 des parcelles (rasterio.features.shapes + reprojection)."""
    from affine import Affine
    from rasterio.features import shapes
    from rasterio.warp import transform_geom

    a, b, c, d, e, f = profile["transform"]
    transform = Affine(a, b, c, d, e, f)
    feats = []
    for geom, val in shapes(labels.astype("int32"), mask=labels > 0, transform=transform):
        pid = int(val)
        if pid not in props:
            continue
        g = transform_geom(profile["crs"], "EPSG:4326", geom, precision=6)
        feats.append({"type": "Feature", "geometry": g, "properties": props[pid]})
    feats.sort(key=lambda ft: ft["properties"]["id"])
    return {"type": "FeatureCollection", "features": feats}
