"""Diagnostic des maladies des agrumes sur photo (YOLO11 ou RT-DETR, Ultralytics).

Les poids sont entraînés à part, sur Kaggle (voir ``kaggle/``), puis déposés dans
``models/leaf_disease.pt``. Deux types de modèles sont acceptés :

* classification (``yolo11*-cls``) : une photo de feuille ou de fruit -> la maladie
  la plus probable et son niveau de confiance ;
* détection (``yolo11*`` ou ``rtdetr-*``) : des boîtes autour des lésions, si le
  modèle a été entraîné sur des images annotées avec des boîtes.

Tant qu'aucun poids n'est installé, ``diagnose`` le dit clairement au lieu d'inventer
un résultat.
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import ROOT

MODEL_PATH = ROOT / "models" / "leaf_disease.pt"

# Noms des classes du jeu « Citrus Fruits and Leaves » (Rauf et al., 2019) -> libellés français.
LABELS_FR = {
    "black_spot": "Tache noire des agrumes",
    "canker": "Chancre citrique",
    "greening": "Greening (HLB)",
    "healthy": "Sain",
    "melanose": "Mélanose",
    "scab": "Gale des agrumes",
}


def model_status(path: Path = MODEL_PATH) -> dict:
    info = path.with_suffix(".json")
    if not path.exists():
        return {"installed": False, "path": str(path.relative_to(ROOT))}
    meta = json.loads(info.read_text(encoding="utf-8")) if info.exists() else {}
    return {"installed": True, "path": str(path.relative_to(ROOT)), **meta}


def _load(path: Path):
    try:
        from ultralytics import RTDETR, YOLO
    except ImportError as exc:  # dépendance optionnelle
        raise RuntimeError("Installez la dépendance : pip install ultralytics") from exc
    model = YOLO(str(path))
    if type(model.model).__name__ == "RTDETRDetectionModel":  # poids RT-DETR
        model = RTDETR(str(path))
    return model


def diagnose(image: str | Path, path: Path = MODEL_PATH, top_k: int = 3, conf: float = 0.25) -> dict:
    if not path.exists():
        return {
            "status": "modèle non installé",
            "message": ("Aucun poids dans models/leaf_disease.pt. Entraînez le modèle avec "
                        "kaggle/agrisense_leaf_disease.ipynb puis copiez best.pt à cet emplacement."),
        }
    model = _load(path)
    res = model.predict(str(image), verbose=False, conf=conf)[0]
    names = res.names
    label = lambda k: LABELS_FR.get(names[k], names[k])  # noqa: E731
    if model.task == "classify":
        probs = res.probs.data.tolist()
        order = sorted(range(len(probs)), key=lambda i: -probs[i])[:top_k]
        return {"status": "ok", "task": "classify",
                "predictions": [{"class": names[i], "label": label(i), "confidence": round(probs[i], 3)}
                                for i in order]}
    boxes = []
    for b in res.boxes:
        k = int(b.cls)
        boxes.append({"class": names[k], "label": label(k), "confidence": round(float(b.conf), 3),
                      "xyxy": [round(float(v), 1) for v in b.xyxy[0].tolist()]})
    return {"status": "ok", "task": "detect", "detections": sorted(boxes, key=lambda d: -d["confidence"])}
