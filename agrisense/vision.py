"""Diagnostic des maladies sur photo : détecteur YOLO11m entraîné sur Kaggle.

Les poids (``best.pt``, 40,5 Mo) sont versionnés dans le dépôt (``models/best.pt``)
et publiés aussi sur le Hub Hugging Face (``HTMHRQ/agrisense-yolo11m``).

Ordre de recherche des poids :
1. la variable d'environnement ``AGRISENSE_MODEL`` (chemin d'un fichier .pt) ;
2. ``models/best.pt`` (copie dans le dépôt), puis ``models/leaf_disease.pt`` (modèle réentraîné) ;
3. le dépôt Hugging Face, téléchargé avec ``hf_hub_download`` et mis en cache (``AGRISENSE_HF_REPO``, par défaut ``HTMHRQ/agrisense-yolo11m``).
   Si le dépôt est privé, définissez ``HF_TOKEN`` avec un jeton en lecture.

Le module accepte aussi un modèle de classification (``yolo11*-cls``) ou un RT-DETR.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from .config import ROOT

# Poids versionnés dans le dépôt (models/best.pt), ou modèle réentraîné (models/leaf_disease.pt).
LOCAL_MODELS = (ROOT / "models" / "best.pt", ROOT / "models" / "leaf_disease.pt")
HF_REPO = os.environ.get("AGRISENSE_HF_REPO", "HTMHRQ/agrisense-yolo11m")
HF_FILE = os.environ.get("AGRISENSE_HF_FILE", "best.pt")
METRICS_PATH = Path(__file__).with_name("vision_metrics.json")

# Classes du détecteur -> (culture, maladie en français).
LABELS_FR = {
    "Beans_Angular_LeafSpot": ("Haricot", "Tache anguleuse"),
    "Beans_Rust": ("Haricot", "Rouille"),
    "Strawberry_Angular_LeafSpot": ("Fraisier", "Tache anguleuse bactérienne"),
    "Strawberry_Anthracnose_Fruit_Rot": ("Fraisier", "Anthracnose du fruit"),
    "Strawberry_Blossom_Blight": ("Fraisier", "Brûlure des fleurs"),
    "Strawberry_Gray_Mold": ("Fraisier", "Pourriture grise (botrytis)"),
    "Strawberry_Leaf_Spot": ("Fraisier", "Tache commune des feuilles"),
    "Strawberry_Powdery_Mildew_Fruit": ("Fraisier", "Oïdium du fruit"),
    "Strawberry_Powdery_Mildew_Leaf": ("Fraisier", "Oïdium des feuilles"),
    "Tomato_Blight": ("Tomate", "Brûlure (mildiou ou alternariose)"),
    "Tomato_Leaf_Mold": ("Tomate", "Cladosporiose"),
    "Tomato_Spider_Mites": ("Tomate", "Acariens tétranyques"),
    # Classes du notebook agrumes (kaggle/), si un modèle local de classification est utilisé.
    "black_spot": ("Agrumes", "Tache noire"),
    "canker": ("Agrumes", "Chancre citrique"),
    "greening": ("Agrumes", "Greening (HLB)"),
    "healthy": ("", "Sain"),
}

# Couleurs des boîtes par culture.
CROP_COLORS = {"Haricot": (233, 162, 59), "Fraisier": (214, 64, 43), "Tomate": (157, 38, 120),
               "Agrumes": (242, 137, 28), "": (63, 157, 90)}


def label_fr(name: str) -> tuple[str, str]:
    return LABELS_FR.get(name, ("", name.replace("_", " ")))


def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def resolve_weights() -> Path:
    """Chemin local des poids, téléchargés depuis Hugging Face si besoin (avec cache)."""
    env = os.environ.get("AGRISENSE_MODEL")
    if env:
        return Path(env)
    for local in LOCAL_MODELS:
        if local.exists() and local.stat().st_size > 1_000_000:  # pas un pointeur Git LFS
            return local
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Installez les dépendances : pip install -r requirements-vision.txt") from exc
    return Path(hf_hub_download(repo_id=HF_REPO, filename=HF_FILE))


def model_status() -> dict:
    """Résumé affiché par le tableau de bord (sans rien télécharger)."""
    m = load_metrics()
    local = os.environ.get("AGRISENSE_MODEL") or any(p.exists() for p in LOCAL_MODELS)
    source = "dépôt (models/best.pt)" if local else f"huggingface:{HF_REPO}"
    return {"installed": True, "source": source, "task": "detect", "base_model": m["model"],
            "map50": m["validation"]["map50"], "map50_95": m["validation"]["map50_95"],
            "classes": {str(i): c["name"] for i, c in enumerate(m["classes"])},
            "per_class": m["classes"]}


@lru_cache(maxsize=2)
def load_model(weights: str | None = None):
    try:
        from ultralytics import RTDETR, YOLO
    except ImportError as exc:  # dépendance optionnelle
        raise RuntimeError("Installez les dépendances : pip install -r requirements-vision.txt") from exc
    path = str(weights or resolve_weights())
    model = YOLO(path)
    if type(model.model).__name__ == "RTDETRDetectionModel":  # poids RT-DETR
        model = RTDETR(path)
    return model


def _to_dict(res, top_k: int) -> dict:
    names = res.names
    if res.probs is not None:  # modèle de classification
        probs = res.probs.data.tolist()
        order = sorted(range(len(probs)), key=lambda i: -probs[i])[:top_k]
        preds = []
        for i in order:
            crop, disease = label_fr(names[i])
            preds.append({"class": names[i], "crop": crop, "label": disease, "confidence": round(probs[i], 3)})
        return {"status": "ok", "task": "classify", "predictions": preds}
    dets = []
    for b in res.boxes:
        k = int(b.cls)
        crop, disease = label_fr(names[k])
        dets.append({"class": names[k], "crop": crop, "label": disease, "confidence": round(float(b.conf), 3),
                     "xyxy": [round(float(v), 1) for v in b.xyxy[0].tolist()]})
    dets.sort(key=lambda d: -d["confidence"])
    return {"status": "ok", "task": "detect", "detections": dets}


def diagnose(image, conf: float = 0.25, top_k: int = 3, weights: str | None = None) -> dict:
    """Détection sur une image (chemin, PIL.Image ou tableau numpy)."""
    model = load_model(weights)
    res = model.predict(image, conf=conf, verbose=False)[0]
    return _to_dict(res, top_k)


def annotate(image, result: dict):
    """Dessine les boîtes avec la maladie en français et la confiance ; renvoie une PIL.Image."""
    from PIL import Image, ImageDraw, ImageFont

    img = (Image.open(image) if isinstance(image, (str, Path)) else
           image if isinstance(image, Image.Image) else Image.fromarray(image)).convert("RGB")
    draw = ImageDraw.Draw(img)
    size = max(11, img.width // 45)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    for d in result.get("detections", []):
        x0, y0, x1, y1 = d["xyxy"]
        color = CROP_COLORS.get(d["crop"], (63, 157, 90))
        draw.rectangle([x0, y0, x1, y1], outline=color, width=max(2, img.width // 250))
        text = f"{d['crop']} : {d['label']} {d['confidence']:.0%}" if d["crop"] else f"{d['label']} {d['confidence']:.0%}"
        tw, th = draw.textbbox((0, 0), text, font=font)[2:]
        ty = y0 - th - 4 if y0 - th - 4 > 0 else y0
        draw.rectangle([x0, ty, x0 + tw + 8, ty + th + 4], fill=color)
        draw.text((x0 + 4, ty + 2), text, fill=(255, 255, 255), font=font)
    return img
