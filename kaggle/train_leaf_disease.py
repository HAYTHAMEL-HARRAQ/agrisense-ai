"""Entraînement du modèle de diagnostic par photo d'AgriSense AI (à lancer sur Kaggle).

Réglages Kaggle : Accelerator « GPU T4 x2 » (ou P100), Internet « On ».
Le script télécharge le jeu public « Citrus Fruits and Leaves » (Rauf et al., 2019,
CC BY 4.0) depuis Hugging Face, le range au format Ultralytics, entraîne puis exporte
les poids dans /kaggle/working/agrisense_out/.

Deux modes :
* TASK = "classify" (recommandé, fonctionne tel quel) : YOLO11-cls, une étiquette par photo.
* TASK = "detect" : YOLO11 ou RT-DETR sur un jeu annoté avec des boîtes, au format YOLO
  (data.yaml). Le jeu de Rauf n'a pas de boîtes : il faut fournir DETECT_DATA_YAML,
  par exemple un export Roboflow de vos propres photos annotées.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- réglages
TASK = "classify"                     # "classify" ou "detect"
CLS_MODEL = "yolo11s-cls.pt"          # yolo11n-cls (plus rapide) ... yolo11m-cls (plus précis)
DET_MODEL = "rtdetr-l.pt"             # ou "yolo11s.pt"
DETECT_DATA_YAML = "/kaggle/input/VOTRE-JEU-ANNOTE/data.yaml"
EPOCHS = 80
IMGSZ = 320                           # images d'origine en 256x256
BATCH = 32
PATIENCE = 20
MIN_PER_CLASS = 30                    # mélanose (13) et gale (15) sont écartées : trop peu d'images
SEED = 0
HF_DATASET = "Project-AgML/citrus_fruit_leaf_disease_classification"
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("work")
OUT = WORK / "agrisense_out"
# -------------------------------------------------------------------------


def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def build_classification_folder() -> Path:
    """Télécharge le jeu et crée train/val/test (70/15/15, stratifié par classe)."""
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, split="train")
    names = ds.features["label"].names
    counts = Counter(names[i] for i in ds["label"])
    keep = sorted(c for c, n in counts.items() if n >= MIN_PER_CLASS)
    print("Images par classe :", dict(counts), "-> classes gardées :", keep)
    root = WORK / "citrus_cls"
    shutil.rmtree(root, ignore_errors=True)
    by_class: dict[str, list[int]] = {c: [] for c in keep}
    for i, lab in enumerate(ds["label"]):
        if names[lab] in by_class:
            by_class[names[lab]].append(i)
    rng = random.Random(SEED)
    for cls, idx in by_class.items():
        rng.shuffle(idx)
        n_val = n_test = max(2, round(0.15 * len(idx)))
        splits = {"test": idx[:n_test], "val": idx[n_test:n_test + n_val], "train": idx[n_test + n_val:]}
        for split, ids in splits.items():
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in ids:
                ds[i]["image"].convert("RGB").save(d / f"{cls}_{i:04d}.jpg", quality=95)
    return root


def train_classifier():
    from ultralytics import YOLO

    data = build_classification_folder()
    model = YOLO(CLS_MODEL)
    model.train(data=str(data), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, patience=PATIENCE, seed=SEED,
                project=str(WORK / "runs"), name="leaf_cls", exist_ok=True,
                # Augmentations utiles pour des photos prises au champ au téléphone.
                fliplr=0.5, flipud=0.2, degrees=20, hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, erasing=0.3)
    best = Path(model.trainer.best)
    final = YOLO(str(best))
    test = final.val(data=str(data), split="test", imgsz=IMGSZ)
    metrics = {"task": "classify", "base_model": CLS_MODEL, "dataset": HF_DATASET,
               "classes": final.names, "top1_test": round(float(test.top1), 4),
               "top5_test": round(float(test.top5), 4), "epochs": EPOCHS, "imgsz": IMGSZ}
    return best, metrics


def train_detector():
    from ultralytics import RTDETR, YOLO

    if not Path(DETECT_DATA_YAML).exists():
        raise SystemExit(f"Jeu annoté introuvable : {DETECT_DATA_YAML}")
    model = RTDETR(DET_MODEL) if DET_MODEL.startswith("rtdetr") else YOLO(DET_MODEL)
    model.train(data=DETECT_DATA_YAML, epochs=EPOCHS, imgsz=640, batch=16, patience=PATIENCE, seed=SEED,
                project=str(WORK / "runs"), name="leaf_det", exist_ok=True)
    best = Path(model.trainer.best)
    final = RTDETR(str(best)) if DET_MODEL.startswith("rtdetr") else YOLO(str(best))
    test = final.val(data=DETECT_DATA_YAML, split="test" if "test" in Path(DETECT_DATA_YAML).read_text() else "val")
    metrics = {"task": "detect", "base_model": DET_MODEL, "dataset": DETECT_DATA_YAML,
               "classes": final.names, "map50": round(float(test.box.map50), 4),
               "map50_95": round(float(test.box.map), 4), "epochs": EPOCHS}
    return best, metrics


def main():
    pip("ultralytics>=8.3", "datasets>=2.19")
    os.environ.setdefault("WANDB_DISABLED", "true")
    best, metrics = train_classifier() if TASK == "classify" else train_detector()
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, OUT / "leaf_disease.pt")
    (OUT / "leaf_disease.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nÀ récupérer dans l'onglet Output : {OUT}/leaf_disease.pt et leaf_disease.json")


if __name__ == "__main__":
    main()
