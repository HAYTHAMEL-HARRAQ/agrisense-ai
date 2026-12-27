"""Test du détecteur YOLO11m sur des photos prises au champ (hors photos de laboratoire).

Photos : jeu PlantDoc (Singh et al., 2020, CC BY 4.0), images de feuilles en situation
réelle collectées sur le web, avec plusieurs feuilles, fonds variés et éclairage naturel.

    python evaluation/run_field_test.py /chemin/vers/PlantDoc-Object-Detection-Dataset

Sorties dans evaluation/field_test/ : results.csv, results.md et annotated/*.jpg.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agrisense import vision  # noqa: E402

OUT = ROOT / "evaluation" / "field_test"
CONF = 0.25
# Classe PlantDoc -> classe attendue du modèle (None : aucune détection attendue).
EXPECTED = {
    "Tomato mold leaf": "Tomato_Leaf_Mold",
    "Tomato Early blight leaf": "Tomato_Blight",
    "Tomato leaf late blight": "Tomato_Blight",
    "Tomato two spotted spider mites leaf": "Tomato_Spider_Mites",
    "Tomato Septoria leaf spot": None,  # maladie absente du modèle
    "Tomato leaf": None,  # feuille saine
    "Strawberry leaf": None,  # feuille saine
}


def main(plantdoc_dir: str) -> None:
    sel = pd.read_csv(OUT / "selection.csv")
    labels = pd.concat([pd.read_csv(Path(plantdoc_dir) / f) for f in ("test_labels.csv", "train_labels.csv")])
    (OUT / "annotated").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in sel.iterrows():
        path = Path(plantdoc_dir) / r["split"] / r["filename"]
        img = Image.open(path).convert("RGB")
        res = vision.diagnose(img, conf=CONF)
        dets = res["detections"]
        exp = EXPECTED[r["plantdoc_class"]]
        classes = [d["class"] for d in dets]
        top = dets[0] if dets else None
        if exp is None:
            verdict = "correct (rien détecté)" if not dets else "fausse alerte"
        elif top and top["class"] == exp:
            verdict = "correct"
        elif exp in classes:
            verdict = "partiel (bonne classe, pas en tête)"
        elif dets:
            verdict = "mauvaise maladie"
        else:
            verdict = "manqué"
        name = f"{i + 1:02d}_{r['plantdoc_class'].replace(' ', '_')}.jpg"
        out = vision.annotate(img, res)
        out.thumbnail((720, 720))
        out.save(OUT / "annotated" / name, quality=82)
        n_true = int((labels["filename"] == r["filename"]).sum())
        rows.append({
            "photo": name, "source": f"PlantDoc {r['split']}/{r['filename']}",
            "plantdoc_class": r["plantdoc_class"], "expected": exp or "aucune",
            "true_boxes": n_true, "n_detections": len(dets),
            "top_class": top["class"] if top else "", "top_confidence": round(top["confidence"], 2) if top else "",
            "other_classes": ", ".join(sorted(set(classes[1:]) - {top["class"] if top else ""})),
            "verdict": verdict,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    lines = ["| Photo | Vraie maladie (PlantDoc) | Attendu | Boîtes vraies | Détections | Classe en tête | Confiance | Autres classes | Verdict |",
             "| --- | --- | --- | ---: | ---: | --- | ---: | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['photo']} | {r['plantdoc_class']} | {r['expected']} | {r['true_boxes']} | {r['n_detections']} | "
                     f"{r['top_class']} | {r['top_confidence']} | {r['other_classes']} | {r['verdict']} |")
    (OUT / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(df.groupby(["plantdoc_class", "verdict"]).size().to_string())


if __name__ == "__main__":
    main(sys.argv[1])
