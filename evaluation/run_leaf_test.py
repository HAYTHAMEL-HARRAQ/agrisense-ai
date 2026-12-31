"""Test du détecteur YOLO11m sur des gros plans de feuilles (une feuille par photo).

Deux sources :
* PlantVillage (Mohanty et al., 2016, CC BY-SA 3.0) : feuilles photographiées une à une
  sur fond uni, le style des photos tomate de l'entraînement ;
* PlantDoc recadré (Singh et al., 2020, CC BY 4.0) : feuilles découpées dans des photos
  prises au champ.

    python evaluation/run_leaf_test.py /chemin/PlantVillage-Dataset /chemin/PlantDoc-Dataset

Sorties dans evaluation/leaf_test/ : results.csv, results_table.md, summary.md, annotated/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agrisense import vision  # noqa: E402

OUT = ROOT / "evaluation" / "leaf_test"
CONF = 0.25
# Classe source -> (culture, classe attendue du modèle ou None si rien ne doit être signalé, note).
EXPECTED = {
    "Tomato___Leaf_Mold": ("Tomate", "Tomato_Leaf_Mold", "cladosporiose"),
    "Tomato___Early_blight": ("Tomate", "Tomato_Blight", "alternariose"),
    "Tomato___Late_blight": ("Tomate", "Tomato_Blight", "mildiou"),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("Tomate", "Tomato_Spider_Mites", "acariens"),
    "Tomato___healthy": ("Tomate", None, "saine"),
    "Strawberry___healthy": ("Fraisier", None, "saine"),
    "Strawberry___Leaf_scorch": ("Fraisier", None, "brûlure des feuilles (absente du modèle)"),
    "Orange___Haunglongbing_(Citrus_greening)": ("Agrumes", None, "greening (culture absente du modèle)"),
    "Tomato mold leaf": ("Tomate", "Tomato_Leaf_Mold", "cladosporiose"),
    "Tomato Early blight leaf": ("Tomate", "Tomato_Blight", "alternariose"),
    "Tomato leaf late blight": ("Tomate", "Tomato_Blight", "mildiou"),
    "Tomato leaf": ("Tomate", None, "saine"),
    "Strawberry leaf": ("Fraisier", None, "saine"),
}
CROP_OF = {"Beans": "Haricot", "Strawberry": "Fraisier", "Tomato": "Tomate"}


def main(plantvillage: str, plantdoc: str) -> None:
    roots = {"PlantVillage": Path(plantvillage), "PlantDoc (recadré)": Path(plantdoc)}
    sel = pd.read_csv(OUT / "selection.csv")
    (OUT / "annotated").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in sel.iterrows():
        crop, exp, note = EXPECTED[r["source_class"]]
        img = Image.open(roots[r["source"]] / r["path"]).convert("RGB")
        dets = vision.diagnose(img, conf=CONF)["detections"]
        top = dets[0] if dets else None
        if exp is None:
            verdict = "correct (rien signalé)" if not dets else "fausse alerte"
        elif top and top["class"] == exp:
            verdict = "correct"
        elif not dets:
            verdict = "manqué"
        else:
            verdict = "mauvaise maladie"
        top_crop = CROP_OF.get(top["class"].split("_")[0], "") if top else ""
        name = f"{i + 1:02d}_{r['source'].split()[0]}_{r['source_class'].replace(' ', '_').replace('/', '-')}.jpg"
        out = vision.annotate(img, {"detections": dets})
        out.thumbnail((512, 512))
        out.save(OUT / "annotated" / name, quality=82)
        rows.append({
            "photo": name, "source": r["source"], "fichier_source": r["path"], "culture": crop,
            "vraie_situation": note, "attendu": exp or "rien", "n_detections": len(dets),
            "classe_en_tete": top["class"] if top else "", "confiance": round(top["confidence"], 2) if top else "",
            "bonne_culture": (top_crop == crop) if top else "", "verdict": verdict,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    lines = ["| Photo | Source | Vraie situation | Attendu | Classe en tête | Confiance | Verdict |",
             "| --- | --- | --- | --- | --- | ---: | --- |"]
    for r in rows:
        lines.append(f"| {r['photo']} | {r['source']} | {r['culture']}, {r['vraie_situation']} | {r['attendu']} | "
                     f"{r['classe_en_tete']} | {r['confiance']} | {r['verdict']} |")
    (OUT / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df["groupe"] = df["culture"] + ", " + df["vraie_situation"]
    summ = (df.groupby(["source", "groupe"])["verdict"].value_counts().unstack(fill_value=0))
    summ["photos"] = summ.sum(axis=1)
    summ.to_csv(OUT / "summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
