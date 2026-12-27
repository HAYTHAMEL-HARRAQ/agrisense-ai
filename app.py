"""Application de diagnostic par photo d'AgriSense AI (Gradio).

    pip install -r requirements.txt -r requirements-vision.txt
    python app.py            # puis ouvrir http://127.0.0.1:7860

Au démarrage, les poids YOLO11m sont téléchargés depuis Hugging Face
(HTMHRQ/agrisense-yolo11m) puis gardés en cache.
"""
from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from agrisense import vision  # noqa: E402

METRICS = vision.load_metrics()
CLASS_SCORES = {c["name"]: c for c in METRICS["classes"]}


def run(image, conf):
    if image is None:
        return None, [], "Ajoutez une photo de feuille ou de fruit."
    result = vision.diagnose(image, conf=conf)
    if result["task"] == "classify":
        rows = [[p["crop"], p["label"], f"{p['confidence']:.0%}", "–"] for p in result["predictions"]]
        return image, rows, "Modèle de classification : pas de boîtes."
    dets = result["detections"]
    rows = []
    for d in dets:
        score = CLASS_SCORES.get(d["class"], {}).get("map50")
        rows.append([d["crop"], d["label"], f"{d['confidence']:.0%}", f"{score:.2f}" if score is not None else "–"])
    if not dets:
        note = f"Aucune maladie détectée au-dessus du seuil de {conf:.0%}."
    else:
        top = dets[0]
        note = (f"{len(dets)} zone(s) détectée(s). Diagnostic principal : {top['label']} ({top['crop'].lower()}), "
                f"confiance {top['confidence']:.0%}. Aide à la décision : faites confirmer par un agronome avant tout traitement.")
    return vision.annotate(image, result), rows, note


with gr.Blocks(title="AgriSense AI - diagnostic par photo") as demo:
    gr.Markdown(
        "## AgriSense AI : diagnostic des maladies sur photo\n"
        f"Détecteur {METRICS['model']} : 12 maladies du fraisier, de la tomate et du haricot "
        f"(mAP50 {METRICS['validation']['map50']:.3f} en validation). Les classes tomate sont presque parfaites "
        "sur des photos de type laboratoire (une feuille sur fond uni) : attendez-vous à moins bien sur des photos prises au champ."
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Photo de feuille ou de fruit")
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Seuil de confiance")
            btn = gr.Button("Analyser", variant="primary")
        with gr.Column():
            out = gr.Image(type="pil", label="Détections")
            note = gr.Markdown()
    table = gr.Dataframe(headers=["Culture", "Maladie", "Confiance", "mAP50 de la classe"], label="Résultats")
    btn.click(run, [inp, conf], [out, table, note])
    inp.upload(run, [inp, conf], [out, table, note])

if __name__ == "__main__":
    vision.load_model()  # télécharge et charge les poids dès le démarrage
    demo.launch()
