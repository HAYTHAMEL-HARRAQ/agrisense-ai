import numpy as np
from PIL import Image

from agrisense import vision


def test_every_detector_class_has_french_label():
    for c in vision.load_metrics()["classes"]:
        crop, disease = vision.label_fr(c["name"])
        assert crop in {"Haricot", "Fraisier", "Tomate"} and disease


def test_model_status_lists_twelve_classes():
    s = vision.model_status()
    assert len(s["classes"]) == 12 and 0 < s["map50"] <= 1


def test_env_variable_overrides_hugging_face(monkeypatch, tmp_path):
    w = tmp_path / "w.pt"
    w.write_bytes(b"x")
    monkeypatch.setenv("AGRISENSE_MODEL", str(w))
    assert vision.resolve_weights() == w


def test_annotate_draws_boxes():
    img = Image.fromarray(np.full((200, 300, 3), 255, np.uint8))
    result = {"detections": [{"class": "Tomato_Leaf_Mold", "crop": "Tomate", "label": "Cladosporiose",
                              "confidence": 0.91, "xyxy": [50, 60, 150, 160]}]}
    out = np.asarray(vision.annotate(img, result))
    assert out.shape == (200, 300, 3)
    assert (out[100, 50] != 255).any()  # bord gauche de la boîte coloré
