---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
- yolo11
- object-detection
- plant-disease
- agriculture
- strawberry
- tomato
- beans
---

# AgriSense AI : YOLO11m plant disease detector

YOLO11m detector that draws boxes around disease symptoms on photos of strawberry, tomato and bean plants and names one of 12 diseases. It is the photo-diagnosis module of [AgriSense AI](https://github.com/HAYTHAMEL-HARRAQ/agrisense-ai), a precision-agriculture prototype for growers in the Souss-Massa region of Morocco.

## Use

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

model = YOLO(hf_hub_download("HTMHRQ/agrisense-yolo11m", "best.pt"))
result = model.predict("leaf.jpg", conf=0.25)[0]
for box in result.boxes:
    print(result.names[int(box.cls)], float(box.conf), box.xyxy[0].tolist())
```

## Training

- Base model: YOLO11m (Ultralytics 8.4.262), 20.0 M parameters, 67.8 GFLOPs.
- 100 epochs on a Tesla T4 on Kaggle (1.47 h).
- Dataset: to be described by the author (source, licence, split).

## Validation results

1,416 images, 3,193 objects: precision 0.917, recall 0.886, **mAP50 0.917, mAP50-95 0.753**. Inference 4.6 ms per image on a T4.

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Beans_Angular_LeafSpot | 83 | 277 | 0.720 | 0.711 | 0.693 | 0.438 |
| Beans_Rust | 97 | 463 | 0.823 | 0.825 | 0.873 | 0.614 |
| Strawberry_Angular_LeafSpot | 166 | 193 | 0.936 | 0.902 | 0.958 | 0.762 |
| Strawberry_Anthracnose_Fruit_Rot | 47 | 85 | 0.937 | 0.881 | 0.919 | 0.713 |
| Strawberry_Blossom_Blight | 104 | 161 | 0.988 | 0.981 | 0.999 | 0.895 |
| Strawberry_Gray_Mold | 192 | 200 | 0.937 | 0.920 | 0.939 | 0.673 |
| Strawberry_Leaf_Spot | 199 | 779 | 0.930 | 0.861 | 0.927 | 0.831 |
| Strawberry_Powdery_Mildew_Fruit | 77 | 151 | 0.902 | 0.793 | 0.848 | 0.687 |
| Strawberry_Powdery_Mildew_Leaf | 155 | 584 | 0.853 | 0.763 | 0.862 | 0.735 |
| Tomato_Blight | 100 | 100 | 0.986 | 0.990 | 0.988 | 0.863 |
| Tomato_Leaf_Mold | 101 | 101 | 0.994 | 1.000 | 1.000 | 0.882 |
| Tomato_Spider_Mites | 99 | 99 | 0.995 | 1.000 | 1.000 | 0.946 |

## Limitations

- The three tomato classes score almost perfectly with one object per image. Their photos look like lab-style images (one leaf on a plain background), so expect lower accuracy on photos taken in the field.
- The two bean classes are the weakest, especially angular leaf spot (mAP50 0.69).
- The model has not yet been tested on photos from Moroccan farms, and it does not cover citrus.
- It is a decision aid: a diagnosis should be confirmed by an agronomist before any treatment.

## Licence

Weights trained with Ultralytics YOLO11, which is released under AGPL-3.0.
