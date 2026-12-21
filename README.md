# AgriSense AI : suivi satellite des vergers d'agrumes du Souss-Massa

AgriSense AI repère les vergers d'agrumes autour de Taroudant à partir d'images satellites gratuites, mesure leur vigueur et leur teneur en eau tous les 5 jours environ, prévient quand une parcelle commence à manquer d'eau et calcule le volume d'irrigation de la semaine. Ce dépôt est le prototype du projet décrit dans le rapport AgriSense AI (étude technique) : une culture pilote, une zone pilote, des données réelles.

![Stress hydrique des vergers de Taroudant, image Sentinel-2 du 16 décembre 2026](docs/img/apercu.jpg)

**Pilote choisi :** agrumes, zone de 19 km × 20 km autour de Taroudant (Souss-Massa), tuile Sentinel-2 `29RNP`. Le Souss est la première région agrumicole du Maroc et l'une des plus touchées par la baisse des nappes : c'est là que le conseil d'irrigation a le plus de valeur.

## Ce qui fonctionne

| Module du rapport | Dans le prototype | Données |
| --- | --- | --- |
| Surveillance des cultures | Cartes NDVI (vigueur) et NDMI (eau des feuilles), séries par parcelle, comparaison aux vergers voisins | **Réel** : 133 images Sentinel-2 L2A, janvier 2025 à décembre 2026 |
| Détection des parcelles | Vergers détectés automatiquement (vert toute l'année), découpés en 387 parcelles d'exemple (2 581 ha) | **Réel** pour les vergers, **simulé** pour les contours (pas de cadastre) |
| Stress hydrique | Indice 0 à 100 par parcelle : rang parmi les vergers voisins et baisse du NDMI sur 15 jours | **Réel** |
| Alerte précoce (IA) | Gradient boosting qui prévoit qu'une parcelle va décrocher en eau d'ici 7 jours | **Réel** : appris et testé sur l'historique |
| Irrigation | Plan hebdomadaire FAO-56 par parcelle : dose en mm, volume en m³, tours d'eau | Météo **réelle**, paramètres de sol et de culture **supposés** |
| Sécheresse | Pluie des 90 derniers jours comparée aux années précédentes | **Réel** : NASA POWER depuis 2020 |
| Risque de maladies à 7 jours | Alternariose, gommose à Phytophthora, acarien tétranyque | **Démo** : règles climatiques non validées sur le terrain |
| Rendement | Rang de vigueur sur 12 mois | **Démo** : pas de tonnes, faute de données de récolte |
| Assistant agronomique | Réponses en français et en darija à partir de 10 fiches | **Démo** : sans modèle de langage |
| Diagnostic par photo | Module prêt pour un modèle YOLO11 ou RT-DETR, notebook Kaggle fourni | **En attente** des poids entraînés |
| Tableau de bord coopérative | Carte, synthèse, plan d'eau total, tableau des parcelles | Agrège tout ce qui précède |

## Démarrer

Le tableau de bord déjà calculé est dans `docs/` : ouvrez `docs/index.html` dans un navigateur (aucun serveur n'est nécessaire). Pour tout recalculer avec les images et la météo du jour :

```bash
pip install -r requirements.txt
python -m agrisense run            # télécharge, calcule et régénère docs/ (2 à 3 minutes)
python -m agrisense ask "Combien arroser la parcelle P12 ?"
python -m agrisense ask "شحال نسقي الليمون؟"
python -m agrisense diagnose photo_feuille.jpg   # une fois le modèle photo installé
pytest -q
```

Aucune clé ni compte n'est demandé : toutes les sources sont publiques et gratuites.

## Architecture

```
Sentinel-2 L2A (COG, AWS Open Data) ─┐
NASA POWER GEOS-IT (Zarr, AWS)  ─────┼─> cube NDVI/NDMI ─> vergers ─> parcelles ─> séries + stress
Open-Meteo (prévision 7 jours) ──────┘                                              │
                                     modèle d'alerte (scikit-learn) <────────────────┤
                                     plan d'irrigation FAO-56 <──────────────────────┤
                                     risque maladies, sécheresse ────────────────────┴─> docs/ (tableau de bord)
```

| Fichier | Rôle |
| --- | --- |
| `agrisense/sentinel.py` | Recherche des scènes dans le bucket public `sentinel-cogs` et lecture des seules fenêtres utiles (B04, B08, B11, SCL) |
| `agrisense/weather.py` | Lecture directe du Zarr NASA POWER, ET0 de Hargreaves (FAO-56), prévision Open-Meteo |
| `agrisense/cube.py` | Cube NDVI/NDMI à 20 m, nuages masqués par la couche SCL |
| `agrisense/parcels.py` | Détection des vergers et découpage en parcelles |
| `agrisense/indicators.py` | Séries par parcelle, indice de stress, indicateur de sécheresse |
| `agrisense/model.py` | Jeu d'apprentissage, entraînement, évaluation temporelle, prévision du jour |
| `agrisense/irrigation.py` | Bilan hydrique et plan de la semaine |
| `agrisense/disease.py` | Règles de favorabilité des maladies |
| `agrisense/assistant.py` | Assistant agronomique (fiches FR et darija) |
| `agrisense/vision.py` | Diagnostic par photo (YOLO11 / RT-DETR, Ultralytics) |
| `kaggle/` | Notebook et script d'entraînement du modèle photo |
| `docs/` | Tableau de bord statique (Leaflet, Chart.js) et ses données |
| `outputs/` | Séries de toutes les parcelles (`parcel_timeseries.csv.gz`) et métriques du modèle |

## Méthode

**Indices.** NDVI = (B08 − B04) / (B08 + B04) mesure la vigueur. NDMI = (B08 − B11) / (B08 + B11), l'indice « NDWI » de Gao cité dans le rapport, mesure l'eau contenue dans les feuilles : il baisse avant que le stress soit visible à l'œil. Les pixels de nuage, d'ombre et d'eau sont retirés grâce à la classification SCL de Sentinel-2.

**Détection des vergers.** Un verger d'agrumes reste vert toute l'année. Un pixel est retenu si son NDVI médian dépasse 0,45 et si même son 10e centile (les jours les moins verts) reste au-dessus de 0,35. Les cultures annuelles, qui repassent par le sol nu, et les serres, au NDVI faible, sont ainsi écartées. Résultat : 3 175 ha de vergers dans la zone.

**Indice de stress.** Pour chaque image : 60 % pour le rang de la parcelle parmi les vergers de la zone (NDMI bas = stress) et 40 % pour la baisse de son NDMI sur 15 jours. C'est un indice relatif : il signale les parcelles qui décrochent par rapport à leurs voisines, ce qui neutralise les effets communs à toute la zone (soleil d'hiver, brume).

**Alerte précoce.** La question posée au modèle : le NDMI de la parcelle va-t-il baisser d'au moins 0,03 par rapport aux vergers voisins d'ici l'image suivante (3 à 20 jours) ? Les variables sont l'état de la parcelle, son historique sur 60 jours et la météo passée et à venir. L'évaluation est temporelle : entraînement sur janvier 2025 à mai 2026, test sur juin à décembre 2026.

| Mesure sur la période de test (10 600 cas) | Valeur |
| --- | --- |
| AUC du modèle | **0,68** |
| AUC d'une règle simple (retour à la moyenne récente) | 0,63 |
| Décrochages parmi les 10 % de parcelles jugées les plus à risque | 10,5 %, soit **3 fois** le taux moyen (3,5 %) |

Le signal est modeste, et c'est attendu : ces vergers sont irrigués et la plupart restent stables. Le modèle ne connaît pas les arrosages réels ; avec les dates d'irrigation de quelques exploitations pilotes, il pourrait apprendre bien plus. Les variables les plus utiles sont la pluie et l'ET0 prévues, la chaleur des 7 derniers jours et l'écart de la parcelle à sa moyenne récente.

**Irrigation.** ETc = Kc × ET0, avec un Kc déduit du NDVI de la parcelle (taux de couvert, Allen et Pereira 2009) entre 0,15 (sol nu) et 0,75 (couvert dense d'agrumes). Le besoin net retire la pluie efficace (80 % des pluies de plus de 5 mm) puis il est divisé par l'efficience du goutte-à-goutte (90 %). 1 mm sur un hectare = 10 m³. Une parcelle en stress élevé reçoit un complément de 20 % la première semaine.

**Note technique sur la calibration.** Les métadonnées STAC des images annoncent un décalage radiométrique de −0,1 (baseline 04.00 et suivantes), mais les fichiers du bucket sont déjà harmonisés : appliquer ce décalage rendait le bleu et le rouge négatifs et faisait disparaître les vergers des images d'hiver. Le code détecte donc la présence du décalage à partir des données elles-mêmes (`sentinel.detect_boa_offset`).

## Ce qui est réel, ce qui est simulé

- **Réel :** les 133 images Sentinel-2, la météo passée (NASA POWER, maille d'environ 55 km), la détection des vergers, les séries NDVI/NDMI, l'indice de stress et l'évaluation du modèle.
- **Prévision météo :** Open-Meteo quand le service répond. Les données livrées dans `docs/` ont été calculées dans un environnement qui ne pouvait pas joindre Open-Meteo : leur prévision est une persistance des 7 derniers jours, indiquée comme telle sur le tableau de bord. Relancer `python -m agrisense run` sur une machine connectée utilise la vraie prévision.
- **Supposé :** réserve utile du sol (140 mm/m), profondeur racinaire (1 m), Kc des agrumes. À recaler avec un agronome et une carte des sols.
- **Simulé :** les contours des parcelles (blocs générés automatiquement dans les vergers détectés, pas des exploitations réelles).
- **Démonstration :** le risque de maladies, le rang de vigueur et l'assistant.

## Diagnostic par photo : modèle YOLO ou RT-DETR à entraîner sur Kaggle

Le module `agrisense/vision.py` accepte un modèle Ultralytics : YOLO11 en classification (une maladie par photo) ou en détection, ou RT-DETR en détection (des boîtes autour des lésions).

1. Sur Kaggle, importez `kaggle/agrisense_leaf_disease.ipynb` (New Notebook → File → Import). Réglez Accelerator sur **GPU T4 x2** et Internet sur **On**, puis *Run All*.
2. Le notebook télécharge *A Citrus Fruits and Leaves Dataset* (Rauf et al., 2019, Mendeley Data, CC BY 4.0) depuis Hugging Face (`Project-AgML/citrus_fruit_leaf_disease_classification`), garde les classes **tache noire, chancre, greening et sain** (la mélanose et la gale ont moins de 20 images), découpe 70/15/15 et entraîne `yolo11s-cls` (80 époques, images 320 px).
3. Récupérez `leaf_disease.pt` et `leaf_disease.json` dans l'onglet Output, placez-les dans `models/`, puis `python -m agrisense run` et `python -m agrisense diagnose photo.jpg`.

Pour RT-DETR, mettez `TASK = "detect"` et `DET_MODEL = "rtdetr-l.pt"` : il faut alors un jeu annoté avec des boîtes au format YOLO (`DETECT_DATA_YAML`), car le jeu de Rauf n'a qu'une étiquette par photo. Les photos de ce jeu viennent de vergers du Pakistan : quelques centaines de photos prises au Souss amélioreraient nettement le modèle.

## Prochaines étapes

1. **Recaler avec le terrain :** dates et volumes d'irrigation réels de 5 à 10 exploitations pilotes, pour valider le plan d'eau et entraîner le modèle d'alerte sur de vrais épisodes de stress.
2. Contours réels des parcelles dessinés par les agriculteurs, et carte des sols pour la réserve utile.
3. Assistant relié à un modèle de langage, avec les fiches comme base de connaissances relue par un agronome.
4. API (FastAPI) et base PostGIS, comme prévu dans l'étude technique, et alertes par SMS.

## Sources et attributions

- Sentinel-2 L2A : Copernicus (ESA), Cloud-Optimized GeoTIFFs du registre AWS Open Data (`s3://sentinel-cogs`).
- Météo : NASA POWER Project (GEOS-IT, v10), Zarr sur AWS Open Data (`s3://nasa-power`) ; prévisions Open-Meteo.
- FAO-56 : Allen R. G. et al. (1998), *Crop evapotranspiration*, FAO Irrigation and Drainage Paper 56.
- Photos de feuilles : Rauf H. T. et al. (2019), *Data in Brief* 26, 104340, CC BY 4.0.

Les recommandations du prototype sont des aides à la décision : elles doivent être validées par un agronome avant tout usage réel.
