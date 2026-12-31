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
| Diagnostic par photo | Détecteur YOLO11m : 12 maladies du fraisier, de la tomate et du haricot, avec application d'upload | **Réel** : mAP50 0,917 en validation, mais 1 bonne réponse sur 20 sur des photos de tomates au champ |
| Tableau de bord coopérative | Carte, synthèse, plan d'eau total, tableau des parcelles | Agrège tout ce qui précède |

## Démarrer

Le tableau de bord déjà calculé est dans `docs/` : ouvrez `docs/index.html` dans un navigateur (aucun serveur n'est nécessaire). Pour tout recalculer avec les images et la météo du jour :

```bash
pip install -r requirements.txt
python -m agrisense run            # télécharge, calcule et régénère docs/ (2 à 3 minutes)
python -m agrisense ask "Combien arroser la parcelle P12 ?"
python -m agrisense ask "شحال نسقي الليمون؟"
pytest -q
```

Pour l'application de diagnostic par photo (boîtes, maladie et confiance) :

```bash
pip install -r requirements-vision.txt
python app.py                      # puis ouvrir http://127.0.0.1:7860
python -m agrisense diagnose photo.jpg --save photo_annotee.jpg   # même chose en ligne de commande
```

Aucune clé ni compte n'est demandé pour les données satellite et météo, qui sont publiques et gratuites. Les poids du modèle photo viennent de Hugging Face (voir plus bas).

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
| `agrisense/vision.py` | Diagnostic par photo : téléchargement des poids depuis Hugging Face, détection, image annotée |
| `app.py` | Application d'upload (Gradio) : boîtes, maladie en français, confiance |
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
- **Diagnostic par photo :** modèle réel, évalué sur des photos publiques et pas encore sur des photos du Souss.

## Diagnostic par photo : détecteur YOLO11m

Un détecteur **YOLO11m** (Ultralytics, 20 millions de paramètres) a été entraîné sur Kaggle pendant 100 époques (1,47 h sur un GPU T4). Il entoure les zones malades sur une photo et nomme la maladie parmi 12 classes du fraisier, de la tomate et du haricot, des cultures maraîchères très présentes dans les serres du Souss. Il ne couvre pas encore les agrumes.

**Où sont les poids.** `best.pt` (40,5 Mo) est dans le dépôt, sous `models/best.pt`, et aussi sur Hugging Face, dans le dépôt de modèle [HTMHRQ/agrisense-yolo11m](https://huggingface.co/HTMHRQ/agrisense-yolo11m). L'application charge d'abord la copie du dépôt ; si elle manque, elle télécharge le fichier depuis Hugging Face avec `hf_hub_download` et le garde en cache. Le workflow GitHub `fetch-model` recopie le fichier depuis Hugging Face après un réentraînement (onglet Actions, *Run workflow*). Pour utiliser un autre fichier, définissez `AGRISENSE_MODEL=/chemin/vers/best.pt`.

Résultats sur le jeu de validation (1 416 images, 3 193 objets) : **précision 0,917, rappel 0,886, mAP50 0,917, mAP50-95 0,753**, 4,6 ms par image sur T4.

| Culture | Maladie (classe) | Images | Objets | Précision | Rappel | mAP50 | mAP50-95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Haricot | Tache anguleuse (`Beans_Angular_LeafSpot`) | 83 | 277 | 0,720 | 0,711 | **0,693** | 0,438 |
| Haricot | Rouille (`Beans_Rust`) | 97 | 463 | 0,823 | 0,825 | 0,873 | 0,614 |
| Fraisier | Tache anguleuse bactérienne (`Strawberry_Angular_LeafSpot`) | 166 | 193 | 0,936 | 0,902 | 0,958 | 0,762 |
| Fraisier | Anthracnose du fruit (`Strawberry_Anthracnose_Fruit_Rot`) | 47 | 85 | 0,937 | 0,881 | 0,919 | 0,713 |
| Fraisier | Brûlure des fleurs (`Strawberry_Blossom_Blight`) | 104 | 161 | 0,988 | 0,981 | 0,999 | 0,895 |
| Fraisier | Pourriture grise (`Strawberry_Gray_Mold`) | 192 | 200 | 0,937 | 0,920 | 0,939 | 0,673 |
| Fraisier | Tache commune (`Strawberry_Leaf_Spot`) | 199 | 779 | 0,930 | 0,861 | 0,927 | 0,831 |
| Fraisier | Oïdium du fruit (`Strawberry_Powdery_Mildew_Fruit`) | 77 | 151 | 0,902 | 0,793 | 0,848 | 0,687 |
| Fraisier | Oïdium des feuilles (`Strawberry_Powdery_Mildew_Leaf`) | 155 | 584 | 0,853 | 0,763 | 0,862 | 0,735 |
| Tomate | Brûlure, mildiou ou alternariose (`Tomato_Blight`) | 100 | 100 | 0,986 | 0,990 | 0,988 | 0,863 |
| Tomate | Cladosporiose (`Tomato_Leaf_Mold`) | 101 | 101 | 0,994 | 1,000 | 1,000 | 0,882 |
| Tomate | Acariens tétranyques (`Tomato_Spider_Mites`) | 99 | 99 | 0,995 | 1,000 | 1,000 | 0,946 |

**À lire avant de se fier aux chiffres :**
- **Tomate :** les trois classes sont presque parfaites, avec un seul objet par image. Ces photos ressemblent à des images de laboratoire (une feuille sur un fond uni), donc le score sur des photos prises au champ sera probablement plus bas.
- **Haricot :** ce sont les classes les plus faibles, surtout la tache anguleuse (mAP50 0,69). Plus d'images de haricot ou une augmentation plus forte aideraient le plus.
- **Terrain :** le modèle n'a pas encore vu de photos marocaines. Quelques centaines de photos prises dans les serres du Souss seraient la meilleure validation.

**Test sur photos de terrain (27 décembre 2026).** Sur 31 photos réelles du jeu PlantDoc, jamais vues à l'entraînement, le modèle ne reconnaît la bonne maladie de la tomate qu'une fois sur 20 : dans 17 cas, il annonce une maladie du fraisier ou du haricot, souvent avec une confiance de 0,6 à 0,9. Il déclenche aussi 7 fausses alertes sur 11 photos sans maladie connue. Il a appris le type de photo (laboratoire pour la tomate, terrain pour le fraisier et le haricot) plus que la maladie : les scores tomate de validation ne valent pas pour le terrain. Détails, images annotées et pistes dans [evaluation/field_test](evaluation/field_test/README.md). Les classes haricot et fraisier n'ont pas pu être testées sur des photos indépendantes.

**Test sur gros plans de feuilles (31 décembre 2026).** Sur 92 feuilles seules, le modèle reconnaît bien les maladies de la tomate sur fond uni (30 sur 32, photos PlantVillage qui ont peut-être servi à l'entraînement), mais il annonce une maladie, presque toujours de la tomate, sur les 30 feuilles qui n'en ont pas : tomates et fraisiers sains, et feuilles d'agrumes. Sur des feuilles découpées dans des photos de terrain, il a raison 2 fois sur 18. Faute de classe « saine », il ne sait pas dire qu'une feuille va bien. Détails dans [evaluation/leaf_test](evaluation/leaf_test/README.md).

Le notebook `kaggle/agrisense_leaf_disease.ipynb` reste disponible pour entraîner un second modèle, de classification des maladies des agrumes, sur le jeu public de Rauf et al. (2019).

## Prochaines étapes

1. **Recaler avec le terrain :** dates et volumes d'irrigation réels de 5 à 10 exploitations pilotes, pour valider le plan d'eau et entraîner le modèle d'alerte sur de vrais épisodes de stress.
2. Contours réels des parcelles dessinés par les agriculteurs, et carte des sols pour la réserve utile.
3. Assistant relié à un modèle de langage, avec les fiches comme base de connaissances relue par un agronome.
4. API (FastAPI) et base PostGIS, comme prévu dans l'étude technique, et alertes par SMS.

## Sources et attributions

- Sentinel-2 L2A : Copernicus (ESA), Cloud-Optimized GeoTIFFs du registre AWS Open Data (`s3://sentinel-cogs`).
- Météo : NASA POWER Project (GEOS-IT, v10), Zarr sur AWS Open Data (`s3://nasa-power`) ; prévisions Open-Meteo.
- FAO-56 : Allen R. G. et al. (1998), *Crop evapotranspiration*, FAO Irrigation and Drainage Paper 56.
- Détecteur de maladies : YOLO11m (Ultralytics) entraîné par Haitam El-Harraq, poids sur Hugging Face (`HTMHRQ/agrisense-yolo11m`).
- Notebook agrumes : Rauf H. T. et al. (2019), *Data in Brief* 26, 104340, CC BY 4.0.

Les recommandations du prototype sont des aides à la décision : elles doivent être validées par un agronome avant tout usage réel.
