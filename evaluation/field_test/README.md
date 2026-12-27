# Test du détecteur YOLO11m sur des photos prises au champ

**Résultat : hors des photos de laboratoire, le modèle ne reconnaît pas les maladies de la tomate.** Sur 20 photos de tomates malades prises en situation réelle, il donne la bonne maladie une seule fois. Dans 17 cas, il annonce une maladie du fraisier ou du haricot, le plus souvent la « tache anguleuse », souvent avec une confiance de 0,6 à 0,9. Sur 11 photos sans maladie connue du modèle, il déclenche 7 fausses alertes.

## Ce qui a été testé

- **Photos :** 31 images du jeu [PlantDoc](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) (Singh et al., 2020, licence CC BY 4.0). Ce sont des photos de terrain collectées sur le web : plusieurs feuilles, fonds variés, lumière naturelle. Le modèle n'a pas été entraîné sur ce jeu. La liste exacte est dans `selection.csv`.
- **Réglage :** `models/best.pt`, seuil de confiance 0,25.
- **Lecture :** une photo est « correcte » si la classe la plus confiante est la bonne maladie ; pour une feuille saine ou une maladie absente du modèle, « correcte » veut dire aucune détection.

| Vraie situation (PlantDoc) | Classe attendue du modèle | Photos | Correctes | Manquées | Mauvaise maladie / fausse alerte |
| --- | --- | ---: | ---: | ---: | ---: |
| Tomate, cladosporiose (*leaf mold*) | Tomato_Leaf_Mold | 6 | 0 | 1 | 5 |
| Tomate, alternariose (*early blight*) | Tomato_Blight | 6 | 0 | 0 | 6 |
| Tomate, mildiou (*late blight*) | Tomato_Blight | 6 | 1 | 1 | 4 |
| Tomate, acariens tétranyques | Tomato_Spider_Mites | 2 | 0 | 0 | 2 |
| Tomate, septoriose (absente du modèle) | aucune détection | 3 | 0 | – | 3 |
| Tomate, feuille saine | aucune détection | 4 | 2 | – | 2 |
| Fraisier, feuille saine | aucune détection | 4 | 2 | – | 2 |
| **Total** | | **31** | **5** | **2** | **24** |

Classes données en tête sur les 31 photos : tache anguleuse du fraisier 11 fois, tache anguleuse du haricot 8 fois, mildiou/alternariose de la tomate 1 fois seulement. Le détail photo par photo est dans `results_table.md` et `results.csv`, et les images annotées dans `annotated/`.

## Ce que cela veut dire

Le modèle semble avoir appris le *type de photo* plus que la maladie. Les classes tomate de l'entraînement sont des photos de laboratoire (une feuille sur fond uni), alors que les classes fraisier et haricot sont des photos de terrain. Face à une vraie photo de tomate au champ, il choisit donc une classe « de terrain », c'est-à-dire fraisier ou haricot. Les scores de validation de 0,99 à 1,0 pour la tomate ne disent rien de son comportement réel.

**Pistes, par ordre d'impact :**
1. Ajouter des photos de tomates malades prises au champ, par exemple la partie tomate de PlantDoc, puis réentraîner et tester sur des photos jamais vues.
2. Ajouter des photos de feuilles saines (tomate, fraisier, haricot) pour apprendre au modèle à ne rien signaler.
3. Envisager un modèle par culture, ou une étape qui reconnaît d'abord la culture, pour éviter qu'une feuille de tomate soit classée en maladie du fraisier.

## Limites de ce test

- **Haricot et maladies du fraisier non testés :** je n'ai pas pu joindre de photos de terrain libres de droits pour ces classes depuis cet environnement. Leurs scores de validation viennent probablement déjà de photos de terrain, mais ils restent à vérifier sur des images indépendantes.
- **Petit échantillon :** 31 photos donnent une tendance nette, pas une mesure précise.
- **Étiquettes PlantDoc imparfaites :** l'image 30 (acariens) est en fait un montage de plusieurs maladies.
- Pour relancer : `python evaluation/run_field_test.py /chemin/vers/PlantDoc-Object-Detection-Dataset`.

Images : PlantDoc, Singh D., Jain N., Jain P., Kayal P., Kumawat S., Batra N. (2020), *PlantDoc: A Dataset for Visual Plant Disease Detection*, CoDS-COMAD, CC BY 4.0. Les images annotées sont réduites et portent les détections du modèle.
