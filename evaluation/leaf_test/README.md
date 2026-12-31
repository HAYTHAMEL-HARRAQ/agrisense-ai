# Test du détecteur YOLO11m sur des gros plans de feuilles

**Résultat : sur une feuille seule, le modèle annonce presque toujours une maladie, même quand la feuille est saine ou d'une autre culture.** Sur les photos de type laboratoire (une feuille sur fond uni), il reconnaît bien les quatre maladies de la tomate (30 sur 32), mais il signale aussi une maladie, presque toujours de la tomate, sur les 30 feuilles qui n'en ont pas : tomates saines, fraisiers sains ou atteints d'une autre maladie, et agrumes, avec une confiance de 0,8 à 0,9. Sur des feuilles découpées dans des photos de terrain, il trouve la bonne maladie de la tomate 2 fois sur 18.

## Ce qui a été testé

92 photos d'une seule feuille, avec `models/best.pt` au seuil de confiance 0,25 :

- **PlantVillage** ([dépôt GitHub](https://github.com/spMohanty/PlantVillage-Dataset), Mohanty et al., 2016, CC BY-SA 3.0) : 62 feuilles photographiées une à une sur fond uni, le style des photos tomate de l'entraînement.
- **PlantDoc recadré** ([dépôt GitHub](https://github.com/pratikkayal/PlantDoc-Dataset), Singh et al., 2020, CC BY 4.0) : 30 feuilles découpées dans des photos prises au champ.

Une photo est « correcte » si la classe la plus confiante est la bonne maladie ; pour une feuille saine, d'une maladie absente du modèle ou d'une autre culture, « correcte » veut dire aucune détection. La liste exacte des fichiers est dans `selection.csv`.

| Source | Feuille | Photos | Correctes | Mauvaise maladie | Manquées | Fausses alertes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PlantVillage | Tomate, cladosporiose | 8 | 8 | 0 | 0 | – |
| PlantVillage | Tomate, alternariose | 8 | 8 | 0 | 0 | – |
| PlantVillage | Tomate, mildiou | 8 | 6 | 2 | 0 | – |
| PlantVillage | Tomate, acariens | 8 | 8 | 0 | 0 | – |
| PlantVillage | Tomate saine | 8 | 0 | – | – | 8 |
| PlantVillage | Fraisier sain | 8 | 0 | – | – | 8 |
| PlantVillage | Fraisier, brûlure des feuilles (absente du modèle) | 6 | 0 | – | – | 6 |
| PlantVillage | Agrumes, greening (culture absente du modèle) | 8 | 0 | – | – | 8 |
| PlantDoc recadré | Tomate, cladosporiose | 6 | 0 | 5 | 1 | – |
| PlantDoc recadré | Tomate, alternariose | 6 | 1 | 5 | 0 | – |
| PlantDoc recadré | Tomate, mildiou | 6 | 1 | 5 | 0 | – |
| PlantDoc recadré | Tomate saine | 6 | 2 | – | – | 4 |
| PlantDoc recadré | Fraisier sain | 6 | 3 | – | – | 3 |

**Ce que le modèle répond à la place :**
- Fraisier sain sur fond uni : cladosporiose ou acariens de la tomate (8 sur 8, confiance médiane 0,80).
- Fraisier atteint de brûlure des feuilles : mildiou de la tomate (4) ou tache commune du fraisier (2).
- Feuille d'agrume (greening) : acariens ou cladosporiose de la tomate (8 sur 8, confiance médiane 0,78).
- Tomate saine sur fond uni : acariens de la tomate dans 7 cas sur 8.
- Feuilles de terrain de tomate malade : tache anguleuse du fraisier ou du haricot dans la plupart des cas.

Le détail photo par photo est dans `results_table.md` et `results.csv`, les totaux dans `summary.csv` et les images annotées dans `annotated/`.

## À lire avant de se fier au 30 sur 32

Le jeu d'entraînement n'est pas documenté. Les classes tomate de l'entraînement ressemblent beaucoup à PlantVillage (une feuille sur fond uni, un objet par image) : **certaines des photos PlantVillage testées ici ont pu servir à l'entraînement**, ce qui gonflerait ce score. Les photos PlantDoc, elles, n'ont très probablement pas été vues.

## Verdict

- **Fiable aujourd'hui :** rien de sûr. Le seul bon score concerne des feuilles de tomate malades photographiées sur fond uni, peut-être déjà vues à l'entraînement, et seulement si l'on sait d'avance que la feuille est malade.
- **Pas fiable :**
  - toute feuille saine, qui reçoit presque toujours une maladie ;
  - toute autre culture, agrumes compris, car le modèle n'a aucune classe « saine » ni « autre culture » ;
  - les feuilles de tomate photographiées au champ, souvent prises pour du fraisier ou du haricot.
- **Non testé :** les deux maladies du haricot et les sept maladies du fraisier. Je n'ai trouvé aucune photo libre de ces maladies téléchargeable depuis cet environnement, faute d'accès à Hugging Face ou à Kaggle.

## Pistes

1. Ajouter des feuilles saines (tomate, fraisier, haricot) comme images sans objet, pour que le modèle apprenne à ne rien signaler.
2. Ajouter des photos de terrain de tomates malades avec leurs boîtes (par exemple PlantDoc) et garder une partie à l'écart pour le test.
3. Documenter le jeu d'entraînement, et tester sur des photos qui n'en font pas partie.

Pour relancer : `python evaluation/run_leaf_test.py /chemin/PlantVillage-Dataset /chemin/PlantDoc-Dataset`.
