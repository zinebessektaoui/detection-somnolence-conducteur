# Détection de la somnolence du conducteur à partir des yeux

Projet réalisé dans le cadre de mon Master Innovation Technologique et IA (ESEF Béni Mellal, 2025-2026).

## Objectif
Classer des images d'yeux en **ouverts** ou **fermés** avec du machine learning, comme première étape vers la détection de la somnolence d'un conducteur.

## Données
- Jeu de données public d'images d'yeux ouverts et fermés, provenant de Kaggle, organisé en deux dossiers : `Open/` et `Closed/` (environ 1 450 images).
- Les images ne sont pas publiées dans ce dépôt.

## Méthode
1. **Prétraitement (OpenCV)** : redimensionnement à 100x100, niveaux de gris, égalisation d'histogramme, flou gaussien, seuillage et détection du plus grand contour.
2. **8 caractéristiques extraites** : ratio hauteur/largeur (utilisé comme approximation de l'EAR), intensité moyenne, écart-type de l'intensité, surface, rapport largeur/hauteur, densité de contours (Canny), luminosité.
3. **Modèle** : Random Forest (Scikit-learn), 500 arbres, 85 % entraînement / 15 % test.

## Résultats
| Configuration | Accuracy |
|---|---|
| Première version (100 arbres, 80/20) | 74,2 % |
| Version finale (500 arbres, 85/15, 8 caractéristiques) | 79 % |

Précision, rappel et F1-score d'environ 0,77 à 0,81 pour chaque classe : le modèle est équilibré entre yeux ouverts et fermés.

![Importance des caractéristiques](feature_importance.png)
![Matrice de confusion](confusion_matrix.png)

## Lancer le projet
    pip install opencv-python numpy pandas scikit-learn matplotlib seaborn
    python main.py            # extraction, entraînement, évaluation
    python main.py --webcam   # puis démonstration avec la caméra (q pour quitter)


## Démonstration en temps réel
Une démonstration utilise la caméra de l'ordinateur : pour chaque image capturée, le programme extrait les 8 caractéristiques, applique le modèle et affiche le résultat à l'écran (**EYE OPEN** ou **EYE CLOSED**). Elle se lance avec `python main.py --webcam`, et la touche `q` permet de quitter.

C'est un prototype : le modèle est appliqué à l'image entière, sans détecter d'abord la zone des yeux. Il fonctionne le mieux avec un œil bien visible et bien éclairé.

## Limites
- Le ratio hauteur/largeur n'est qu'une approximation de l'EAR.
- La démonstration caméra est un prototype : elle analyse l'image entière, sans détecter d'abord les yeux.
- Détecter la somnolence demande d'analyser la fermeture des yeux dans le temps.

## Pistes d'amélioration
- Calculer un vrai EAR avec les points de repère du visage
- Tester un CNN et augmenter le jeu de données

## Auteure
Zineb Es-sektaoui
