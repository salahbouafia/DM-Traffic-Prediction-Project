# DM project
# Optimisation du trafic urbain & régulation des feux
CNN (YOLOv8) + RNN (LSTM) + Random Forest, avec simulation du temps d'attente.

## Résultats (exécution Kaggle, GPU T4)
| Modèle | Score principal |
|---|---|
| CNN | précision du comptage 88,8 %, mAP@50 0,818 |
| RNN | R² 0,976, erreur 2,64 véhicules/h |
| Random Forest | R² 0,977 (cycle), 0,980 (vert) |
| Temps d'attente simulé | −59,2 % vs plan fixe par heure, −75,5 % vs plan naïf |

Le notebook contient déjà toutes les sorties : il se lit directement sur GitHub.

## Lancer le projet
1. Installer : `pip install -r requirements.txt`
   (sur GPU NVIDIA, installer d'abord torch depuis pytorch.org)
2. Télécharger les deux jeux de données Kaggle et les mettre dans `DATA/` :
   - Traffic Prediction Dataset (fedesoriano) :
     https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset
   - Traffic Vehicles Object Detection (saumyapatel) :
     https://www.kaggle.com/datasets/saumyapatel/traffic-vehicles-object-detection
   Le CSV du trafic et le dossier `Traffic Dataset/` (avec `images/` et `labels/`,
   sous-dossiers `train` et `val`) peuvent être décompressés ou encore en .zip.
3. Lancer Jupyter DEPUIS le dossier du projet (le notebook utilise le dossier courant) :
   `jupyter notebook`, puis ouvrir `Traffic_CNN-RNN-RF.ipynb` et « Run All ».

Aucun GPU n'est nécessaire : les modèles CNN et RNN déjà entraînés sont dans `models/`
et sont réutilisés. Le Random Forest est réentraîné en quelques minutes.
Pour tout réentraîner : mettre `RETRAIN_CNN` et `RETRAIN_RNN` à `True` (GPU conseillé).

Voici notre travail publié sur Kaggle:https://www.kaggle.com/code/salahbouafia/traffic-prediction-cnn-rnn-rf#8.-Récapitulatif-des-résultats

