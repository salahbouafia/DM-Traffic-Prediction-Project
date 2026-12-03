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

## Lancer le notebook complet (entraînement, RNN, Random Forest, simulation)
1. Installer : `pip install -r requirement.txt`
   (sur GPU NVIDIA, installer d'abord torch depuis pytorch.org)
2. Télécharger les deux jeux de données Kaggle et les mettre dans `DATA/` :
   - Traffic Prediction Dataset (fedesoriano) :
     https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset
   placer le CSV du trafic dans: `data/Traffic Prediction Dataset/`

   - Traffic Vehicles Object Detection (saumyapatel) :
     https://www.kaggle.com/datasets/saumyapatel/traffic-vehicles-object-detection
   placer dans le dossier `data/Traffic Vehicles Dataset/` (avec `images/` et `labels/`,
   sous-dossiers `train` et `val`) peuvent être décompressés ou encore en .zip.
3. Lancer Jupyter DEPUIS le dossier du projet (le notebook utilise le dossier courant) :
   `jupyter notebook`, puis ouvrir `Traffic[CNN-RNN-RF].ipynb` et « Run All ».

Aucun GPU n'est nécessaire : les modèles CNN et RNN déjà entraînés sont dans `models/`
et sont réutilisés. Le Random Forest est réentraîné en quelques minutes.
Pour tout réentraîner : mettre `RETRAIN_CNN` et `RETRAIN_RNN` à `True` (GPU conseillé).

Voici notre travail publié sur Kaggle:https://www.kaggle.com/code/salahbouafia/traffic-prediction-cnn-rnn-rf#8.-Récapitulatif-des-résultats



## Interfaces (Streamlit, Tkinter)
Deux interfaces permettent de tester les modèles sans lancer le notebook. Les modèles entraînés
(`models/`) sont réutilisés ; aucun GPU n'est nécessaire.

| Interface | Fichier | Ce qu'elle montre |
|---|---|---|
| **Streamlit** | `app_streamlit.py` | chaîne complète CNN → RNN → RF (indicateurs : cycle, verts, attente), CNN seul, résultats du notebook |
| Tkinter | `app.py` | CNN seul : boîtes de détection + nombre de véhicules |

**Chaîne complète** : vous chargez deux photos (axe principal et axe secondaire), choisissez les
carrefours et l'heure à prévoir. L'interface affiche :
1. le **CNN (YOLOv8)** : photos avec les boîtes de détection et le nombre de véhicules par type ;
2. le **RNN (LSTM)** : débit prévu pour chaque axe (courbe des 48 dernières heures + prévision) ;
3. le **Random Forest** : durée du cycle et des verts ;
4. le temps d'attente estimé, plan adaptatif vs plan fixe de 90 s.

Étapes :
1. Ouvrir un terminal dans le dossier du projet.
2. Créer et activer un environnement virtuel (une seule fois) :
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows  (Linux/macOS : source .venv/bin/activate)
   ```
3. Installer les dépendances (une seule fois) :
   ```
   pip install -r requirement.txt
   ```
4. Lancer l'interface de votre choix :
   ```
   streamlit run app_streamlit.py    # s'ouvre dans le navigateur (http://localhost:8501)
   python app.py                     # fenêtre Tkinter (CNN seul)
   ```
5. Charger les images et cliquer sur **Analyser**.

Remarques :
- Le dossier `data/` (jeu de données de trafic + images) doit être présent : il sert à l'historique du LSTM.
- Le **premier lancement de la chaîne complète entraîne le Random Forest** (environ 5 minutes) puis
  l'enregistre dans `models/rf_feux.joblib` ; les lancements suivants sont immédiats.
- `pipeline.py` contient la logique commune à l'interface Streamlit.

