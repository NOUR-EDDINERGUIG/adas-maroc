# ADAS Maroc

Système d'aide à la conduite (ADAS) en conditions de jour, adapté à la route marocaine : détection des usagers, des feux tricolores et des panneaux de signalisation marocains sur vidéo, avec une consigne de conduite en temps réel (*Continuez*, *Ralentissez*, *Arrêtez-vous*).

Le projet tourne **sur CPU** (testé sur un PC avec 8 Go de RAM, sans GPU) et s'utilise depuis une interface web locale.

![Démo](assets/demo.png)

## Fonctionnalités

- **Usagers et feux** : personnes, vélos, voitures, motos, bus, camions et feux tricolores (YOLOv8, classes COCO).
- **Couleur des feux** : rouge, orange ou vert, déterminée par analyse HSV de la boîte détectée.
- **Zone de danger** : un trapèze devant le véhicule ; le niveau de risque dépend de la position et de la taille de l'usager, et du **rapprochement rapide** (suivi ByteTrack).
- **Panneaux marocains** : détecteur dédié (multi-échelles, zoom sur le côté droit de la route, détection complémentaire des disques à bordure rouge).
- **Lecture des limitations de vitesse** : un classifieur spécialisé lit la valeur (40, 60, 80, 100, 120…) sur le panneau détecté.
- **Consigne et journal** : bandeau de décision (priorité feu rouge > obstacle imminent > panneau stop > vigilance) et journal horodaté des alertes.
- **Deux modes** : *Rapide* (YOLOv8n ONNX, 640 px) et *Précis* (YOLOv8s, 800 px).
- **Amélioration du contraste** (CLAHE) en cas de fort soleil ou de contre-jour.
- **Interface web** (FastAPI, flux MJPEG) : vidéo du dossier du projet ou import d'une image / vidéo.

## Pipeline

```
Image / vidéo
   |
   +--> YOLOv8 (COCO) ---------> usagers + feux --> couleur du feu (HSV) --> niveau de danger (zone + suivi)
   |
   +--> Détecteur de panneaux --> panneaux marocains (multi-échelles + zoom + disques rouges)
                |
                +--> si limitation de vitesse : classifieur de vitesse (crop 96 x 96) --> "Limite 60 km/h"
   |
   v
Décision (arrêt / ralentir / continuer) + journal des alertes
```

## Installation

Python 3.10 ou plus récent.

```bash
git clone https://github.com/NOUR-EDDINERGUIG/adas-maroc.git
cd adas-maroc
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

## Utilisation

```bash
python serveur.py
```

Puis ouvrir <http://localhost:8000>, choisir le mode (Rapide / Précis) et la source :

- `demo.mp4` (courte vidéo incluse), ou toute vidéo `.mp4` placée à la racine du projet ;
- ou « Importer un fichier » (image ou vidéo).

## Résultats

Évaluation sur **MRSC-V v2.2** (panneaux marocains réels, jeu *held-out* : Agadir-Marrakech, Casablanca-Rabat, Tanger, pluie). Chaque image est un panneau déjà recadré : le classifieur lit la valeur sans avoir à le localiser.

### Classifieur de vitesse : 241 / 244 = 98,8 %

Évalué sur les panneaux de limitation de vitesse réels de MRSC-V (le classifieur lit la valeur sur un panneau déjà localisé).

| Limite | 40 | 50 | 60 | 80 | 100 | 120 |
|---|---|---|---|---|---|---|
| Correct | 57 / 57 | 5 / 5 | 66 / 67 | 47 / 49 | 30 / 30 | 36 / 36 |

Sur les 3 cas non corrects : 2 abstentions (confiance trop faible, le système ne répond pas plutôt que de se tromper) et 1 seule erreur (un 80 lu 60).

## Structure du dépôt

```
adas-maroc/
├── serveur.py             # interface web (FastAPI) et flux vidéo
├── adas.py                # moteur de détection et de décision
├── demo.mp4               # courte vidéo de démonstration
├── data.yaml              # classes du jeu de données d'origine (74 classes)
├── enrichi.yaml           # classes du jeu enrichi
├── models/
│   ├── panneaux_maroc.pt / .onnx   # détecteur de panneaux marocains
│   ├── vitesse_cls.pt              # classifieur de limitation de vitesse
│   └── yolov8n.onnx                # détecteur d'usagers (mode Rapide)
├── exemples/              # images d'exemple
└── training/              # scripts de préparation et d'évaluation
```

### Scripts de `training/`

| Script | Rôle |
|---|---|
| `generer_panneaux.py` | génère un jeu synthétique de panneaux de vitesse (classification) |
| `extraire_vitesses.py` | extrait et pré-trie les panneaux de vitesse du jeu réel |
| `preparer_classe_autre.py` | construit la classe « autre » du classifieur |
| `convertir_74_vers_40.py` | convertit le jeu d'origine (74 classes) vers les classes du modèle, relit les vitesses avec le classifieur |
| `preparer_colab.py` | allège le jeu de données pour l'entraînement sur Colab |
| `compter.py` | compte les objets par classe |
| `evaluer_reel.py` | mesure la précision du classifieur sur des crops réels |
| `evaluer_panneaux_mrsc.py` | évalue le détecteur sur MRSC-V |
| `evaluer_vitesse_mrsc.py` | évalue le classifieur de vitesse sur MRSC-V |

Les scripts se lancent **depuis la racine** du projet : `python training/evaluer_vitesse_mrsc.py`.

## Données et modèles

- **Modèles inclus** : dans `models/`. Le mode *Précis* utilise `yolov8s.pt`, téléchargé automatiquement par Ultralytics au premier lancement.
- **Jeu de données d'entraînement** (panneaux marocains) : [afyfbadreddine77/moroccan-traffic-signs](https://huggingface.co/datasets/afyfbadreddine77/moroccan-traffic-signs) sur Hugging Face.
- **Jeu d'évaluation** : MRSC-V v2.2 — (lien à ajouter). À placer dans `tests/mrsc_v/` pour relancer les évaluations.
- **Vidéos complètes** (trop lourdes pour GitHub) : (lien à ajouter).

Merci aux auteurs de ces jeux de données ; leurs conditions d'utilisation s'appliquent.

## Limites et pistes d'amélioration

- Le détecteur de panneaux est faible sur certaines classes (obligations de tourner, rond-point, parking) : plus de données et de l'augmentation ciblée devraient aider.
- L'évaluation se fait sur des panneaux isolés ; une évaluation de bout en bout sur des vidéos annotées reste à faire.
- Mode jour uniquement ; la zone de danger est un trapèze fixe, calé pour des caméras grand-angle / dashcam.
- Exécution sur CPU : le mode *Précis* ne tourne pas en temps réel strict.

*Projet pédagogique : il ne constitue pas un système de sécurité routière certifié.*

## Licence

Voir le fichier [LICENSE](LICENSE).