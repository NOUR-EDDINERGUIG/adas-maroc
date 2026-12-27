"""Moteur de détection ADAS Maroc - Mode Jour (usagers, feux et panneaux marocains)."""
import gc
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
import torch

DOSSIER = Path(__file__).resolve().parent

# Classes COCO : 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck, 9=traffic light
USAGERS = [0, 1, 2, 3, 5, 7, 9]

# Couleurs BGR
ROUGE = (40, 40, 235)
ORANGE = (0, 165, 255)
VERT = (50, 205, 50)
JAUNE = (0, 230, 255)
BLEU = (235, 140, 30)

# Trapèze ajusté pour les caméras grand-angle / dashcam
ZONE = [
    (0.20, 0.98),  # Bas gauche
    (0.42, 0.72),  # Haut gauche
    (0.58, 0.72),  # Haut droit
    (0.80, 0.98),  # Bas droit
]

TRADUCTIONS = {
    "pedestrians-crossing": "Passage pieton",
    "pedestrian-crossing": "Passage pieton",
    "children": "Passage pieton ",
    "road-bump": "Ralentisseur (Dos d'ane)",
    "uneven-road": "Chaussee deformee",
    "slippery-road": "Chaussee glissante",
    "yield": "Cedez le passage",
    "stop": "Stop",
    "no-entry": "Sens interdit",
    "no-parking": "Stationnement interdit",
    "no-stopping": "Arret et stationnement interdits",
    "roundabout": "Rond-point",
    "curve-left": "Virage a gauche",
    "curve-right": "Virage a droite",
    "double-curve": "Succession de virages",
    "narrow-road": "Chaussee retrecie",
    "roadworks": "Travaux",
    "traffic-signals": "Annonce feux tricolores",
    "go-straight": "Tout droit obligatoire",
    "go-straight-or-turn-left": "Tout droit ou a gauche",
    "go-straight-or-turn-right": "Tout droit ou a droite",
    "turn-left": "Tourner a gauche",
    "turn-right": "Tourner a droite",
    "keep-right": "Contournement par la droite",
    "keep-left": "Contournement par la gauche",
    "slippery-road-surface": "Chaussee glissante",
    "end-of-speed-limit-zone": "Fin de limitation de vitesse",
    "parking": "Parking", "bicycles-only": "Piste cyclable", "crossroads": "Carrefour",
    "height-limit": "Hauteur limitee", "double-curve-first-right": "Virages (premier a droite)",
    "no-right-turn": "Interdit de tourner a droite", "no-left-turn": "Interdit de tourner a gauche",
    "other-danger": "Autre danger", "one-way-right": "Sens unique (droite)", "one-way-left": "Sens unique (gauche)",
    "no-heavy-goods-vehicles": "Interdit aux poids lourds", "pedestrians-only": "Pietons uniquement",
    "no-u-turn": "Demi-tour interdit", "no-overtaking": "Depassement interdit", "end-of-motorway": "Fin d'autoroute",
}

_memo = {
    "n": 0,
    "panneaux": {},
    "panneaux_recents": [],
    "age_panneaux": 0,
    "feu": None,
    "age": 0,
    "danger_recent": 0,
    "age_danger": 0,
    "aires_tracks": {},
}


def reinitialiser_memoire():
    _memo["n"] = 0
    _memo["panneaux"] = {}
    _memo["panneaux_recents"] = []
    _memo["age_panneaux"] = 0
    _memo["feu"] = None
    _memo["age"] = 0
    _memo["danger_recent"] = 0
    _memo["age_danger"] = 0
    _memo["aires_tracks"] = {}
    gc.collect()


def traduire(nom):
    """Traduit automatiquement tous les panneaux (y compris maximum-speed-limit-XX et speed-limit-XX)."""
    cle = nom.strip().lower().replace("_", "-")
    if cle in TRADUCTIONS:
        return TRADUCTIONS[cle]
    if "speed-limit-" in cle:
        vitesse = cle.split("speed-limit-")[-1]
        return f"Limite {vitesse} km/h"
    return nom


def ameliorer_contraste(image):
    """
    Améliore le contraste local (CLAHE) en cas de fort soleil ou contre-jour.

    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def recouvrement(b1, b2):
    """Calcule le chevauchement (IoU + inclusion) pour bloquer les boîtes imbriquées."""
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0:
        return 0.0
    aire1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    aire2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    iou = inter / float(aire1 + aire2 - inter + 1e-6)
    inclusion = inter / float(min(aire1, aire2) + 1e-6)
    return max(iou, inclusion * 0.75)


def couleur_feu(image, boite):
    """Identifie la couleur active (rouge, orange, vert) d'un boîtier de feu tricolore."""
    h, w = image.shape[:2]
    x1, y1 = max(0, int(boite[0])), max(0, int(boite[1]))
    x2, y2 = min(w, int(boite[2])), min(h, int(boite[3]))
    if x2 - x1 < 4 or y2 - y1 < 6:
        return "?"

    roi = image[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    teinte, sat, val = cv2.split(hsv)

    masque_rouge = ((teinte <= 10) | (teinte >= 170)) & (sat >= 110) & (val >= 140)
    masque_orange = (teinte >= 11) & (teinte <= 26) & (sat >= 110) & (val >= 140)
    masque_vert = (teinte >= 40) & (teinte <= 95) & (sat >= 90) & (val >= 130)

    scores = {
        "rouge": int(np.sum(masque_rouge)),
        "orange": int(np.sum(masque_orange)),
        "vert": int(np.sum(masque_vert)),
    }
    meilleur = max(scores, key=scores.get)
    return meilleur if scores[meilleur] >= 6 else "?"


def niveau_proximite(boite, zone, h, rapprochement_rapide=False):
    """Évalue le danger (0=aucun, 1=vigilance, 2=imminent) selon position ET taille réelle."""
    x1, y1, x2, y2 = boite
    cy = float(y2)
    points_bas = [
        ((x1 + x2) / 2.0, cy),
        (x1 + 0.2 * (x2 - x1), cy),
        (x1 + 0.8 * (x2 - x1), cy),
    ]

    if all(cv2.pointPolygonTest(zone, pt, False) < 0 for pt in points_bas):
        return 0

    hauteur_rel = (y2 - y1) / float(h)
    bas_rel = y2 / float(h)

    if hauteur_rel < 0.09:
        return 0

    if (bas_rel > 0.90 and hauteur_rel > 0.28) or (rapprochement_rapide and bas_rel > 0.82 and hauteur_rel > 0.18):
        return 2
    if (bas_rel > 0.80 and hauteur_rel > 0.13) or hauteur_rel > 0.20 or (rapprochement_rapide and hauteur_rel > 0.12):
        return 1
    return 0


def dessiner(image, boite, texte, couleur, decalage_y=0):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, boite)
    trait = max(2, w // 640)
    echelle = max(0.5, w / 1800)
    police = cv2.FONT_HERSHEY_DUPLEX
    cv2.rectangle(image, (x1, y1), (x2, y2), couleur, trait, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(texte, police, echelle, 1)
    tx = max(2, min(x1, w - tw - 8))
    ty = min(h - 6, max(th + 8, y1 - 4 - decalage_y))
    cv2.rectangle(image, (tx, ty - th - 6), (tx + tw + 6, ty + 4), couleur, -1)
    cv2.putText(image, texte, (tx + 3, ty - 1), police, echelle, (20, 20, 20), 1, cv2.LINE_AA)


def corriger_vitesse(image, boite, nom):
    """Corrige les confusions 120->20 et 60/80->30 en analysant les chiffres et leurs boucles."""
    cle = nom.strip().lower().replace("_", "-")
    if "speed-limit-" not in cle:
        return nom

    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, boite)
    bw, bh = x2 - x1, y2 - y1
    if bw < 28 or bh < 28:
        return nom

    roi = image[
        max(0, y1 + int(0.22 * bh)) : min(h, y2 - int(0.22 * bh)),
        max(0, x1 + int(0.18 * bw)) : min(w, x2 - int(0.18 * bw)),
    ]
    if roi.size == 0:
        return nom

    gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, masque_chiffres = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(masque_chiffres)

    rh, rw = gris.shape
    chiffres = [
        s for s in stats[1:]
        if 0.25 * rh <= s[cv2.CC_STAT_HEIGHT] <= 0.85 * rh
        and 0.04 * rw <= s[cv2.CC_STAT_WIDTH] <= 0.45 * rw
    ]

    if cle.endswith("-20") and len(chiffres) >= 3:
        return nom.replace("20", "120")

    if cle.endswith("-30") and len(chiffres) >= 2:
        contours, hierarchie = cv2.findContours(masque_chiffres, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        trous = 0
        if hierarchie is not None:
            for i, h_info in enumerate(hierarchie[0]):
                if h_info[3] != -1:
                    aire_trou = cv2.contourArea(contours[i])
                    if aire_trou >= 0.012 * (rh * rw):
                        trous += 1
        if trous == 2:
            return nom.replace("30", "60")
        if trous >= 3:
            return nom.replace("30", "80")

    return nom


def detecter_disques_vitesse(image):
    """Détecte en complément les panneaux circulaires à bordure rouge et centre blanc."""
    h, w = image.shape[:2]
    x0 = int(0.45 * w)
    y1_max = int(0.85 * h)
    roi = image[0:y1_max, x0:w]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    teinte, sat, val = cv2.split(hsv)
    masque_rouge = (((teinte <= 10) | (teinte >= 170)) & (sat >= 95) & (val >= 70)).astype(np.uint8) * 255
    masque_rouge = cv2.morphologyEx(masque_rouge, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(masque_rouge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    trouves = []
    for cnt in contours:
        aire = cv2.contourArea(cnt)
        if aire < 900 or aire > (w * h * 0.15):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        ratio = bw / float(bh)
        if not (0.80 <= ratio <= 1.25):
            continue

        perimetre = cv2.arcLength(cnt, True)
        if perimetre == 0 or (4 * np.pi * aire / (perimetre * perimetre)) < 0.65:
            continue

        cx1, cy1 = x + int(0.25 * bw), y + int(0.25 * bh)
        cx2, cy2 = x + int(0.75 * bw), y + int(0.75 * bh)
        centre_hsv = hsv[cy1:cy2, cx1:cx2]
        if centre_hsv.size == 0:
            continue
        if float(np.mean(centre_hsv[:, :, 1])) > 65 or float(np.mean(centre_hsv[:, :, 2])) < 130:
            continue

        boite = [float(x + x0), float(y), float(x + x0 + bw), float(y + bh)]
        trouves.append((boite, "Limitation de vitesse", 0.75))
    return trouves


def _est_onnx(modele):
    return str(getattr(modele, "ckpt_path", "")).lower().endswith(".onnx")

_CLS = None


def _charger_cls():
    global _CLS
    if _CLS is None:
        chemin = DOSSIER / "models" / "vitesse_cls.pt"
        _CLS = YOLO(str(chemin)) if chemin.exists() else False
    return _CLS


def lire_vitesse(image, boite):
    """Lit la valeur d'un panneau de vitesse avec le classifieur. Renvoie '60', '100'... ou None si pas sûr."""
    cls = _charger_cls()
    if not cls:
        return None
    x1, y1, x2, y2 = map(int, boite)
    m = int(0.08 * (x2 - x1))
    crop = image[max(0, y1 - m):y2 + m, max(0, x1 - m):x2 + m]
    if crop.size == 0 or min(crop.shape[:2]) < 20:
        return None
    r = cls(crop, imgsz=96, verbose=False)[0]
    conf = float(r.probs.top1conf)
    v = r.names[int(r.probs.top1)]
    if conf < 0.7:
        return None
    if v in ("100", "110", "120") and conf < 0.9:
        return None
    return v
def chercher_panneaux(image, modele, chaque):
    """Cherche les panneaux marocains (multi-échelles + zoom droit + disques rouges)."""
    if chaque == 1:
        _memo["panneaux"] = {}
        tailles = [416, 640, 1024]
        faire_zoom = True
    elif chaque >= 3:
        tailles = [640] if _memo["n"] % 3 == 0 else []
        faire_zoom = (_memo["n"] % 2 == 0)
    else:
        tailles = [(416, 640)[_memo["n"] % 2]]
        faire_zoom = True
    _memo["n"] += 1

    h, w = image.shape[:2]

    with torch.inference_mode():
        for taille in tailles:
            r = modele(image, conf=0.22, imgsz=taille, verbose=False)[0]
            _memo["panneaux"][taille] = [
                (b.xyxy[0].tolist(), modele.names[int(b.cls)], float(b.conf)) for b in r.boxes
            ]
            del r

        if faire_zoom:
            x0, y0 = int(0.35 * w), 0
            x1, y1 = w, int(0.85 * h)
            crop = image[y0:y1, x0:x1]
            r_zoom = modele(crop, conf=0.25, imgsz=640, verbose=False)[0]
            _memo["panneaux"]["zoom_droit"] = [
                (
                    [
                        b.xyxy[0][0].item() + x0,
                        b.xyxy[0][1].item() + y0,
                        b.xyxy[0][2].item() + x0,
                        b.xyxy[0][3].item() + y0,
                    ],
                    modele.names[int(b.cls)],
                    float(b.conf),
                )
                for b in r_zoom.boxes
            ]
            del r_zoom, crop

    if chaque == 1 or _memo["n"] % 3 == 0:
        _memo["panneaux"]["disques"] = detecter_disques_vitesse(image)

    tous = sorted(sum(_memo["panneaux"].values(), []), key=lambda p: -p[2])
    gardes = []
    for panneau in tous:
        x1, y1, x2, y2 = panneau[0]
        nom_panneau = panneau[1]
        nom_bas = nom_panneau.lower()
        if ("speed-limit" in nom_bas and "end-of" not in nom_bas) or nom_panneau == "Limitation de vitesse":
            v = lire_vitesse(image, panneau[0])
            if v:
                nom_panneau = f"maximum-speed-limit-{v}"
        conf_panneau = panneau[2]
        x_centre = (x1 + x2) / 2.0
        y_centre = (y1 + y2) / 2.0
        hauteur_panneau = y2 - y1

        seuil_min = 0.30 if x_centre > 0.55 * w else 0.40
        if conf_panneau < seuil_min:
            continue
        if x_centre < 0.18 * w:
            continue
        if y_centre < 0.25 * h and 0.25 * w < x_centre < 0.65 * w and hauteur_panneau < 0.14 * h:
            continue
        if nom_panneau in ("stop", "no-entry") and conf_panneau < 0.65:
            continue
        if all(recouvrement(panneau[0], g[0]) < 0.45 for g in gardes):
            gardes.append((panneau[0], nom_panneau, conf_panneau))
    return gardes


def decision(noms, danger):
    """Renvoie (niveau, consigne, couleur)."""
    if "feu rouge" in noms:
        return "stop", "ARRETEZ-VOUS : feu rouge", ROUGE
    if danger == 2:
        return "stop", "ARRETEZ-VOUS : obstacle imminent", ROUGE
    if any(p in noms for p in ("stop", "no-entry", "sens-interdit")):
        return "stop", "ARRETEZ-VOUS : panneau stop / interdit", ROUGE
    if danger == 1:
        return "ralentir", "RALENTISSEZ : vehicule devant", ORANGE
    if "feu orange" in noms:
        return "ralentir", "RALENTISSEZ : feu orange", ORANGE
    if any(p in noms for p in ("yield", "cedez-le-passage")):
        return "ralentir", "RALENTISSEZ : cedez le passage", ORANGE
    if any(p in noms for p in ("pedestrians-crossing", "pedestrian-crossing", "children", "passage-pieton")):
        return "ralentir", "RALENTISSEZ : passage pieton", ORANGE
    vitesses = [n for n in noms if ("speed-limit" in n.lower() and "end-of" not in n.lower())
                or "vitesse" in n.lower() or n.isdigit()]
    if vitesses:
        return "continuer", f"VITESSE LIMITEE : {traduire(vitesses[0])}", VERT
    if "feu vert" in noms:
        return "continuer", "CONTINUEZ : feu vert", VERT
    return "continuer", "VOIE LIBRE", VERT


def analyser(image, modele_usagers, modele_panneaux, chaque=1, taille=640):
    """Détecte et dessine en conditions de jour. Renvoie (image annotée, noms, danger)."""
    h, w = image.shape[:2]
    zone = np.array([(int(x * w), int(y * h)) for x, y in ZONE], dtype=np.int32)

    img_ia = ameliorer_contraste(image) if chaque <= 2 else image
    taille_eff = 640 if _est_onnx(modele_usagers) else min(taille, 800)

    with torch.inference_mode():
        if chaque > 1:
            usagers = modele_usagers.track(
                img_ia,
                classes=USAGERS,
                conf=0.25,
                imgsz=taille_eff,
                agnostic_nms=False,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
            )[0]
        else:
            usagers = modele_usagers(
                img_ia,
                classes=USAGERS,
                conf=0.25,
                imgsz=taille_eff,
                agnostic_nms=False,
                verbose=False,
            )[0]

        sortie = image.copy()
        danger = 0
        noms = []
        nouveaux_tracks = {}

        for b in usagers.boxes:
            boite = b.xyxy[0].tolist()
            conf = float(b.conf)
            cls_id = int(b.cls)
            cx = (boite[0] + boite[2]) / 2.0
            track_id = int(b.id[0]) if (chaque > 1 and b.id is not None) else None

            if cls_id == 9:  # Feu tricolore
                if cx < 0.25 * w:
                    continue
                couleur = couleur_feu(image, boite)
                if couleur == "?":
                    noms.append(f"feu {couleur}")
                coul_boite = {"rouge": ROUGE, "orange": ORANGE, "vert": VERT}.get(couleur, JAUNE)
                dessiner(sortie, boite, f"feu {couleur}", coul_boite)
            else:
                if cls_id == 0:
                    if conf < 0.55 or cx > 0.75 * w:
                        continue
                elif conf < 0.30 or cx > 0.85 * w:
                    continue

                aire = (boite[2] - boite[0]) * (boite[3] - boite[1])
                rapprochement_rapide = False
                if track_id is not None:
                    nouveaux_tracks[track_id] = aire
                    aire_prec = _memo["aires_tracks"].get(track_id)
                    if aire_prec and aire > aire_prec * 1.18:
                        rapprochement_rapide = True

                risque = niveau_proximite(boite, zone, h, rapprochement_rapide=rapprochement_rapide)
                danger = max(danger, risque)
                nom = usagers.names[cls_id]
                noms.append(nom)
                coul_boite = ROUGE if risque == 2 else (ORANGE if risque == 1 else JAUNE)
                etiquette = f"{nom} #{track_id} {conf:.0%}" if track_id is not None else f"{nom} {conf:.0%}"
                dessiner(sortie, boite, etiquette, coul_boite)

        if chaque > 1:
            _memo["aires_tracks"] = nouveaux_tracks
        del usagers

    panneaux_detectes = chercher_panneaux(img_ia, modele_panneaux, chaque)
    if chaque == 1:
        _memo["panneaux_recents"] = []
        _memo["age_panneaux"] = 0
        panneaux_actifs = panneaux_detectes
    elif panneaux_detectes:
        _memo["panneaux_recents"] = panneaux_detectes
        _memo["age_panneaux"] = 0
        panneaux_actifs = panneaux_detectes
    elif _memo["panneaux_recents"] and _memo["age_panneaux"] < 12:
        _memo["age_panneaux"] += 1
        panneaux_actifs = _memo["panneaux_recents"]
    else:
        panneaux_actifs = []

    for boite, nom, conf in panneaux_actifs:
        noms.append(nom)
        dessiner(sortie, boite, f"{traduire(nom)} {conf:.0%}", BLEU)

    if img_ia is not image:
        del img_ia

    if chaque == 1:
        _memo["feu"] = None
        _memo["danger_recent"] = 0
    else:
        vus = [n for n in ("feu rouge", "feu orange", "feu vert") if n in noms]
        if vus:
            _memo["feu"], _memo["age"] = vus[0], 0
        elif _memo["feu"] and _memo["age"] < 10:
            _memo["age"] += 1
            noms.append(_memo["feu"])

        if danger > 0:
            _memo["danger_recent"] = danger
            _memo["age_danger"] = 0
        elif _memo["danger_recent"] > 0 and _memo["age_danger"] < 4:
            _memo["age_danger"] += 1
            danger = _memo["danger_recent"]
        else:
            _memo["danger_recent"] = 0

    _, consigne, couleur = decision(noms, danger)
    calque = sortie.copy()
    cv2.fillPoly(calque, [zone], couleur)
    cv2.addWeighted(calque, 0.18, sortie, 0.82, 0, sortie)
    cv2.polylines(sortie, [zone], True, couleur, 2, cv2.LINE_AA)

    echelle = max(0.6, w / 1100)
    epaisseur = max(2, int(2.5 * echelle))
    (tw, th), _ = cv2.getTextSize(consigne, cv2.FONT_HERSHEY_SIMPLEX, echelle, epaisseur)
    x_txt, y_txt = w // 40, int(45 * echelle) + 15
    cv2.rectangle(sortie, (x_txt - 8, y_txt - th - 10), (x_txt + tw + 8, y_txt + 8), (20, 20, 20), -1)
    cv2.putText(sortie, consigne, (x_txt, y_txt), cv2.FONT_HERSHEY_SIMPLEX, echelle, couleur, epaisseur, cv2.LINE_AA)
    return sortie, noms, danger