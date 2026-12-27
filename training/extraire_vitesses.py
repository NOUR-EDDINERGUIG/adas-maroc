"""Extrait les panneaux « Limitation de Vitesse » du dataset marocain et les trie par valeur.

Étape A (sans classifieur) : crops mis à plat dans a_trier/train et a_trier/val -> tri à la main.
Étape B (avec classifieur)  : pré-tri automatique dans vitesse_reel/{train,val}/<vitesse>/ (+ 'incertain').

Usage (depuis le dossier qui contient data.yaml) :
    python extraire_vitesses.py
    python extraire_vitesses.py --classifieur runs/classify/train/weights/best.pt
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import yaml

SPLITS = {"train": "train", "val": "val", "valid": "val", "test": "val"}


def dossiers(racine, split):
    for img, lab in ((racine / split / "images", racine / split / "labels"),
                     (racine / "images" / split, racine / "labels" / split)):
        if lab.exists():
            return img, lab
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--racine", default=".")
    ap.add_argument("--classifieur", default=None)
    ap.add_argument("--seuil", type=float, default=0.6)
    a = ap.parse_args()
    racine = Path(a.racine)
    noms = yaml.safe_load(open(racine / "data.yaml", encoding="utf-8"))["names"]
    noms = [noms[k] for k in sorted(noms)] if isinstance(noms, dict) else list(noms)
    ids = [i for i, n in enumerate(noms) if "limitation" in n.lower() and "vitesse" in n.lower() and "fin" not in n.lower()]
    print("Classe(s) utilisée(s) :", [(i, noms[i]) for i in ids])
    if not ids:
        raise SystemExit("Aucune classe 'Limitation de vitesse' trouvée dans data.yaml.")

    clf = None
    if a.classifieur:
        from ultralytics import YOLO
        clf = YOLO(a.classifieur)
    sortie = Path("vitesse_reel" if clf else "a_trier")
    n, ignores = Counter(), 0
    for split in SPLITS:
        img_dir, lab_dir = dossiers(racine, split)
        if lab_dir is None:
            continue
        cible = SPLITS[split]
        for lab in lab_dir.glob("*.txt"):
            chemin = next((p for e in (".jpg", ".jpeg", ".png", ".JPG") if (p := img_dir / (lab.stem + e)).exists()), None)
            im = cv2.imread(str(chemin)) if chemin else None
            if im is None:
                continue
            H, W = im.shape[:2]
            for k, l in enumerate(lab.read_text().splitlines()):
                p = l.split()
                if len(p) < 5 or int(float(p[0])) not in ids:
                    continue
                xc, yc, w, h = float(p[1]) * W, float(p[2]) * H, float(p[3]) * W, float(p[4]) * H
                m = 0.08 * w
                crop = im[max(0, int(yc - h / 2 - m)):int(yc + h / 2 + m), max(0, int(xc - w / 2 - m)):int(xc + w / 2 + m)]
                if crop.size == 0 or min(crop.shape[:2]) < 24:
                    ignores += 1
                    continue
                crop = cv2.resize(crop, (128, 128))
                classe = ""
                if clf:
                    r = clf(crop, imgsz=96, verbose=False)[0]
                    classe = r.names[int(r.probs.top1)] if float(r.probs.top1conf) >= a.seuil else "incertain"
                dest = sortie / cible / classe
                dest.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dest / f"{split}_{lab.stem}_{k}.jpg"), crop)
                n[(cible, classe or "a_trier")] += 1
    print(f"\nCrops extraits : {dict(sorted(n.items()))}   (trop petits ignorés : {ignores})")
    print(f"Dossier de sortie : {sortie.resolve()}")


if __name__ == "__main__":
    main()