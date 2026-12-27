"""Mesure la précision d'un classifieur sur des crops RÉELS déjà triés (un dossier par vitesse).

Usage : python evaluer_reel.py runs/classify/train-2/weights/best.pt vitesse_reel/train
"""
import sys
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

modele, dossier = YOLO(sys.argv[1]), Path(sys.argv[2])
ok = total = 0
erreurs = Counter()
for d in sorted(p for p in dossier.iterdir() if p.is_dir()):
    for f in d.glob("*.jpg"):
        r = modele(str(f), imgsz=96, verbose=False)[0]
        pred = r.names[int(r.probs.top1)]
        total += 1
        ok += pred == d.name
        if pred != d.name:
            erreurs[(d.name, pred)] += 1
print(f"Précision sur {total} images réelles : {ok}/{total} = {100 * ok / max(total, 1):.1f} %")
print("Erreurs les plus fréquentes :")
for (vrai, pred), n in erreurs.most_common(15):
    print(f"  vrai {vrai} -> prédit {pred} : {n}")