from collections import Counter, defaultdict
from pathlib import Path
from ultralytics import YOLO

modele = YOLO("models/vitesse_cls.pt")
racine = Path("tests/mrsc_v")
resultats = defaultdict(Counter)

for f in racine.rglob("*"):
    if f.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        continue
    r = modele(str(f), imgsz=96, verbose=False)[0]
    valeur = r.names[int(r.probs.top1)]
    seuil = 0.9 if valeur in ("100", "110", "120") else 0.7
    reponse = valeur if float(r.probs.top1conf) >= seuil else "incertain"
    resultats[str(f.parent.relative_to(racine))][reponse] += 1

for dossier, compte in sorted(resultats.items()):
    print(f"{dossier} : {dict(compte)}")