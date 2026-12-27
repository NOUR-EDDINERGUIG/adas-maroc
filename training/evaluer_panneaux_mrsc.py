from collections import Counter
from pathlib import Path
import cv2
from ultralytics import YOLO

# code du dossier MRSC-V -> classe de vos modèles
CODES = {
    "0017": "maximum-speed-limit-40", "0028": "maximum-speed-limit-60",
    "0036": "maximum-speed-limit-80", "0114": "no-left-turn",
    "0116": "no-right-turn", "0123": "no-u-turn", "0130": "no-overtaking",
    "0135": "yield", "0142": "stop", "0150": "no-heavy-goods-vehicles",
    "0183": "no-entry", "0190": "no-stopping", "0191": "no-parking",
    "0202": "other-danger", "0203": "curve-left", "0204": "curve-right",
    "0241": "roadworks", "0244": "children", "0339": "keep-right",
    "0340": "keep-left", "0342": "roundabout", "0436": "pedestrians-crossing",
    "0444": "parking",
}
MODELES = {
    "actuel": "models/panneaux_maroc.pt",
    
}

images = [(f, CODES[f.parent.name[:4]])
          for f in Path("tests/mrsc_v/images").rglob("*")
          if f.suffix.lower() in (".png", ".jpg") and f.parent.name[:4] in CODES]
print(len(images), "panneaux testés\n")

for nom, chemin in MODELES.items():
    modele = YOLO(chemin)
    total, justes, faux, rien = Counter(), Counter(), Counter(), Counter()
    for f, vrai in images:
        image = cv2.imread(str(f))
        h, w = image.shape[:2]
        m = int(1.5 * max(h, w))  # marge grise autour du panneau
        image = cv2.copyMakeBorder(image, m, m, m, m, cv2.BORDER_CONSTANT,
                                   value=(114, 114, 114))
        boites = modele(image, imgsz=640, conf=0.3, verbose=False)[0].boxes
        total[vrai] += 1
        if len(boites) == 0:
            rien[vrai] += 1
        elif modele.names[int(boites.cls[boites.conf.argmax()])] == vrai:
            justes[vrai] += 1
        else:
            faux[vrai] += 1

    print(f"=== {nom} ===")
    for c in sorted(total):
        print(f"{c:26} justes {justes[c]:3}/{total[c]:3}  faux {faux[c]:3}  rien {rien[c]:3}")
    n = sum(total.values())
    print(f"TOTAL : {sum(justes.values())}/{n} = {100 * sum(justes.values()) / n:.1f} %\n")