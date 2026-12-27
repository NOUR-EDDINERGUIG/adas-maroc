from collections import Counter
from pathlib import Path
import cv2
from ultralytics import YOLO

ids = {nom: i for i, nom in YOLO("models/panneaux_maroc.pt").names.items()}
vitesse = YOLO("models/vitesse_cls.pt")
# numéro dans data.yaml -> nom dans le modèle
CARTE = {
    1: "roundabout", 2: "parking", 8: "roadworks", 10: "keep-right",
    12: "crossroads", 13: "yield", 16: "pedestrians-crossing", 17: "children",
    18: "no-heavy-goods-vehicles", 19: "no-overtaking", 20: "no-u-turn",
    21: "no-right-turn", 22: "no-left-turn", 23: "curve-right",
    24: "curve-left", 26: "no-parking", 28: "stop",
    32: "double-curve-first-right", 34: "no-entry", 35: "height-limit",
    40: "road-bump", 41: "go-straight", 43: "no-stopping",
    51: "other-danger", 52: "keep-left", 53: "bicycles-only",

    60: "road-bump", 61: "end-of-speed-limit-zone",
}

for partie in ("train", "val"):
    sortie = Path("enrichi") / partie
    (sortie / "images").mkdir(parents=True, exist_ok=True)
    (sortie / "labels").mkdir(parents=True, exist_ok=True)
    compte = Counter()
    for f in Path(partie, "labels").glob("*.txt"):
        trouves = list(Path(partie, "images").glob(f.stem + ".*"))
        image = cv2.imread(str(trouves[0])) if trouves else None
        if image is None:
            continue
        h, w = image.shape[:2]
        garder, masquer = [], []
        for ligne in f.read_text().splitlines():

            if not ligne.strip():
                continue
            c, x, y, bw, bh = ligne.split()[:5]
            nom = CARTE.get(int(c))
            if int(c) == 27:
                xc, yc, wb, hb = map(float, (x, y, bw, bh))
                crop = image[max(0, int((yc - hb * 0.58) * h)):int((yc + hb * 0.58) * h),
                             max(0, int((xc - wb * 0.58) * w)):int((xc + wb * 0.58) * w)]
                if crop.size:
                    r = vitesse(crop, imgsz=96, verbose=False)[0]
                    classe = f"maximum-speed-limit-{r.names[int(r.probs.top1)]}"
                    if float(r.probs.top1conf) >= 0.9 and classe in ids:
                        nom = classe
            if nom:
                garder.append(f"{ids[nom]} {x} {y} {bw} {bh}")
                compte[nom] += 1
            else:
                masquer.append(tuple(map(float, (x, y, bw, bh))))
        if not garder:
            continue
        for x, y, bw, bh in masquer:
            cv2.rectangle(image, (int((x - bw / 2) * w), int((y - bh / 2) * h)),
                          (int((x + bw / 2) * w), int((y + bh / 2) * h)),
                          (114, 114, 114), -1)
        cv2.imwrite(str(sortie / "images" / f"{f.stem}.jpg"), image)

        (sortie / "labels" / f"{f.stem}.txt").write_text("\n".join(garder))
    print(partie, dict(compte))