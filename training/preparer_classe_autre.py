import random
from pathlib import Path
import cv2

for partie, maximum in (("train", 600), ("val", 100)):
    source = Path(partie)
    sortie = Path("vitesse_final") / partie / "autre"
    sortie.mkdir(parents=True, exist_ok=True)
    crops = []
    for f in (source / "labels").glob("*.txt"):
        image = cv2.imread(str(source / "images" / f"{f.stem}.jpg"))
        if image is None:
            continue
        h, w = image.shape[:2]
        for ligne in f.read_text().splitlines():
            if not ligne.strip():

                continue
            c, x, y, bw, bh = map(float, ligne.split()[:5])
            if int(c) == 27:  # limitation de vitesse
                continue
            x1, x2 = int((x - bw * 0.58) * w), int((x + bw * 0.58) * w)
            y1, y2 = int((y - bh * 0.58) * h), int((y + bh * 0.58) * h)
            crop = image[max(0, y1):y2, max(0, x1):x2]
            if crop.size and min(crop.shape[:2]) >= 20:
                crops.append(cv2.resize(crop, (96, 96)))
    random.seed(0)
    for i, crop in enumerate(random.sample(crops, min(maximum, len(crops)))):
        cv2.imwrite(str(sortie / f"autre_{i:04d}.jpg"), crop)
    print(partie, min(maximum, len(crops)), "images")