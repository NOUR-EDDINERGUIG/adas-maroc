"""Génère un jeu de données synthétique de panneaux de limitation de vitesse (classification).

Usage :
    python generer_panneaux.py --n 600                       # 600 images par vitesse
    python generer_panneaux.py --n 600 --fonds frames/       # fonds réels (images extraites de vos vidéos)
Sortie : vitesse_cls/train/<vitesse>/*.jpg  et  vitesse_cls/val/<vitesse>/*.jpg  (96x96)
Ensuite :  yolo classify train model=yolov8n-cls.pt data=vitesse_cls imgsz=96 epochs=60
"""
import argparse
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

VITESSES = [20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
POLICES = ["arialbd.ttf", "Arial Bold.ttf", "segoeuib.ttf", "verdanab.ttf", "tahomabd.ttf",
           "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "FreeSansBold.ttf"]
D = 256  # diamètre du panneau


def polices_dispo():
    ok = []
    for nom in POLICES:
        try:
            ImageFont.truetype(nom, 40)
            ok.append(nom)
        except OSError:
            pass
    if not ok:
        raise SystemExit("Aucune police trouvée : ajoutez un .ttf gras dans POLICES.")
    return ok


def panneau(vitesse, police):
    """Disque rouge + centre blanc + chiffres noirs, fond transparent."""
    im = Image.new("RGBA", (D + 16, D + 16), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rouge = (random.randint(180, 225), random.randint(10, 40), random.randint(15, 45))
    d.ellipse((8, 8, D + 8, D + 8), fill=rouge)
    r = int(D * random.uniform(0.13, 0.17))
    d.ellipse((8 + r, 8 + r, D + 8 - r, D + 8 - r), fill=(random.randint(205, 250), random.randint(205, 250), random.randint(205, 255)))
    texte = str(vitesse)
    taille = int(D * (0.50 if len(texte) == 2 else 0.40))
    while taille > 20:
        f = ImageFont.truetype(police, taille)
        l, t, rr, b = d.textbbox((0, 0), texte, font=f)
        if rr - l <= D * 0.62 and b - t <= D * 0.46:
            break
        taille -= 4
    cx = cy = D // 2 + 8
    d.text((cx - (l + rr) / 2, cy - (t + b) / 2), texte, font=f, fill=(random.randint(5, 70), random.randint(5, 70), random.randint(5, 120)))
    return im


def fond(taille, fonds):
    if fonds:
        im = Image.open(random.choice(fonds)).convert("RGB")
        w, h = im.size
        c = random.randint(min(w, h) // 6, min(w, h) // 2)
        x, y = random.randint(0, w - c), random.randint(0, h - c)
        return im.crop((x, y, x + c, y + c)).resize((taille, taille))
    a = np.array([random.randint(60, 220) for _ in range(3)], dtype=np.float32)
    g = np.linspace(random.uniform(0.6, 1.2), random.uniform(0.6, 1.2), taille)[None, :, None]
    arr = np.clip(a * g + np.random.normal(0, 12, (taille, taille, 3)), 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def coeffs_perspective(w, h, fort=0.08):
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [(x + random.uniform(-fort, fort) * w, y + random.uniform(-fort, fort) * h) for x, y in src]
    A = []
    for (x, y), (u, v) in zip(dst, src):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
    return np.linalg.solve(np.array(A, dtype=np.float64), np.array(src, dtype=np.float64).reshape(8)).tolist()


def exemple(vitesse, polices, fonds):
    S = 320
    bg = fond(S, fonds)
    p = panneau(vitesse, random.choice(polices))
    p = p.rotate(random.uniform(-8, 8), resample=Image.BICUBIC, expand=False)
    p = p.transform(p.size, Image.PERSPECTIVE, coeffs_perspective(*p.size), Image.BICUBIC)
    k = random.uniform(0.70, 0.95) * S / p.size[0]
    p = p.resize((int(p.size[0] * k), int(p.size[1] * k)), Image.LANCZOS)
    ox = (S - p.size[0]) // 2 + random.randint(-S // 14, S // 14)
    oy = (S - p.size[1]) // 2 + random.randint(-S // 14, S // 14)
    bg.paste(p, (ox, oy), p)
    im = bg.crop((0, 0, S, S))
    # dégradations réalistes : basse résolution, flou, lumière, bruit, ombre, JPEG
    t = random.randint(14, 90)
    im = im.resize((t, t), Image.BILINEAR).resize((96, 96), Image.BICUBIC)
    im = im.filter(ImageFilter.GaussianBlur(random.uniform(0, 2.2)))
    im = ImageEnhance.Brightness(im).enhance(random.uniform(0.55, 1.4))
    im = ImageEnhance.Contrast(im).enhance(random.uniform(0.7, 1.3))
    im = ImageEnhance.Color(im).enhance(random.uniform(0.6, 1.2))
    arr = np.asarray(im, dtype=np.float32) * np.array([random.uniform(0.8, 1.15), random.uniform(0.8, 1.15), random.uniform(0.8, 1.25)])  # dominante de couleur
    if random.random() < 0.4:
        arr *= np.linspace(random.uniform(0.45, 1), 1, 96)[None, :, None]
    arr += np.random.normal(0, random.uniform(0, 8), arr.shape)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=random.randint(30, 90))
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600, help="images par vitesse")
    ap.add_argument("--fonds", default=None, help="dossier d'images de fond (optionnel)")
    ap.add_argument("--sortie", default="vitesse_cls")
    a = ap.parse_args()
    polices = polices_dispo()
    fonds = [p for p in Path(a.fonds).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")] if a.fonds else []
    for v in VITESSES:
        for i in range(a.n):
            sous = "val" if i >= int(a.n * 0.85) else "train"
            dossier = Path(a.sortie) / sous / str(v)
            dossier.mkdir(parents=True, exist_ok=True)
            exemple(v, polices, fonds).save(dossier / f"synt_{i:04d}.jpg", quality=95)
        print("vitesse", v, "ok")


if __name__ == "__main__":
    main()