import shutil
from pathlib import Path
import cv2

shutil.copytree("enrichi", "leger/enrichi", dirs_exist_ok=True)
for f in Path("leger/enrichi").rglob("*.jpg"):
    image = cv2.imread(str(f))
    echelle = min(1, 1024 / max(image.shape[:2]))
    image = cv2.resize(image, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(f), image, [cv2.IMWRITE_JPEG_QUALITY, 85])

shutil.copy("enrichi.yaml", "leger/")
shutil.copy("models/panneaux_maroc.pt", "leger/")
shutil.make_archive("colab_leger", "zip", "leger")
print(round(Path("colab_leger.zip").stat().st_size / 1e6), "Mo")