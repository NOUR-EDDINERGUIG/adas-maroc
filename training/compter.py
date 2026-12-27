from collections import Counter
from pathlib import Path
import yaml

noms = yaml.safe_load(Path("data.yaml").read_text(encoding="utf-8"))["names"]
dossiers = {"train": ["train"], "val": ["val", "valid"], "test": ["test"]}
comptes = {}

for partie, candidats in dossiers.items():
    fichiers = [f for d in candidats for f in Path(d, "labels").rglob("*.txt")]
    comptes[partie] = Counter(
        int(ligne.split()[0])
        for f in fichiers
        for ligne in f.read_text().splitlines() if ligne.strip()
    )
    print(f"{partie} : {len(fichiers)} fichiers d'annotations")

print("\n id  train   val  test  nom")
for i, nom in enumerate(noms):
    print(f"{i:3} {comptes['train'][i]:6} {comptes['val'][i]:5} {comptes['test'][i]:5}  {nom[:60]}")

absentes = [i for i in range(len(noms)) if comptes["train"][i] == 0]
print(f"\nClasses présentes dans train : {len(noms) - len(absentes)} / {len(noms)}")
print("Absentes de train :", absentes)