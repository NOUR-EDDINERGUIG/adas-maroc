"""Interface web légère ADAS Maroc (FastAPI + MJPEG haute qualité sans fuite mémoire).
Lancer avec :  python serveur.py
Puis ouvrir :  http://localhost:8000
"""
import gc
import shutil
import sys
import tempfile
import threading
from pathlib import Path
import os

import cv2
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adas import DOSSIER, analyser, decision, reinitialiser_memoire, traduire

app = FastAPI(title="ADAS Maroc")

_cache_modeles = {}
_verrou = threading.Lock()
_etat = {
    "consigne": "VOIE LIBRE",
    "niveau": "continuer",
    "journal": [],
    "progression": 0,
    "en_cours": False,
    "erreur": "",
}


# ==============================================================================
# 1. CHARGEMENT DES MODÈLES & FORMATAGE DES ALERTES
# ==============================================================================

def charger_modeles(nom="yolov8n.pt"):
    if nom not in _cache_modeles:
        chemin_usagers = DOSSIER / "models" / nom
        if chemin_usagers.with_suffix(".onnx").exists():
            chemin_usagers = chemin_usagers.with_suffix(".onnx")

        essai = os.environ.get("MODELE_PANNEAUX")
        if essai:
            chemin_panneaux = DOSSIER / essai
        else:
            chemin_panneaux = DOSSIER / "models/panneaux_maroc.pt"
            if chemin_panneaux.with_suffix(".onnx").exists():
                chemin_panneaux = chemin_panneaux.with_suffix(".onnx")
        print("Modèle de panneaux utilisé :", chemin_panneaux)

        _cache_modeles[nom] = (
            YOLO(chemin_usagers, task="detect"),
            YOLO(chemin_panneaux, task="detect"),
        )
    return _cache_modeles[nom]


def formater_alerte_fr(texte):
    return (
        texte.replace("pieton", "piéton")
        .replace("cedez", "cédez")
        .replace("LIMITEE", "LIMITÉE")
        .replace("limitee", "limitée")
        .replace("Virage a ", "Virage à ")
    )


def alertes_de(noms, danger, modele_panneaux):
    panneaux = set(modele_panneaux.names.values()) | {"Limitation de vitesse"}
    alertes = [f"Panneau : {formater_alerte_fr(traduire(nom))}" for nom in set(noms) & panneaux]
    _, consigne, _ = decision(noms, danger)
    if consigne != "VOIE LIBRE":
        texte = formater_alerte_fr(
            consigne.capitalize()
            .replace("Arretez", "Arrêtez")
            .replace("vehicule", "véhicule")
        )
        alertes.insert(0, texte)
    return alertes


def formater_consigne(noms, danger):
    niveau, consigne, _ = decision(noms, danger)
    texte = formater_alerte_fr(
        consigne.replace("ARRETEZ", "ARRÊTEZ").replace("vehicule", "véhicule")
    )
    return niveau, texte


# ==============================================================================
# 2. TRAITEMENT VIDÉO (STREAMING MJPEG HAUTE QUALITÉ TEMPS RÉEL)
# ==============================================================================

def generer_flux(chemin_video: str, mode: str, supprimer_source: bool = False):
    precis = mode == "precis"
    nom_mod, taille = ("yolov8s.pt", 800) if precis else ("yolov8n.pt", 640)
    modeles = charger_modeles(nom_mod)
    reinitialiser_memoire()
    gc.collect()

    video = cv2.VideoCapture(chemin_video)
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    with _verrou:
        _etat.update({
            "consigne": "VOIE LIBRE",
            "niveau": "continuer",
            "en_cours": True,
            "journal": [],
            "progression": 0,
            "erreur": "",
        })

    numero = 0
    journal = []
    derniere_vue = {}
    suite = {}

    try:
        while True:
            with _verrou:
                if not _etat["en_cours"]:
                    break
            ok, image = video.read()
            if not ok:
                break
            numero += 1

            # Conserve la haute définition jusqu'à 1080p (1920px max)
            if image.shape[1] > 1920:
                nouvelle_h = int(image.shape[0] * (1920.0 / image.shape[1]))
                image = cv2.resize(image, (1920, nouvelle_h), interpolation=cv2.INTER_AREA)

            sortie, noms, danger = analyser(
                image,
                *modeles,
                chaque=2 if precis else 3,
                taille=taille,
            )

            niveau, consigne = formater_consigne(noms, danger)
            instant = numero / fps
            presentes = alertes_de(noms, danger, modeles[1])
            suite = {alerte: suite.get(alerte, 0) + 1 for alerte in presentes}
            for alerte in presentes:
                minimum = 1 if alerte.startswith("Panneau") else 2
                if suite[alerte] < minimum:
                    continue
                if instant - derniere_vue.get(alerte, -10) > 2.5:
                    journal.insert(0, f"{int(instant // 60):02d}:{int(instant % 60):02d}  {alerte}")
                derniere_vue[alerte] = instant

            with _verrou:
                _etat["consigne"] = consigne
                _etat["niveau"] = niveau
                _etat["journal"] = journal[:15]
                if total_frames > 0:
                    _etat["progression"] = min(100, int(numero * 100 / total_frames))

            if numero % 2 == 1 or danger > 0:
                # Qualité JPEG 94 pour une netteté maximale sans flou de compression
                _, jpg = cv2.imencode(".jpg", sortie, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"

            del image, sortie
            if numero % 20 == 0:
                gc.collect()
    finally:
        video.release()
        if supprimer_source:
            Path(chemin_video).unlink(missing_ok=True)
        gc.collect()

        with _verrou:
            _etat["en_cours"] = False
            if numero:
                _etat["progression"] = 100
            else:
                _etat["erreur"] = "Impossible de lire cette vidéo"


# ==============================================================================
# 3. ROUTES API FASTAPI
# ==============================================================================

@app.get("/etat")
def lire_etat():
    with _verrou:
        return JSONResponse(dict(_etat))


@app.post("/arreter")
def stopper():
    with _verrou:
        _etat["en_cours"] = False
    return {"ok": True}


@app.post("/upload")
async def upload(fichier: UploadFile = File(...), mode: str = Form("rapide")):
    ext = Path(fichier.filename).suffix.lower()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    shutil.copyfileobj(fichier.file, tmp)
    tmp.close()
    if ext in (".jpg", ".jpeg", ".png"):
        return {"url": f"/image_analyse?chemin={tmp.name}&mode={mode}"}
    return {"url": f"/flux_chemin?chemin={tmp.name}&mode={mode}&supprimer=1"}


@app.get("/image_analyse")
def image_analyse(chemin: str, mode: str = "rapide"):
    precis = mode == "precis"
    nom_mod, taille = ("yolov8s.pt", 800) if precis else ("yolov8n.pt", 640)
    modeles = charger_modeles(nom_mod)
    reinitialiser_memoire()
    img = cv2.imread(chemin)
    Path(chemin).unlink(missing_ok=True)
    sortie, noms, danger = analyser(img, *modeles, taille=taille)
    niveau, consigne = formater_consigne(noms, danger)
    with _verrou:
        _etat.update({
            "consigne": consigne,
            "niveau": niveau,
            "journal": alertes_de(noms, danger, modeles[1]),
            "progression": 100,
            "en_cours": False,
            "erreur": "",
        })
    _, jpg = cv2.imencode(".jpg", sortie, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return StreamingResponse(iter([jpg.tobytes()]), media_type="image/jpeg")


@app.get("/flux_local")
def flux_local(video: str, mode: str = "rapide"):
    chemin = str(DOSSIER / Path(video).name)
    return StreamingResponse(
        generer_flux(chemin, mode, supprimer_source=False),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/flux_chemin")
def flux_chemin(chemin: str, mode: str = "rapide", supprimer: int = 0):
    return StreamingResponse(
        generer_flux(chemin, mode, supprimer_source=bool(supprimer)),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ==============================================================================
# 4. INTERFACE UTILISATEUR HTML / JS
# ==============================================================================

@app.get("/", response_class=HTMLResponse)
def accueil():
    videos_locales = sorted([f.name for f in DOSSIER.glob("*.mp4")])
    options = "".join(f'<option value="{v}">{v}</option>' for v in videos_locales)
    alerte_aucune_video = (
        '<div class="alerte-warn">Aucune vidéo .mp4 trouvée dans le dossier adas-maroc.</div>'
        if not videos_locales
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ADAS Maroc — Tableau de bord</title>
<style>
  :root {{
    --bg: #09090b;
    --carte: #111114;
    --carte-2: #16161b;
    --bord: #26262c;
    --texte: #fafafa;
    --muted: #a1a1aa;
    --accent: #f59e0b;
    --rouge: #ef4444;
    --orange: #f59e0b;
    --vert: #22c55e;
    --bleu: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    min-height: 100vh;
    color: var(--texte);
    font-family: "Inter", "Geist", system-ui, -apple-system, "Segoe UI", sans-serif;
    background:
      radial-gradient(950px 420px at 85% -10%, rgba(245,158,11,0.12), transparent 60%),
      radial-gradient(700px 350px at 10% 0%, rgba(56,189,248,0.06), transparent 55%),
      var(--bg);
  }}

  .top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 14px 28px;
    border-bottom: 1px solid var(--bord);
    background: rgba(9,9,11,0.84);
    backdrop-filter: blur(10px);
    position: sticky;
    top: 0;
    z-index: 10;
  }}
  .marque {{ display: flex; align-items: center; gap: 12px; }}
  .logo {{
    width: 32px; height: 32px; border-radius: 9px;
    background: linear-gradient(135deg, #f59e0b, #ef4444);
    box-shadow: 0 0 20px rgba(245,158,11,0.32);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 13px; color: #09090b;
  }}
  h1 {{ margin: 0; font-size: 1.05rem; font-weight: 650; letter-spacing: -0.01em; }}
  h1 b {{ color: var(--accent); font-weight: 700; }}
  .sous-titre {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}

  .top-droite {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .pilule {{
    display: inline-flex; align-items: center; gap: 7px;
    font-size: 12px; font-weight: 500; color: var(--texte);
    border: 1px solid var(--bord); border-radius: 999px;
    padding: 5px 12px; background: var(--carte);
  }}
  .point-statut {{
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--muted);
  }}
  .pilule.actif .point-statut {{ background: var(--vert); box-shadow: 0 0 8px var(--vert); }}
  .pilule.termine .point-statut {{ background: var(--bleu); }}
  .pilule.arrete .point-statut {{ background: var(--orange); }}

  /* Pleine largeur pour maximiser la vidéo */
  main {{ width: 100%; max-width: 1800px; margin: 0 auto; padding: 20px 28px 40px; }}

  .carte {{
    background: var(--carte);
    border: 1px solid var(--bord);
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.25);
  }}
  .bloc-ctrl {{ display: flex; flex-direction: column; gap: 14px; margin-bottom: 20px; }}
  .ligne {{ display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }}
  .cap {{
    width: 78px; font-size: 11.5px; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--muted); font-weight: 700;
  }}
  .groupe {{
    display: inline-flex; flex-wrap: wrap;
    background: #0b0b0e; border: 1px solid var(--bord);
    border-radius: 11px; padding: 3px; gap: 3px;
  }}
  .seg {{
    position: relative; cursor: pointer; padding: 7px 14px;
    border-radius: 8px; font-size: 13.5px; color: var(--muted);
    display: flex; align-items: center; gap: 8px; transition: all .15s ease;
  }}
  .seg input {{ position: absolute; opacity: 0; pointer-events: none; }}
  .seg:has(input:checked) {{
    background: #242429; color: #fff;
    box-shadow: 0 1px 3px rgba(0,0,0,0.5);
  }}
  .hint {{ font-size: 11.5px; color: var(--muted); }}

  .ligne-source {{
    display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
    padding-top: 14px; border-top: 1px solid var(--bord);
  }}
  .ligne-source label {{
    font-size: 13.5px; color: var(--muted);
    display: flex; align-items: center; gap: 10px;
  }}
  select, input[type="file"] {{
    padding: 8px 12px; border-radius: 9px;
    border: 1px solid var(--bord); background: #0b0b0e;
    color: var(--texte); font-size: 13.5px; font-family: inherit;
  }}
  input[type="file"]::file-selector-button {{
    margin-right: 12px; border: 0; border-radius: 6px;
    padding: 5px 12px; background: #26262c; color: #fff;
    cursor: pointer; font-family: inherit;
  }}
  button {{
    padding: 9px 16px; border-radius: 9px;
    border: 1px solid var(--bord); background: var(--carte-2);
    color: var(--texte); cursor: pointer; font-size: 13.5px;
    font-weight: 500; font-family: inherit; transition: all .15s ease;
  }}
  button:hover {{ background: #222228; border-color: #3a3a44; }}
  button.primaire {{
    background: #fafafa; border-color: #fafafa;
    color: #09090b; font-weight: 650;
  }}
  button.primaire:hover {{ background: #e4e4e7; }}

  /* Grille élargie : grande zone vidéo (3.4fr) + colonne alertes compacte (1fr) */
  .grille {{
    display: grid;
    grid-template-columns: minmax(0, 3.4fr) minmax(320px, 1fr);
    gap: 22px;
    align-items: start;
  }}
  .entete-carte {{
    display: flex; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 12px;
  }}
  h3 {{
    margin: 0; font-size: 12px; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--muted); font-weight: 700;
  }}
  .meta-flux {{
    font-size: 12px; color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}

  progress {{
    appearance: none; -webkit-appearance: none;
    width: 100%; height: 6px; border: 0; border-radius: 999px;
    background: #222228; margin-bottom: 14px; display: block; overflow: hidden;
  }}
  progress::-webkit-progress-bar {{ background: #222228; }}
  progress::-webkit-progress-value {{
    background: linear-gradient(90deg, #f59e0b, #ef4444);
    transition: width .25s ease;
  }}
  progress::-moz-progress-bar {{
    background: linear-gradient(90deg, #f59e0b, #ef4444);
  }}

  .cadre-img {{
    position: relative; background: #050507;
    border: 1px solid var(--bord); border-radius: 12px;
    overflow: hidden; display: flex; justify-content: center;
    align-items: center; min-height: 540px; width: 100%;
  }}
  /* Occupe 100% de la largeur de la carte vidéo */
  .cadre-img img {{
    width: 100%;
    max-height: 76vh;
    object-fit: contain;
    display: block;
  }}
  .cadre-img img[src=""] {{ display: none; }}
  .cadre-img img.portrait {{ width: auto; max-width: 100%; height: 72vh; }}

  .vide {{
    position: absolute; inset: 0;
    display: flex; flex-direction: column; align-items: center;
    justify-content: center; gap: 12px; color: var(--muted); font-size: 14px;
    text-align: center; padding: 20px;
    background: repeating-linear-gradient(135deg, #09090b 0 14px, #0d0d10 14px 28px);
  }}
  .vide span {{
    width: 52px; height: 52px; border-radius: 50%;
    border: 1px solid var(--bord); display: flex;
    align-items: center; justify-content: center;
    font-size: 18px; color: var(--accent); background: var(--carte);
  }}
  .cadre-img:has(img:not([src=""])) .vide {{ display: none; }}

  .bandeau {{
    display: flex; align-items: center; gap: 12px;
    padding: 15px 16px; border-radius: 12px;
    font-weight: 700; margin-bottom: 14px;
    font-size: 14.5px; letter-spacing: 0.01em;
  }}
  .bandeau::before {{
    content: ""; flex: none; width: 11px; height: 11px;
    border-radius: 50%; background: currentColor;
    box-shadow: 0 0 10px currentColor;
  }}
  .stop {{
    background: rgba(239,68,68,0.14);
    border: 1px solid rgba(239,68,68,0.55); color: #fca5a5;
  }}
  .stop::before {{ animation: pouls 1s infinite; }}
  .ralentir {{
    background: rgba(245,158,11,0.14);
    border: 1px solid rgba(245,158,11,0.55); color: #fcd34d;
  }}
  .continuer {{
    background: rgba(34,197,94,0.13);
    border: 1px solid rgba(34,197,94,0.45); color: #86efac;
  }}
  @keyframes pouls {{ 50% {{ opacity: .35; }} }}

  .mini-stats {{
    display: grid; grid-template-columns: 1fr 1fr;
    gap: 10px; margin-bottom: 16px;
  }}
  .mini-carte {{
    background: #0c0c0f; border: 1px solid var(--bord);
    border-radius: 10px; padding: 10px 12px;
  }}
  .mini-label {{
    font-size: 11px; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--muted);
  }}
  .mini-val {{
    font-size: 15px; font-weight: 700; margin-top: 4px;
    font-variant-numeric: tabular-nums;
  }}

  pre {{
    white-space: pre-wrap;
    font-family: ui-monospace, "JetBrains Mono", SFMono-Regular, Menlo, monospace;
    font-size: 12.5px; line-height: 1.85; color: #e4e4e7;
    margin: 0; padding-top: 14px; border-top: 1px solid var(--bord);
    min-height: 220px;
  }}
  .alerte-warn {{
    background: rgba(245,158,11,0.12);
    border: 1px solid rgba(245,158,11,0.5);
    color: #fcd34d; padding: 10px 14px;
    border-radius: 8px; font-size: 13.5px;
  }}
  .err-fin {{
    margin-top: 14px; padding: 12px 14px; border-radius: 10px;
    background: rgba(239,68,68,0.12);
    border: 1px solid rgba(239,68,68,0.5);
    color: #fca5a5; display: none;
  }}

  @media (max-width: 960px) {{
    .grille {{ grid-template-columns: 1fr; }}
    main, .top {{ padding-left: 16px; padding-right: 16px; }}
    .cap {{ width: 100%; }}
  }}
  .cadre-img img {{ max-height: calc(100vh - 160px); }}
.cadre-img img.portrait {{ height: calc(100vh - 160px); }}
.cadre-img {{ min-height: 360px; }}
.grille {{ scroll-margin-top: 70px; }}
.cadre-img:fullscreen img {{ width: 100%; height: 100%; max-height: 100vh; }}
</style>
</head>
<body>
  <header class="top">
    <div class="marque">
      <div class="logo">MA</div>
      <div>
        <h1>ADAS <b>Maroc</b></h1>
        <div class="sous-titre">Détection usagers & panneaux routiers en temps réel</div>
      </div>
    </div>
    <div class="top-droite">
      <span id="badge_statut" class="pilule"><span class="point-statut"></span><span id="texte_statut">En attente</span></span>
      <span id="badge_mode" class="pilule">Mode : Rapide</span>
    </div>
  </header>

  <main>
    <div class="carte bloc-ctrl">
      <div class="ligne">
        <span class="cap">Mode</span>
        <div class="groupe" onchange="majBadgeMode()">
          <label class="seg"><input type="radio" name="mode" value="rapide" checked> Rapide <span class="hint">YOLOv8n · 640px</span></label>
          <label class="seg"><input type="radio" name="mode" value="precis"> Précis <span class="hint">YOLOv8s · 800px</span></label>
        </div>
      </div>

      <div class="ligne">
        <span class="cap">Source</span>
        <div class="groupe">
          <label class="seg"><input type="radio" name="source" value="dossier" checked onchange="basculerSource()"> Fichier du dossier adas-maroc <span class="hint">recommandé pour grandes vidéos</span></label>
          <label class="seg"><input type="radio" name="source" value="upload" onchange="basculerSource()"> Importer un fichier</label>
        </div>
      </div>

      <div id="zone_dossier" class="ligne-source">
        {alerte_aucune_video}
        <label>Choisissez une vidéo
          <select id="video_locale">{options}</select>
        </label>
        <button class="primaire" onclick="demarrerLocale()">Démarrer l'analyse</button>
        <button onclick="arreter()">Arrêter</button>
      </div>

      <div id="zone_upload" class="ligne-source" style="display:none;">
        <input type="file" id="fichier" accept=".jpg,.jpeg,.png,.mp4,.avi,.mov" onchange="selectionFichier()">
        <button id="btn_demarrer_upload" class="primaire" style="display:none;" onclick="demarrerUpload()">Démarrer l'analyse</button>
        <button id="btn_arreter_upload" style="display:none;" onclick="arreter()">Arrêter</button>
      </div>
    </div>

    <div class="grille">
      <div class="carte">
        <div class="entete-carte">
          <h3>Flux vidéo annoté</h3>
          <span id="label_prog" class="meta-flux">Progression : 0%</span>
          <button onclick="document.querySelector('.cadre-img').requestFullscreen()">Plein écran</button>
        </div>
        <progress id="prog" value="0" max="100"></progress>
        <div class="cadre-img">
          <div class="vide"><span>▶</span>Choisissez une source puis lancez l'analyse</div>
          <img id="flux" src="" alt="" onload="adapterPortrait(this)">
        </div>
        <div id="bloc_erreur" class="err-fin"></div>
      </div>

      <div class="carte">
        <div class="entete-carte">
          <h3>Décision & alertes</h3>
          <span id="label_source_active" class="meta-flux">Aucune source</span>
        </div>
        <div id="etat" class="bandeau continuer">VOIE LIBRE</div>

        <div class="mini-stats">
          <div class="mini-carte">
            <div class="mini-label">Niveau</div>
            <div id="val_niveau" class="mini-val">Continuer</div>
          </div>
          <div class="mini-carte">
            <div class="mini-label">Alertes journal</div>
            <div id="val_nb_alertes" class="mini-val">0</div>
          </div>
        </div>

        <h3>Journal horodaté</h3>
        <pre id="journal">Aucune alerte</pre>
      </div>
    </div>
  </main>

<script>
let timerEtat = null;
let arretDemande = false;
let fluxADemarre = false;

function majBadgeMode() {{
  const m = modeChoisi();
  document.getElementById('badge_mode').textContent = 'Mode : ' + (m === 'precis' ? 'Précis' : 'Rapide');
}}

function majStatutVisuel(texte, classe) {{
  const b = document.getElementById('badge_statut');
  b.className = 'pilule ' + (classe || '');
  document.getElementById('texte_statut').textContent = texte;
}}

function libelleNiveau(niv) {{
  if (niv === 'stop') return 'Arrêt immédiat';
  if (niv === 'ralentir') return 'Ralentir / Vigilance';
  return 'Voie libre';
}}

function demarrerPolling() {{
  document.querySelector('.grille').scrollIntoView();
  arretDemande = false;
  fluxADemarre = false;
  if (timerEtat) clearInterval(timerEtat);
  majStatutVisuel('Démarrage...', 'actif');

  timerEtat = setInterval(async () => {{
    try {{
      const r = await fetch('/etat?t=' + Date.now(), {{ cache: 'no-store' }});
      const e = await r.json();

      if (e.en_cours) {{
        fluxADemarre = true;
        majStatutVisuel('Analyse en cours', 'actif');
      }}

      const box = document.getElementById('etat');
      box.textContent = e.consigne;
      box.className = 'bandeau ' + e.niveau;

      document.getElementById('val_niveau').textContent = libelleNiveau(e.niveau);
      document.getElementById('val_nb_alertes').textContent = e.journal.length;
      document.getElementById('journal').textContent = e.journal.join('\\n') || 'Aucune alerte';
      document.getElementById('prog').value = e.progression;
      document.getElementById('label_prog').textContent = 'Progression : ' + e.progression + '%';

      if (e.erreur) {{
        document.getElementById('bloc_erreur').textContent = e.erreur;
        document.getElementById('bloc_erreur').style.display = 'block';
        majStatutVisuel('Erreur', 'arrete');
        clearInterval(timerEtat);
        return;
      }}

      // Ne stoppe le polling que si le flux avait bien démarré (évite la coupure à t=0ms)
      if (!e.en_cours && (fluxADemarre || e.progression === 100 || arretDemande)) {{
        clearInterval(timerEtat);
        if (arretDemande) {{
          majStatutVisuel('Arrêté', 'arrete');
        }} else if (e.progression === 100) {{
          majStatutVisuel('Terminé', 'termine');
        }}
      }}
    }} catch (err) {{}}
  }}, 400);
}}

function modeChoisi() {{
  return document.querySelector('input[name="mode"]:checked').value;
}}

function basculerSource() {{
  const src = document.querySelector('input[name="source"]:checked').value;
  document.getElementById('zone_dossier').style.display = (src === 'dossier') ? 'flex' : 'none';
  document.getElementById('zone_upload').style.display = (src === 'upload') ? 'flex' : 'none';
}}

function adapterPortrait(img) {{
  if (img.naturalHeight > img.naturalWidth) img.classList.add('portrait');
  else img.classList.remove('portrait');
}}

function reinitialiserAffichage(nomSource) {{
  document.getElementById('bloc_erreur').style.display = 'none';
  document.getElementById('prog').value = 0;
  document.getElementById('label_prog').textContent = 'Progression : 0%';
  document.getElementById('label_source_active').textContent = nomSource || 'Source active';
  const box = document.getElementById('etat');
  box.textContent = 'VOIE LIBRE';
  box.className = 'bandeau continuer';
  document.getElementById('val_niveau').textContent = 'Voie libre';
  document.getElementById('val_nb_alertes').textContent = '0';
  document.getElementById('journal').textContent = 'Aucune alerte';
}}

function demarrerLocale() {{
  const v = document.getElementById('video_locale').value;
  if (!v) return;
  reinitialiserAffichage(v);
  demarrerPolling();
  document.getElementById('flux').src = '/flux_local?video=' + encodeURIComponent(v) + '&mode=' + modeChoisi() + '&t=' + Date.now();
}}

function selectionFichier() {{
  const f = document.getElementById('fichier').files[0];
  if (!f) return;
  const ext = f.name.split('.').pop().toLowerCase();
  const estImage = ['jpg', 'jpeg', 'png'].includes(ext);
  document.getElementById('btn_demarrer_upload').style.display = estImage ? 'none' : 'inline-block';
  document.getElementById('btn_arreter_upload').style.display = estImage ? 'none' : 'inline-block';
  if (estImage) demarrerUpload();
}}

async function demarrerUpload() {{
  const f = document.getElementById('fichier').files[0];
  if (!f) return;
  reinitialiserAffichage(f.name);
  demarrerPolling();
  const fd = new FormData();
  fd.append('fichier', f);
  fd.append('mode', modeChoisi());
  const r = await fetch('/upload', {{ method: 'POST', body: fd }});
  const data = await r.json();
  document.getElementById('flux').src = data.url + '&t=' + Date.now();
}}

async function arreter() {{
  arretDemande = true;
  await fetch('/arreter', {{ method: 'POST' }});
  majStatutVisuel('Arrêté', 'arrete');
}}
</script>
</body>
</html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)