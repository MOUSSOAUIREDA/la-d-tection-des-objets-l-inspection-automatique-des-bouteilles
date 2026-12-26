"""Interface Streamlit. Lancement : streamlit run app/streamlit_app.py"""
import base64
import csv
import io
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspector import Inspector  # noqa: E402

st.set_page_config(page_title="Inspection de bouteilles", layout="wide")


@st.cache_resource
def load_model(path, imgsz):
    return Inspector(path, imgsz)


def decode(data_url, flag=cv2.IMREAD_COLOR):
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), flag)


def show(result, slots):
    status_box, image_box, mask_box, why_box = slots
    status = result["status"]
    label = {"defective": "DÉFECTUEUSE", "not_defective": "CONFORME"}.get(status, "Aucune bouteille")
    message = (f"**{label}** · score d'anomalie **{result['anomaly_score']:.2f}** · "
               f"type : **{result['defect_type'] or 'aucun'}**")
    box = {"defective": status_box.error, "not_defective": status_box.success}
    box.get(status, status_box.info)(message)
    image_box.image(decode(result["image"]), channels="BGR", caption="Image avec masque superposé")
    mask_box.image(decode(result["mask"], cv2.IMREAD_GRAYSCALE), caption="Masque")
    why_box.markdown("**Pourquoi ?**\n" + "\n".join(f"- {t}" for t in result["explanation"]))


def add_history(bottle, result):
    x1, y1, x2, y2 = bottle["box"]
    crop = decode(result["image"])[max(0, y1 - 30):y2 + 20, max(0, x1 - 20):x2 + 20].copy()
    st.session_state.history.append({
        "numero": len(st.session_state.history) + 1, "status": bottle["status"],
        "anomaly_score": bottle["anomaly_score"], "defect_type": bottle["defect_type"] or "",
        "explication": " ".join(bottle["explanation"]), "image": crop})


def update_tracks(tracks, result, now):
    """Une bouteille = une ligne d'historique, avec son pire résultat."""
    used = set()
    for b in result["bottles"]:
        if not b["full"]:
            continue
        x, y = (b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2
        limit = 0.9 * (b["box"][2] - b["box"][0])
        near = [(np.hypot(t["x"] - x, t["y"] - y), i) for i, t in enumerate(tracks) if i not in used]
        d, i = min(near, default=(limit, None))
        if i is None or d >= limit:
            tracks.append({"n": 0, "score": -1})
            i = len(tracks) - 1
        t = tracks[i]
        used.add(i)
        t.update(x=x, y=y, seen=now, n=t["n"] + 1)
        if b["anomaly_score"] > t["score"]:
            t.update(score=b["anomaly_score"], bottle=b, result=result)
    for t in [t for t in tracks if now - t["seen"] > 1.2]:
        if t["n"] >= 2:
            add_history(t["bottle"], t["result"])
        tracks.remove(t)


def run_video(source, inspector, threshold, live):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        st.error("Impossible d'ouvrir la vidéo ou la caméra.")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    slots = layout()
    with st.spinner("Préparation du modèle..."):
        inspector.analyze(np.zeros((480, 640, 3), np.uint8), threshold, render=False)
    speed, tracks, frame_no, start = st.empty(), [], 0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            now = time.time() - start if live else frame_no / fps
            # vidéo : on saute des images pour suivre la vitesse réelle
            if not live and frame_no / fps < time.time() - start - 0.2:
                continue
            if frame.shape[1] > 960:
                frame = cv2.resize(frame, None, fx=960 / frame.shape[1], fy=960 / frame.shape[1])
            t0 = time.time()
            result = inspector.analyze(frame, threshold)
            show(result, slots)
            update_tracks(tracks, result, now)
            speed.caption(f"{1 / max(1e-6, time.time() - t0):.1f} images/s analysables")
    finally:
        cap.release()
        for t in tracks:
            if t["n"] >= 2:
                add_history(t["bottle"], t["result"])


def layout():
    status_box = st.empty()
    left, right = st.columns([2, 1])
    return status_box, left.empty(), right.empty(), right.empty()


st.session_state.setdefault("history", [])
st.title("Inspection de bouteilles en temps réel")

with st.sidebar:
    model_path = st.text_input("Modèle", "models/defauts.pt")
    imgsz = st.select_slider("Taille d'analyse", [320, 416, 640], value=416)
    threshold = st.slider("Seuil de détection", 0.05, 0.9, 0.25, 0.05)
    mode = st.radio("Source", ["Vidéo", "Image", "Caméra"])
    if st.button("Effacer l'historique"):
        st.session_state.history = []

if not Path(model_path).is_file():
    st.warning(f"Modèle introuvable : {model_path}. Terminez d'abord l'entraînement.")
    st.stop()
inspector = load_model(model_path, imgsz)

if mode == "Vidéo":
    file = st.file_uploader("Vidéo", type=["mp4", "avi", "mov", "mkv", "webm"])
    start_clicked = st.button("Démarrer l'analyse", type="primary", disabled=file is None)
    st.button("Arrêter")  # tout clic relance la page et interrompt la boucle
    if file and start_clicked:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"video{Path(file.name).suffix}"
            path.write_bytes(file.getbuffer())
            run_video(str(path), inspector, threshold, live=False)
elif mode == "Image":
    file = st.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if file:
        img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Image illisible.")
        else:
            show(inspector.analyze(img, threshold), layout())
else:
    index = st.number_input("Numéro de la caméra", 0, 10, 0)
    start_clicked = st.button("Démarrer la caméra", type="primary")
    st.button("Arrêter")
    if start_clicked:
        run_video(int(index), inspector, threshold, live=True)

history = st.session_state.history
st.subheader("Historique des bouteilles")
if history:
    bad = sum(h["status"] == "defective" for h in history)
    a, b, c = st.columns(3)
    a.metric("Bouteilles", len(history))
    b.metric("Conformes", len(history) - bad)
    c.metric("Défectueuses", bad)
    for col, h in zip(st.columns(6), history[::-1][:6]):
        col.image(h["image"], channels="BGR",
                  caption=f"#{h['numero']} {h['defect_type'] or 'conforme'}")
    out = io.StringIO()
    writer = csv.DictWriter(out, [k for k in history[0] if k != "image"], extrasaction="ignore")
    writer.writeheader()
    writer.writerows(history)
    st.download_button("Télécharger en CSV", out.getvalue().encode("utf-8-sig"), "inspection.csv")
else:
    st.caption("Aucune bouteille enregistrée pour le moment.")