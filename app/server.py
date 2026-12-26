"""Serveur web. Lancement : python app/server.py --model models/defauts.pt"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspector import Inspector  # noqa: E402

app = FastAPI(title="Inspection de bouteilles")
inspector = None


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static/index.html")


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), threshold: float = Form(0.25)):
    data = file.file.read(15_000_001)
    if len(data) > 15_000_000:
        raise HTTPException(413, "Image trop grande")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(400, "Image illisible")
    return inspector.analyze(img, min(0.95, max(0.05, threshold)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/defauts.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    if not Path(a.model).is_file():
        raise SystemExit(f"Modèle introuvable : {a.model} (lancez d'abord scripts/train.py)")
    inspector = Inspector(a.model, a.imgsz)
    print(f"Ouvrez http://localhost:{a.port}")
    uvicorn.run(app, host="127.0.0.1", port=a.port)
