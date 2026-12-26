"""Entraîne YOLO26n sur un export Roboflow au format YOLOv8 (dossier décompressé)."""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="chemin du data.yaml de l'export")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--base", default="yolo26n.pt", help="modele de depart (ex. models/defauts_v1.pt)")
a = p.parse_args()

data = str(Path(a.data).resolve())
model = YOLO(a.base)
model.train(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            project=str(Path("runs").resolve()), name="roboflow", exist_ok=True)
Path("models").mkdir(exist_ok=True)
best = Path("runs/roboflow/weights/best.pt")
shutil.copy(best, "models/defauts.pt")
print("Modèle enregistré : models/defauts.pt")
try:  # images jamais utilisées pendant l'entraînement
    YOLO(str(best)).val(data=data, split="test", imgsz=a.imgsz)
except Exception as e:
    print("Pas d'évaluation sur un jeu de test :", e)