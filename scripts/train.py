"""Entraîne YOLO26n-seg (détection + masques)."""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/yolo/data.yaml")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--batch", type=int, default=16)
a = p.parse_args()

model = YOLO("yolo26n-seg.pt")
model.train(data=str(Path(a.data).resolve()), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            project=str(Path("runs").resolve()), name="seg", exist_ok=True,
            degrees=180, flipud=0.5, fliplr=0.5, scale=0.6, mosaic=0.7,
            close_mosaic=max(1, a.epochs // 5), patience=0, plots=False)
Path("models").mkdir(exist_ok=True)
# on garde le dernier modèle : les images "val" servent de test et ne doivent pas le choisir
shutil.copy("runs/seg/weights/last.pt", "models/defauts.pt")
print("Modèle enregistré : models/defauts.pt")
