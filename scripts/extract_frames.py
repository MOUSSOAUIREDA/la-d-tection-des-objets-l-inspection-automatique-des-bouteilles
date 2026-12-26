"""Extrait des images d'une video pour les annoter dans Roboflow.
Le debut de la video va dans 'train', la fin dans 'test'."""
import argparse
from pathlib import Path

import cv2

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--out", default="frames")
p.add_argument("--every", type=float, default=0.5, help="secondes entre deux images")
p.add_argument("--test-part", type=float, default=0.25, help="part finale reservee au test")
a = p.parse_args()

cap = cv2.VideoCapture(a.video)
if not cap.isOpened():
    raise SystemExit(f"Impossible d'ouvrir {a.video}")
fps = cap.get(cv2.CAP_PROP_FPS) or 25
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = max(1, round(fps * a.every))
split = int(total * (1 - a.test_part))
out = Path(a.out)
for part in ("train", "test"):
    (out / part).mkdir(parents=True, exist_ok=True)
n = {"train": 0, "test": 0}
prev = None
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % step == 0:
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 64))
        same = prev is not None and cv2.absdiff(small, prev).mean() < 2
        if not same:
            part = "train" if i < split else "test"
            cv2.imwrite(str(out / part / f"{Path(a.video).stem}_{i:06d}.jpg"), frame)
            n[part] += 1
            prev = small
    i += 1
print(f"{n['train']} images dans frames/train, {n['test']} dans frames/test")
