"""Convertit MVTec AD 'bottle' au format YOLO segmentation.
Classes : bottle, broken_large, broken_small, contamination.
Une partie des images défectueuses est mise de côté pour le test."""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

NAMES = ["bottle", "broken_large", "broken_small", "contamination"]


def contours(mask, min_area):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in cs if cv2.contourArea(c) >= min_area]


def bottle_contour(img):
    """Fond clair uni (cas MVTec) : la bouteille est la plus grande zone sombre."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cs = contours(m, 0.02 * m.size)
    return max(cs, key=cv2.contourArea) if cs else None


def row(cls, c, w, h):
    c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
    if len(c) < 3:
        return None
    return f"{cls} " + " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in c)


def convert(src, mask_path, cls, dst, part, name):
    img = cv2.imread(str(src))
    h, w = img.shape[:2]
    rows = []
    b = bottle_contour(img)
    if b is None:
        print("Bouteille introuvable :", src)
    else:
        rows.append(row(0, b, w, h))
    if mask_path is not None:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise SystemExit(f"Masque manquant : {mask_path}")
        rows += [row(cls, c, w, h) for c in contours((mask > 127).astype(np.uint8), 12)]
    shutil.copy(src, dst / "images" / part / f"{name}.png")
    (dst / "labels" / part / f"{name}.txt").write_text("\n".join(r for r in rows if r))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mvtec", required=True, help="dossier 'bottle' de MVTec AD")
    p.add_argument("--out", default="data/yolo")
    p.add_argument("--test-ratio", type=float, default=0.3)
    p.add_argument("--repeat", type=int, default=3, help="répétition des défauts à l'entraînement")
    a = p.parse_args()
    root, dst = Path(a.mvtec), Path(a.out)
    if not (root / "train/good").is_dir():
        raise SystemExit(f"{root}/train/good introuvable : indiquez le dossier 'bottle'")
    shutil.rmtree(dst, ignore_errors=True)
    for part in ("train", "test"):
        (dst / "images" / part).mkdir(parents=True)
        (dst / "labels" / part).mkdir(parents=True)

    rng = random.Random(0)
    for f in sorted((root / "train/good").glob("*.png")):
        convert(f, None, None, dst, "train", f"good_train_{f.stem}")
    for f in sorted((root / "test/good").glob("*.png")):
        convert(f, None, None, dst, "test", f"good_{f.stem}")
    for cls, name in enumerate(NAMES[1:], 1):
        files = sorted((root / "test" / name).glob("*.png"))
        if not files:
            raise SystemExit(f"Aucune image dans test/{name}")
        rng.shuffle(files)
        n_test = max(1, round(len(files) * a.test_ratio))
        for i, f in enumerate(files):
            m = root / "ground_truth" / name / f"{f.stem}_mask.png"
            if i < n_test:
                convert(f, m, cls, dst, "test", f"{name}_{f.stem}")
            else:
                for k in range(a.repeat):
                    convert(f, m, cls, dst, "train", f"{name}_{f.stem}_{k}")

    (dst / "data.yaml").write_text(
        f"path: {dst.resolve()}\ntrain: images/train\nval: images/test\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    for part in ("train", "test"):
        print(part, len(list((dst / "images" / part).glob("*.png"))), "images")


if __name__ == "__main__":
    main()
