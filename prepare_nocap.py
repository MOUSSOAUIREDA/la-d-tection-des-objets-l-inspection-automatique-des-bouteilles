"""Prepare les images de bouteilles SANS bouchon pour l'entrainement.
  annoter   : trace automatiquement les rectangles (a verifier dans 'apercu')
  fusionner : ajoute les images verifiees a l'ancien jeu
  tester    : montre ce que le modele voit sur des images
Toutes les images traitees ici doivent etre des bouteilles SANS bouchon."""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import yaml

NAMES = ["cap", "crumbled", "label", "no-cap", "not-crumbled"]
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
COLORS = {"no-cap": (0, 0, 255), "not-crumbled": (0, 170, 0), "crumbled": (0, 140, 255), "label": (255, 0, 255)}


def images(folder):
    return sorted(f for f in Path(folder).iterdir() if f.suffix.lower() in EXT)


def auto_boxes(model, img, neck_w, neck_h):
    """Retourne [(classe, x1, y1, x2, y2)] ou None si la bouteille n'est pas trouvee."""
    r = model.predict(img, imgsz=416, conf=0.15, verbose=False)[0]
    bottle, labels = None, []
    for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.int().tolist()):
        n = r.names[k]
        if n in ("not-crumbled", "crumbled") and (bottle is None or c > bottle[0]):
            bottle = (c, n, b)
        elif n == "label" and c >= 0.3:
            labels.append((c, b))
    if bottle is None:
        return None
    _, name, (x1, y1, x2, y2) = bottle
    bw, bh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    boxes = [(name, x1, y1, x2, y2),
             ("no-cap", cx - neck_w * bw / 2, y1, cx + neck_w * bw / 2, y1 + neck_h * bh)]
    inside = [b for c, b in labels if x1 <= (b[0] + b[2]) / 2 <= x2 and y1 <= (b[1] + b[3]) / 2 <= y2]
    if inside:
        boxes.append(("label", *max(inside, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))))
    return boxes


def yolo_line(cls, x1, y1, x2, y2, w, h):
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    return f"{NAMES.index(cls)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def annoter(a, model=None):
    from ultralytics import YOLO
    model = model or YOLO(a.model)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} existe deja : supprimez-le ou choisissez un autre nom")
    for d in ("images", "labels", "apercu"):
        (out / d).mkdir(parents=True)
    ok, skipped = 0, []
    for f in images(a.images):
        img = cv2.imread(str(f))
        if img is None:
            skipped.append(f.name)
            continue
        h, w = img.shape[:2]
        boxes = auto_boxes(model, img, a.neck_w, a.neck_h)
        if boxes is None:
            skipped.append(f.name)
            continue
        stem = f.stem.replace(" ", "_").replace("(", "").replace(")", "")
        cv2.imwrite(str(out / "images" / f"{stem}.jpg"), img)
        (out / "labels" / f"{stem}.txt").write_text("\n".join(yolo_line(c, *b, w, h) for c, *b in boxes))
        view = img.copy()
        for c, x1, y1, x2, y2 in boxes:
            cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[c], max(2, w // 300))
            cv2.putText(view, c, (int(x1), max(15, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 900), COLORS[c], 2)
        cv2.imwrite(str(out / "apercu" / f"{stem}.jpg"), view)
        ok += 1
    print(f"{ok} images annotees. Verifiez {out}\\apercu et SUPPRIMEZ celles ou le rectangle rouge n'entoure pas le goulot.")
    if skipped:
        print("Bouteille non trouvee (ignorees) :", ", ".join(skipped))


def fusionner(a):
    base, auto, out = Path(a.base), Path(a.auto), Path(a.out)
    if out.exists():
        sys.exit(f"{out} existe deja : choisissez un autre nom")
    shutil.copytree(base, out)
    kept = sorted(f.stem for f in (auto / "apercu").glob("*.jpg"))
    for stem in kept:
        for k in range(a.copies):
            shutil.copy(auto / "images" / f"{stem}.jpg", out / "train/images" / f"new{k}_{stem}.jpg")
            shutil.copy(auto / "labels" / f"{stem}.txt", out / "train/labels" / f"new{k}_{stem}.txt")
    cfg = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))
    cfg.update({"path": str(out.resolve()), "train": "train/images", "val": "valid/images"})
    if (out / "test/images").is_dir():
        cfg["test"] = "test/images"
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    print(f"{len(kept)} images ajoutees (x{a.copies}) dans {out}\\train. Fichier : {out}\\data.yaml")


def tester(a):
    from ultralytics import YOLO
    model = YOLO(a.model)
    files = images(a.images)
    nocap = fake = 0
    for f in files:
        r = model.predict(str(f), imgsz=416, conf=0.25, verbose=False)[0]
        found = sorted({r.names[int(k)] for k in r.boxes.cls})
        nocap += "no-cap" in found
        fake += "cap" in found
        print(f"{f.name[:45]:45} {', '.join(found) or '-'}")
    print(f"\nno-cap detecte : {nocap}/{len(files)} | bouchon invente : {fake}/{len(files)}")


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    x = s.add_parser("annoter")
    x.add_argument("--images", default="nouvelles")
    x.add_argument("--out", default="auto")
    x.add_argument("--model", default="models/defauts_v1.pt")
    x.add_argument("--neck-w", type=float, default=0.30, help="largeur du goulot / largeur de la bouteille")
    x.add_argument("--neck-h", type=float, default=0.10, help="hauteur du goulot / hauteur de la bouteille")
    y = s.add_parser("fusionner")
    y.add_argument("--auto", default="auto")
    y.add_argument("--base", default="dataset2")
    y.add_argument("--out", default="dataset3")
    y.add_argument("--copies", type=int, default=3)
    z = s.add_parser("tester")
    z.add_argument("--images", default="nouvelles_test")
    z.add_argument("--model", default="models/defauts.pt")
    a = p.parse_args()
    {"annoter": annoter, "fusionner": fusionner, "tester": tester}[a.cmd](a)


if __name__ == "__main__":
    main()