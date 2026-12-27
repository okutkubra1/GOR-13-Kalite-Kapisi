import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")

import cv2
import numpy as np

from src.batch import list_images

RAW_DIR = Path("data/raw")
LABELS_CSV = Path("data/labels.csv")

KEY_MAP = {
    ord("1"): "iyi",
    ord("2"): "bulanik",
    ord("3"): "pozlama",
    ord("4"): "kadraj",
    ord("5"): "sinirda",
}


def load_labels() -> dict[tuple[str, str], str]:
    """Daha önce kaydedilmiş etiketleri yükler."""
    labels: dict[tuple[str, str], str] = {}
    if not LABELS_CSV.exists():
        return labels
    with LABELS_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[(row["surface"], row["filename"])] = row["label"]
    return labels


def save_labels(paths: list[Path], labels: dict[tuple[str, str], str]) -> None:
    """Mevcut etiketleri data/labels.csv dosyasına kaydeder."""
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with LABELS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["surface", "filename", "label"])
        writer.writeheader()
        for p in paths:
            key = (p.parent.name, p.name)
            if key in labels:
                writer.writerow({"surface": key[0], "filename": key[1], "label": labels[key]})


def fit_to_box(img: np.ndarray, max_w: int = 900, max_h: int = 650) -> np.ndarray:
    """Fotoğrafı ekrana rahat sığacak şekilde küçültür."""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def main() -> None:
    paths = list_images(RAW_DIR)
    labels = load_labels()

    # İlk etiketsiz fotoğraftan başla
    idx = 0
    while idx < len(paths) and (paths[idx].parent.name, paths[idx].name) in labels:
        idx += 1

    print(f"Toplam fotograf: {len(paths)} | Etiketlenmis: {len(labels)} | Kalan: {len(paths) - len(labels)}")
    print("Tuslar: [1]=iyi  [2]=bulanik  [3]=pozlama  [4]=kadraj  [5]=sinirda  [B]=geri  [Q]=cik")

    win = "GOR-13 Etiketleme Araci"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    while 0 <= idx < len(paths):
        p = paths[idx]
        key = (p.parent.name, p.name)
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            idx += 1
            continue

        view = fit_to_box(img)
        counts = Counter(labels.values())
        header = np.zeros((62, view.shape[1], 3), dtype=np.uint8)
        cur_lbl = labels.get(key, "---")

        line1 = f"[{idx + 1}/{len(paths)}] {key[0]} | Mevcut: {cur_lbl} | iyi:{counts['iyi']} bul:{counts['bulanik']} poz:{counts['pozlama']} kad:{counts['kadraj']} sin:{counts['sinirda']}"
        line2 = "[1] iyi   [2] bulanik   [3] pozlama   [4] kadraj   [5] sinirda   [B] geri   [Q] cik"
        cv2.putText(header, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(header, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(win, np.vstack([header, view]))
        k = cv2.waitKey(0) & 0xFF

        if k in KEY_MAP:
            labels[key] = KEY_MAP[k]
            save_labels(paths, labels)
            idx += 1
        elif k in (ord("b"), ord("B"), 8):  # B veya Backspace
            idx = max(0, idx - 1)
        elif k in (ord("q"), ord("Q"), 27):  # Q veya ESC
            break

    cv2.destroyAllWindows()
    save_labels(paths, labels)
    print("\nKaydedildi ->", LABELS_CSV)
    print("Dagilim:", dict(Counter(labels.values())))


if __name__ == "__main__":
    main()