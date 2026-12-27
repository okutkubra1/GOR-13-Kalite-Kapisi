import csv
import sys
from pathlib import Path

sys.path.insert(0, ".")

import cv2
import numpy as np

from src.blur import fft_high_freq_ratio, laplacian_variance, tenengrad_score
from src.exposure import exposure_metrics
from src.framing import framing_metrics
from src.preprocess import prepare_image

RAW_DIR = Path("data/raw")
LABELS_CSV = Path("data/labels.csv")
OUT_CSV = Path("data/features.csv")


def main() -> None:
    with LABELS_CSV.open("r", encoding="utf-8") as f:
        label_rows = list(csv.DictReader(f))

    out_rows = []
    for i, item in enumerate(label_rows, 1):
        surface = item["surface"]
        filename = item["filename"]
        label = item["label"]
        path = RAW_DIR / surface / filename

        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"UYARI: okunamadi -> {path}")
            continue

        gray = prepare_image(img, target_width=1024, denoise=False)
        gray_denoise = prepare_image(img, target_width=1024, denoise=True)

        exp = exposure_metrics(gray)
        frm = framing_metrics(gray)

        out_rows.append({
            "surface": surface,
            "filename": filename,
            "label": label,
            "laplacian": round(laplacian_variance(gray), 4),
            "laplacian_denoise": round(laplacian_variance(gray_denoise), 4),
            "tenengrad": round(tenengrad_score(gray), 4),
            "fft_ratio": round(fft_high_freq_ratio(gray), 6),
            "median_brightness": round(exp["median_brightness"], 2),
            "dark_clipped_ratio": round(exp["dark_clipped_ratio"], 5),
            "bright_clipped_ratio": round(exp["bright_clipped_ratio"], 5),
            "marker_found": int(frm["marker_found"]),
            "area_ratio": round(frm["area_ratio"], 5),
            "min_margin_ratio": round(frm["min_margin_ratio"], 5),
        })

        if i % 50 == 0 or i == len(label_rows):
            print(f"Islendi: {i}/{len(label_rows)}")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"\nTamamlandi -> {OUT_CSV} ({len(out_rows)} satir)")


if __name__ == "__main__":
    main()