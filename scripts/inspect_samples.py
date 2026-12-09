import csv
import os
import sys

sys.path.insert(0, ".")

import cv2
import numpy as np

from src.blur import fft_high_freq_ratio, laplacian_variance, tenengrad_score
from src.exposure import exposure_metrics
from src.framing import framing_metrics
from src.preprocess import prepare_image

RAW_DIR = "data/raw"
OUT_CSV = "data/sample_scores.csv"


def main():
    rows = []
    print(f"{'YUZEY':10} {'DOSYA':28} {'LAP':>8} {'TEN':>9} {'FFT':>7} {'MED':>5} {'DK':>5} {'BR':>5} {'ARUCO':>6} {'MRG':>5}")
    print("-" * 98)

    for surface in sorted(os.listdir(RAW_DIR)):
        surface_dir = os.path.join(RAW_DIR, surface)
        if not os.path.isdir(surface_dir):
            continue

        for fname in sorted(os.listdir(surface_dir)):
            path = os.path.join(surface_dir, fname)
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue

            gray = prepare_image(img)
            lap = laplacian_variance(gray)
            ten = tenengrad_score(gray)
            fft = fft_high_freq_ratio(gray)
            exp = exposure_metrics(gray)
            frm = framing_metrics(gray)

            row = {
                "surface": surface,
                "filename": fname,
                "laplacian": round(lap, 2),
                "tenengrad": round(ten, 2),
                "fft_ratio": round(fft, 4),
                "median_brightness": round(exp["median_brightness"], 1),
                "dark_clipped": round(exp["dark_clipped_ratio"], 3),
                "bright_clipped": round(exp["bright_clipped_ratio"], 3),
                "marker_found": frm["marker_found"],
                "area_ratio": round(frm["area_ratio"], 4),
                "min_margin_ratio": round(frm["min_margin_ratio"], 3),
            }
            rows.append(row)
            short_name = fname[-26:]
            print(
                f"{surface:10} {short_name:28} {lap:8.1f} {ten:9.1f} {fft:7.4f} "
                f"{exp['median_brightness']:5.1f} {exp['dark_clipped_ratio']:5.2f} "
                f"{exp['bright_clipped_ratio']:5.2f} {str(frm['marker_found']):>6} {frm['min_margin_ratio']:5.3f}"
            )

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nToplam {len(rows)} fotograf olculdu -> {OUT_CSV}")


if __name__ == "__main__":
    main()