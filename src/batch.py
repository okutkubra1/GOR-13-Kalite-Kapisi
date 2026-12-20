import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.gate import GateThresholds, evaluate_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def list_images(folder: Path | str) -> list[Path]:
    """Klasör ve alt klasörlerdeki tüm görüntü dosyalarını sıralı listeler."""
    root = Path(folder)
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _process_one(path: Path, thresholds: GateThresholds | None, denoise: bool) -> dict:
    """Tek bir fotoğrafı diskten okur ve kalite kapısından geçirir."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR) #kullanmamızın sebebi Windows'ta dosya yolunda Türkçe karakter/boşluk olsa bile hata vermemesidir.
    if image is None:
        return {"filename": path.name, "surface": path.parent.name, "accepted": False, "reasons": "read_error", "elapsed_ms": 0.0}

    result = evaluate_image(image, thresholds=thresholds, denoise=denoise)
    m = result["metrics"]
    reason_codes = ";".join(r["code"] for r in result["reasons"])
    return {
        "surface": path.parent.name,
        "filename": path.name,
        "accepted": result["accepted"],
        "reasons": reason_codes,
        "elapsed_ms": result["elapsed_ms"],
        "laplacian": m["laplacian"],
        "tenengrad": m["tenengrad"],
        "fft_ratio": m["fft_ratio"],
        "median_brightness": m["median_brightness"],
        "dark_clipped_ratio": m["dark_clipped_ratio"],
        "bright_clipped_ratio": m["bright_clipped_ratio"],
        "marker_found": m["marker_found"],
        "area_ratio": m["area_ratio"],
        "min_margin_ratio": m["min_margin_ratio"],
    }


def process_folder(
    folder: Path | str,
    workers: int = 4,
    output_csv: Path | str | None = None,
    thresholds: GateThresholds | None = None,
    denoise: bool = False,
) -> tuple[list[dict], float]:
    """Klasördeki tüm fotoğrafları `workers` işçiyle işler; sonuçları ve toplam süreyi (sn) döndürür."""
    paths = list_images(folder)
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(lambda p: _process_one(p, thresholds, denoise), paths))

    total_seconds = time.perf_counter() - t0

    if output_csv is not None and rows:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows, total_seconds