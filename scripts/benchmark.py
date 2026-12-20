import csv
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, ".")

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.batch import list_images, process_folder
from src.gate import evaluate_image

RAW_DIR = Path("data/raw")
OUT_CSV = Path("data/benchmark_results.csv")
OUT_PNG = Path("data/speedup_chart.png")
WORKER_COUNTS = [1, 2, 4, 8]
REPEATS = 3


def measure_single_latency(paths: list[Path], limit: int = 100, warmup: int = 5) -> tuple[float, float]:
    """İlk `warmup` fotoğrafı ısınma sayıp atarak ortanca ve p95 karar süresini (ms) ölçer."""
    sample = paths[:limit]
    times_ms: list[float] = []
    for p in sample:
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        res = evaluate_image(img)
        times_ms.append(res["elapsed_ms"])

    measured = times_ms[warmup:] if len(times_ms) > warmup else times_ms
    median_ms = float(np.median(measured))
    p95_ms = float(np.percentile(measured, 95))
    return round(median_ms, 2), round(p95_ms, 2)


def run_worker_sweep(folder: Path, cv_threads: int | None) -> list[dict]:
    """1, 2, 4 ve 8 işçiyle 3'er kez toplu işlem yapıp hızlanmayı hesaplar."""
    mode = "opencv_default" if cv_threads is None else f"opencv_threads_{cv_threads}"
    if cv_threads is not None:
        cv2.setNumThreads(cv_threads)

    results = []
    base_time = None
    for w in WORKER_COUNTS:
        runs = []
        for _ in range(REPEATS):
            _, sec = process_folder(folder, workers=w)
            runs.append(sec)
        mean_sec = statistics.mean(runs)
        if base_time is None:
            base_time = mean_sec
        speedup = base_time / mean_sec
        results.append({
            "mode": mode,
            "workers": w,
            "mean_seconds": round(mean_sec, 3),
            "min_seconds": round(min(runs), 3),
            "max_seconds": round(max(runs), 3),
            "speedup": round(speedup, 2),
        })
        print(f"  [{mode:16}] workers={w} | ort={mean_sec:6.3f}s | hizlanma={speedup:.2f}x")
    return results


def plot_speedup(rows: list[dict], cpu_count: int, n_images: int) -> None:
    """Rapor ve poster için 300 dpi hızlanma grafiği çizer."""
    plt.figure(figsize=(7, 4.5), dpi=300)
    for mode, label, marker in [
        ("opencv_default", "OpenCV Varsayılan", "o"),
        ("opencv_threads_1", "OpenCV setNumThreads(1)", "s"),
    ]:
        sub = [r for r in rows if r["mode"] == mode]
        xs = [r["workers"] for r in sub]
        ys = [r["speedup"] for r in sub]
        plt.plot(xs, ys, marker=marker, linewidth=2, label=label)

    plt.plot(WORKER_COUNTS, WORKER_COUNTS, linestyle="--", color="gray", alpha=0.6, label="İdeal Doğrusal Hızlanma")
    plt.xticks(WORKER_COUNTS)
    plt.xlabel("İşçi Sayısı (ThreadPoolExecutor)")
    plt.ylabel("Hızlanma (×)")
    plt.title(f"Toplu İşlem Hızlanması ({n_images} Fotoğraf, {cpu_count} Mantıksal Çekirdek)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    plt.close()


def main() -> None:
    paths = list_images(RAW_DIR)
    cpu_count = os.cpu_count() or 1
    print(f"Bulunan fotoğraf sayısı: {len(paths)} | Mantıksal çekirdek: {cpu_count}\n")

    med_ms, p95_ms = measure_single_latency(paths)
    print(f"Tek fotoğraf karar süresi (100 fotoğraf, ilk 5 ısınma hariç): Ortanca={med_ms} ms | p95={p95_ms} ms\n")

    default_threads = cv2.getNumThreads()
    print(f"1) OpenCV varsayılan iş parçacığı ({default_threads}) ile ölçüm:")
    rows = run_worker_sweep(RAW_DIR, cv_threads=None)

    print("\n2) OpenCV setNumThreads(1) ile ölçüm:")
    rows += run_worker_sweep(RAW_DIR, cv_threads=1)
    cv2.setNumThreads(default_threads)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_speedup(rows, cpu_count, len(paths))
    print(f"\nKaydedildi -> {OUT_CSV} ve {OUT_PNG}")


if __name__ == "__main__":
    main()