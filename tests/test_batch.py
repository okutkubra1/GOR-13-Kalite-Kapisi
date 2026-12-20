import cv2
import numpy as np

from src.batch import process_folder


def test_process_folder_writes_csv_with_multiple_workers(tmp_path):
    """Birden fazla işçiyle klasördeki fotoğrafları işleyip CSV yazdığını doğrular."""
    img_dir = tmp_path / "sample_surface"
    img_dir.mkdir()

    for i in range(4):
        img = np.full((300, 400, 3), 20 * (i + 1), dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"img_{i}.png"), img)

    out_csv = tmp_path / "batch_results.csv"
    rows, elapsed = process_folder(tmp_path, workers=2, output_csv=out_csv)

    assert len(rows) == 4
    assert elapsed >= 0.0
    assert out_csv.exists()