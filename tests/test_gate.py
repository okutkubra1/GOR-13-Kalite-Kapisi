import cv2
import numpy as np

from src.gate import evaluate_image


def test_dark_blurry_without_marker_lists_all_reasons():
    """Hem karanlık, hem düz/bulanık, hem ArUco'suz görüntüde TÜM ret sebepleri dönmeli."""
    dark_img = np.full((600, 800, 3), 2, dtype=np.uint8)
    result = evaluate_image(dark_img)

    assert result["accepted"] is False
    codes = {r["code"] for r in result["reasons"]}
    assert "blur_laplacian" in codes
    assert "too_dark" in codes
    assert "marker_not_found" in codes
    assert result["elapsed_ms"] < 300.0


def test_sharp_well_exposed_with_marker_is_accepted():
    """Keskin, iyi pozlanmış ve ortada ArUco bulunan görüntü kabul edilmeli."""
    canvas = np.full((800, 1024), 140, dtype=np.uint8)
    # Arka plana doku (satranç tahtası) ekle
    grid = ((np.indices((800, 1024)) // 32).sum(axis=0) % 2) * 80 + 100
    canvas = grid.astype(np.uint8)

    # Ortaya ArUco ID=0 yerleştir
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(aruco_dict, 0, 200)
    canvas[300:500, 412:612] = marker

    result = evaluate_image(canvas)
    assert result["accepted"] is True
    assert result["reasons"] == []
    assert result["elapsed_ms"] < 300.0