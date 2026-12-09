import cv2
import numpy as np

from src.framing import framing_metrics



def make_scene_with_aruco(offset_x: int, offset_y: int, marker_size: int = 160) -> np.ndarray:
    """Açık gri zemin üzerinde verilen konuma ID=0 ArUco yerleştirir."""
    canvas = np.full((600, 600), 220, dtype=np.uint8)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(aruco_dict, 0, marker_size)
    canvas[offset_y : offset_y + marker_size, offset_x : offset_x + marker_size] = marker
    return canvas


def test_centered_marker_is_found_with_good_margin():
    """Ortadaki işaretçinin bulunup iyi kenar boşluğu verdiğini doğrular."""
    img = make_scene_with_aruco(offset_x=220, offset_y=220)
    result = framing_metrics(img)
    assert result["marker_found"] is True
    assert result["area_ratio"] > 0.05
    assert result["min_margin_ratio"] > 0.30


def test_edge_marker_has_small_margin():
    """Kenara çok yakın işaretçide kenar boşluğunun küçük çıktığını doğrular."""
    img = make_scene_with_aruco(offset_x=10, offset_y=220)
    result = framing_metrics(img)
    assert result["marker_found"] is True
    assert result["min_margin_ratio"] < 0.05


def test_missing_marker_returns_false():
    """İşaretçi olmayan görüntüde marker_found=False döndüğünü doğrular."""
    blank = np.full((600, 600), 200, dtype=np.uint8)
    result = framing_metrics(blank)
    assert result["marker_found"] is False
    assert result["area_ratio"] == 0.0