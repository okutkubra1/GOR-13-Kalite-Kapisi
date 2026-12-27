import cv2
import numpy as np


def _detect_target_corners(gray_image: np.ndarray, target_id: int) -> np.ndarray | None:
    """ArUco işaretçisini ham, Gauss yumuşatılmış ve Otsu eşiklenmiş görüntülerde arar."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.polygonalApproxAccuracyRate = 0.08
    params.minMarkerPerimeterRate = 0.02
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    # Önce hızlı ham görüntüde dene; yazıcı toner gürültüsü varsa Gauss ve Otsu ile tekrar dene
    candidates = [
        gray_image,
        cv2.GaussianBlur(gray_image, (5, 5), 0),
        cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    ]
    for variant in candidates:
        corners, ids, _ = detector.detectMarkers(variant)
        if ids is not None:
            flat_ids = ids.flatten()
            if target_id in flat_ids:
                idx = int(np.where(flat_ids == target_id)[0][0])
                return corners[idx][0]
    return None


def framing_metrics(gray_image: np.ndarray, target_id: int = 0) -> dict[str, float | bool]:
    """ArUco işaretçisini (ID=0) bulur; alan oranını ve kenarlara en kısa uzaklığı hesaplar."""
    pts = _detect_target_corners(gray_image, target_id=target_id)
    if pts is None:
        return {"marker_found": False, "area_ratio": 0.0, "min_margin_ratio": 0.0}

    h, w = gray_image.shape[:2]
    marker_area = float(cv2.contourArea(pts))
    area_ratio = marker_area / float(h * w)

    left = float(np.min(pts[:, 0]) / w)
    right = float((w - np.max(pts[:, 0])) / w)
    top = float(np.min(pts[:, 1]) / h)
    bottom = float((h - np.max(pts[:, 1])) / h)
    min_margin_ratio = min(left, right, top, bottom)

    return {
        "marker_found": True,
        "area_ratio": area_ratio,
        "min_margin_ratio": min_margin_ratio,
    }