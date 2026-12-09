import cv2
import numpy as np


def framing_metrics(gray_image: np.ndarray, target_id:  int = 0) -> dict[str, float | bool]:
    """ArUco işaretçisini (ID=0) bulur; alan oranını ve kenarlara en kısa uzaklığı hesaplar."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(aruco_dict,cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray_image) #görüntüdeki tüm 4x4 arUco karelerini ve köşe koordiantlarını bulur.

    if ids is None: #işaretçi yoksa bulunamadı olarak döndürür
        return {"marker_found": False, "area_ratio": 0.0, "min_margin_ratio": 0.0}

    flat_ids = ids.flatten()
    if target_id not in flat_ids:
        return {"marker_found": False, "area_ratio": 0.0, "min_margin_ratio": 0.0}

    idx = int(np.where(flat_ids == target_id)[0][0])
    pts = corners[idx][0] # işaretçisinin 4 köşesinin (x,y) koordinatlarını alır

    h, w = gray_image.shape[:2]
    marker_area = float(cv2.contourArea(pts)) 
    area_ratio = marker_area / float(h * w) # işaretçinin alanını tüm fotoğrafların alanına böler.

    left = float(np.min(pts[:, 0]) / w)
    right = float((w - np.max(pts[:, 0])) / w)
    top = float(np.min(pts[:, 1]) / h)
    bottom = float((h - np.max(pts[:, 1])) / h)
    min_margin_ratio = min(left, right, top, bottom) # işaretçinin sol sağ alt üst kenarlara olan uzaklıklarını genişliğe/yüksekliğe böler ve en küçük olanı (min) alır.

    return {
        "marker_found": True,
        "area_ratio": area_ratio,
        "min_margin_ratio": min_margin_ratio,
    }