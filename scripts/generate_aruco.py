import cv2
import numpy as np

# 4x4 ArUco sözlüğünden ID=0 işaretçisini üret (600x600 piksel)
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
marker = cv2.aruco.generateImageMarker(aruco_dict, 0, 600)

# Koyu yüzeylerde de okunabilmesi için etrafına beyaz kenar boşluğu ekle
bordered = cv2.copyMakeBorder(marker, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)

# Makasla keserken rehber olması için ince gri kesme çizgisi çiz
cv2.rectangle(bordered, (2, 2), (797, 797), 180, 2)

# A4 sayfasına (300 DPI) yerleştir ki yazıcıda tam ~6.8 cm çıksın
a4_page = np.full((3508, 2480), 255, dtype=np.uint8)
a4_page[200:1000, 200:1000] = bordered

cv2.imwrite("data/aruco_id0_a4.png", a4_page)
print("ArUco A4 ciktisi hazir: data/aruco_id0_a4.png")