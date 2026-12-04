import cv2
import numpy as np 

def to_gray(image: np.ndarray) -> np.ndarray: #gri görüntü matrisi
    """Renkli (BGR) görüntüyü tek kanallı gri tonlamaya çevir."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) 
    


def resize_to_width(image: np.ndarray, target_width: int = 1024) -> np.ndarray: #görüntüyü varsayılan
    #olarak 1024 piksel genişliğe getirecek fonksiyonu tanımlar.
    """En-boy oranını koruyarak görüntüyü hedef genişliğe ölçekler."""
    height, width = image.shape[:2] # renkli de olsa gride olsa ilk iki ölçüyü alır.
    if width == target_width: # zaten 1024 pikselse boşa işlem yapmaz
        return image
    scale = target_width / width #küçültme büyütme oranını hesaplar
    new_height = int(round(height * scale)) #fotoğraf yamulmasın diye yüksekliği aynı oranla çarpar ve tam sayıya yuvarlar.
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (target_width, new_height),
    interpolation=interpolation) #fotoğrafı sırasıyla yeni boyutuna ölçekleyip geri döndürür.



def prepare_image(
    image: np.ndarray,
    target_width: int = 1024,
    denoise: bool = False,
) -> np.ndarray:
    """Görüntüyü griye çevirir, ölçekler ve istenirse 3x3 Gauss gürültü süzgeci uygular."""
    gray = to_gray(image) #önce griye çevirir
    resized = resize_to_width(gray, target_width=target_width) # genişliği 1024 piksele sabitler
    if denoise:
        resized = cv2.GaussianBlur(resized, (3, 3), 0)
    return resized