# GOR-13: Yüzey Denetim Fotoğraflarında Bulanıklık ve Pozlama Kalite Kapısı

![GOR-13 CI](https://github.com/okutkubra1/GOR-13-Kalite-Kapisi/actions/workflows/ci.yml/badge.svg)

**Üniversite:** Kayseri Üniversitesi · Mühendislik ve Tasarım Fakültesi · Bilgisayar Mühendisliği Bölümü  
**Ders:** Robotik (2026–2027 Güz Yarıyılı · Dönem Projesi)  
**Danışman:** Dr. Öğr. Üyesi Melih Erşen  
**Geliştirici:** Hatice Kübra Okut (23103021040)

---

## 1. Proje Nedir ve Ne İşe Yarar?

Endüstriyel yüzey denetiminde (panel, kaporta, boyalı yüzey, kaynak dikişi vb.) çekilen bir fotoğrafın bulanık, aşırı/eksik pozlanmış veya kadraj dışı olduğunu haftalar sonra rapor masasında fark etmek, parçanın başına geri dönmek ve ciddi maliyet demektir.

Bu proje, fotoğraf çekildikten **birkaç yüz milisaniye içinde** görüntünün işe yarayıp yaramadığına karar veren bir **kalite kapısı (quality gate)** servisidir. Üç bağımsız değerlendiriciyi birleştirir ve sorunlu bir fotoğrafta ilk hatada durmak yerine **tüm ret sebeplerini** ölçüm değerleri ve eşikleriyle birlikte döndürür:

1. **Bulanıklık (`src/blur.py`):**
   - **Laplacian Varyansı (`cv2.CV_64F`):** İkinci türev negatif değerler ürettiği için 8-bit kırpmadan kaçınmak adına 64-bit kayan noktalı hesaplanır.
   - **Sobel Gradyan Enerjisi (Tenengrad):** Yatay ve dikey gradyanların kareleri toplamının ortalamasıdır.
   - **FFT Yüksek Frekans Enerji Oranı:** Ortalama parlaklık (DC bileşeni) çıkarılıp `fftshift` ile ortalanan 2B Fourier güç spektrumunda yüksek frekans enerjisinin toplam enerjiye payıdır.
2. **Pozlama (`src/exposure.py`):**
   - Karanlık kırpılan piksel oranı (`piksel < 5`), parlak kırpılan piksel oranı (`piksel > 250`) ve medyan parlaklık (`0–255`).
3. **Kadraj (`src/framing.py`):**
   - `DICT_4X4_50` (ID=0) ArUco işaretçisi tespiti, işaretçinin görüntü alanına oranı (`area_ratio`) ve dört kenara en kısa mesafe oranı (`min_margin_ratio`).
   - Yazıcı toner çizgileri nedeniyle ham görüntüde kaçırılan işaretçileri yakalamak için aşamalı **5×5 Gauss + Otsu eşikleme** yedeği kullanılmıştır (iyi fotoğraflarda ArUco tespit oranı `%51,4` → `%95,2` seviyesine yükselmiştir).

> **Ön İşleme (`src/preprocess.py`):** Çözünürlük bağımlılığını ortadan kaldırmak için tüm görüntüler ölçüm öncesi gri tonlamaya çevrilir ve en-boy oranı korunarak **1024 piksel** genişliğe ölçeklenir. İsteğe bağlı olarak sensör gürültüsünün Laplacian üzerindeki etkisini ölçmek için `3×3 Gauss` süzgeci (`denoise=True`) etkinleştirilebilir.

---

## 2. Sistem Mimarisi

```mermaid
flowchart LR
    A["Fotoğraf Girdisi\n(FastAPI / Toplu İşlem)"] --> B["Ön İşleme\nGri Tonlama + 1024 px\n(+ Opsiyonel 3x3 Gauss)"]
    B --> C1["Bulanıklık\nLaplacian (CV_64F)\nTenengrad · FFT Oranı"]
    B --> C2["Pozlama\n<5 ve >250 Kırpılma\nMedyan Parlaklık"]
    B --> C3["Kadraj\nArUco (4x4, ID=0)\nAlan & Kenar Mesafesi"]
    C1 --> D["Karar Katmanı (gate.py)\nTüm Ret Sebeplerini Listele"]
    C2 --> D
    C3 --> D
    D --> E["JSON Yanıt\n(KABUL/RET + Değerler + ms)"]
    D --> F["SQLite Kayıt (db.py)\nevaluations + rejection_reasons"]
```

---

## 3. Klasör ve Dosya Yapısı

```text
GOR-13-Kalite-Kapisi/
├── .github/workflows/ci.yml   # Her push/PR'da otomatik pytest çalıştıran GitHub Actions CI
├── src/
│   ├── preprocess.py          # Gri tonlama, 1024 px ölçekleme, opsiyonel 3x3 Gauss
│   ├── blur.py                # Laplacian (CV_64F), Tenengrad ve FFT yüksek frekans oranı
│   ├── exposure.py            # Karanlık/parlak kırpılma oranları ve medyan parlaklık
│   ├── framing.py             # ArUco (ID=0) tespiti (Gauss+Otsu yedekli), alan ve kenar oranı
│   ├── gate.py                # 3 değerlendiriciyi birleştiren karar katmanı ve eşikler
│   ├── db.py                  # SQLite şeması, karar kaydı ve ret sebebi sayım sorgusu
│   ├── api.py                 # FastAPI servisi (/health, /evaluate, /stats)
│   └── batch.py               # ThreadPoolExecutor ile çok işçili klasör işleme ve CSV çıktısı
├── tests/                     # 12 birim testi (sentetik bulanıklık, pozlama, kadraj, gate, db, batch)
├── scripts/
│   ├── generate_aruco.py      # Baskıya hazır A4 ArUco (ID=0) üretici
│   ├── label_tool.py          # Klavyeden tek tuşla fotoğraf etiketleme aracı (labels.csv)
│   ├── extract_features.py    # 318 fotoğrafın tüm ölçütlerini data/features.csv'ye çıkarır
│   ├── roc_analysis.py        # 2/3–1/3 katmanlı ayrım, ROC/AUC grafikleri ve doğrulama analizi
│   ├── benchmark.py           # 100 fotoğraf karar süresi ve 1-2-4-8 işçi hızlanma ölçümü
│   └── inspect_samples.py     # Örnek klasör ölçüm özeti
├── data/
│   ├── raw/                   # 4 yüzey tipinden 318 gerçek fotoğraf (ahsap, baskili, duz_yuzey, kumas)
│   ├── labels.csv             # 318 fotoğrafın manuel etiketleri (iyi, bulanik, pozlama, kadraj, sinirda)
│   ├── features.csv           # 318 fotoğrafın hesaplanmış tüm ölçüt değerleri
│   ├── roc_summary.json       # Tüm ROC/AUC, eşik ve 1/3 doğrulama metrikleri
│   ├── benchmark_results.csv  # 1, 2, 4, 8 işçi hızlanma tablosu (varsayılan & setNumThreads(1))
│   ├── roc_all_blur.png       # Tüm küme bulanıklık ROC grafiği (300 dpi)
│   ├── roc_by_surface.png     # 4 yüzey kırılımı ROC grafikleri (300 dpi)
│   ├── roc_all_dimensions.png # Bulanıklık, pozlama ve kadraj ROC karşılaştırması (300 dpi)
│   └── speedup_chart.png      # Çok işçili hızlanma grafiği (300 dpi)
├── requirements.txt
└── README.md
```

---

## 4. Sıfırdan Kurulum (Hiç Bilmeyen Biri İçin Adım Adım)

**Gereksinim:** Windows, macOS veya Linux üzerinde **Python 3.11+**

### 1. Depoyu indirin ve klasöre girin
```powershell
git clone https://github.com/okutkubra1/GOR-13-Kalite-Kapisi.git
cd GOR-13-Kalite-Kapisi
```

### 2. Python sanal ortamı (`.venv`) oluşturun ve aktif edin
**Windows PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(PowerShell betik çalıştırma uyarısı verirse önce `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` çalıştırın.)*

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Bağımlılıkları yükleyin
```powershell
pip install -r requirements.txt
```

---

## 5. Nasıl Çalıştırılır?

### A) Birim Testlerini Çalıştırma (12 Test)
```powershell
pytest -v
```
Beklenen sonuç: Sentetik Gauss bulanıklık monotonluk testi, 1024 px ön işleme, pozlama kırpılma, ArUco kadraj, çoklu ret sebebi, SQLite kaydı ve çok işçili toplu işlem testlerinin tamamının (`12 passed`) yeşil geçmesi.

### B) Canlı FastAPI Kalite Kapısı Servisini Başlatma
```powershell
uvicorn src.api:app --reload
```
Sunucu başladıktan sonra tarayıcıda **`http://127.0.0.1:8000/docs`** adresini açın (otomatik OpenAPI / Swagger arayüzü):
- **`GET /health`** → Servisin ayakta olduğunu doğrular (`{"status": "ok"}`).
- **`POST /evaluate`** → **Try it out** → **Choose File** ile bir fotoğraf seçip **Execute** butonuna basın. Karar otomatik olarak SQLite'a (`data/quality_gate.db`) kaydedilir.
- **`GET /stats`** → SQLite veritabanındaki toplam kabul/ret özetini ve **en sık görülen ret sebeplerini** döndürür.

**Örnek `POST /evaluate` JSON Yanıtı (Ret Senaryosu):**
```json
{
  "accepted": false,
  "reasons": [
    { "code": "blur_laplacian", "metric": "laplacian", "value": 18.36, "threshold": 50.0 },
    { "code": "underexposed_clipped", "metric": "dark_clipped_ratio", "value": 0.315, "threshold": 0.05 },
    { "code": "too_dark", "metric": "median_brightness", "value": 6.0, "threshold": 40.0 }
  ],
  "elapsed_ms": 184.2,
  "filename": "ornek_karanlik.jpeg",
  "evaluation_id": 2
}
```

### C) Deney ve Ölçüm Betiklerini Yeniden Çalıştırma
```powershell
# 1. 318 fotoğrafın tüm özelliklerini yeniden çıkar (data/features.csv)
python scripts/extract_features.py

# 2. 2/3–1/3 katmanlı ROC/AUC analizi ve grafik üretimi
python scripts/roc_analysis.py

# 3. 100 fotoğraf tekil karar süresi + 318 fotoğrafta 1, 2, 4, 8 işçi hızlanma testi
python scripts/benchmark.py
```

---

## 6. SQLite Veritabanı Şeması (`src/db.py`)

Her API çağrısında kararlar iki ilişkisel tabloya kaydedilir:
- **`evaluations`:** `id`, `created_at`, `filename`, `accepted`, `elapsed_ms`, `laplacian`, `tenengrad`, `fft_ratio`, `median_brightness`, `dark_clipped_ratio`, `bright_clipped_ratio`, `marker_found`, `area_ratio`, `min_margin_ratio`.
- **`rejection_reasons`:** `id`, `evaluation_id` *(FK → `evaluations.id`)*, `code`, `metric`, `value`, `threshold`.

En sık ret sebepleri `GROUP BY code ORDER BY count DESC` sorgusu ile `GET /stats` üzerinden raporlanır.

---

## 7. Değerlendirme Kümesi (318 Gerçek Fotoğraf)

Tüm fotoğraflar telefon kamerasıyla 4 farklı yüzey tipinde çekilmiş ve manuel olarak etiketlenmiştir (`data/labels.csv`). Bireysel çalışma yürütüldüğünden kararsız/hafif bulanık **23 fotoğraf** ayrı bir `sinirda` etiketiyle işaretlenerek ROC hesabından çıkarılmıştır.

| Yüzey Tipi | Fotoğraf Sayısı | | Etiket | Adet |
|---|---:|---|---|---:|
| **Düz Yüzey (`duz_yuzey`)** *(dokusuz)* | 83 | | `iyi` | 105 |
| **Kumaş (`kumas`)** *(dokulu)* | 81 | | `pozlama` | 77 |
| **Ahşap (`ahsap`)** *(dokulu)* | 78 | | `bulanik` | 61 |
| **Baskılı (`baskili`)** *(dokulu)* | 76 | | `kadraj` | 52 |
| | | | `sinirda` *(ROC dışı)* | 23 |
| **TOPLAM** | **318** | | **TOPLAM** | **318** |

> Kalan **295 net fotoğraf**, yüzey tipi ve etikete göre katmanlı (`stratified`) olarak **2/3 eşik seçimi (`n = 196`)** ve **1/3 doğrulama (`n = 99`)** şeklinde baştan ayrılmıştır.

---

## 8. Deneysel Sonuçlar

### 8.1. Bulanıklık ve Kalite Boyutları ROC / AUC Analizi

| Ölçüt / Boyut | Tüm Küme AUC | Ahşap | Baskılı | Düz Yüzey (Dokusuz) | Kumaş |
|---|---:|---:|---:|---:|---:|
| Laplacian (`CV_64F`) | `0,926` | `0,939` | `0,971` | `0,922` | `0,919` |
| Laplacian (`3×3 Gauss` sonrası) | `0,897` | `0,918` | `0,963` | `0,897` | `0,917` |
| Tenengrad (Sobel) | `0,834` | `0,895` | `0,913` | **`0,744`** | `0,870` |
| FFT Yüksek Frekans Oranı | `0,935` | `0,959` | `0,950` | **`0,975`** | `0,906` |
| **Birleşik Yüzey-Normalize Bulanıklık** | **`0,945`** | — | — | — | — |
| **Pozlama (Kırpılma + Yüzey Sapması)** | **`0,934`** | — | — | — | — |
| **Kadraj (ArUco + Kenar/Alan)** | **`0,974`** | — | — | — | — |

**Öne Çıkan Bulgular:**
- **Dokusuz yüzey etkisi:** Keskin `duz_yuzey` fotoğraflarının medyan Laplacian değeri (`44,4`) dokulu `kumas` (`297,3`) ve `baskili` (`245,5`) yüzeylerden çok düşüktür; `duz_yuzey`'de Tenengrad AUC'si **`0,744`**'e gerilerken **FFT yüksek frekans oranı `0,975`** vermiştir. Laplacian ve FFT'nin yüzey tipine göre normalize edilip birleştirilmesi (`combo_surface_norm`) genel bulanıklık AUC'sini **`0,945`**'e yükseltmiştir *(hedef `> 0,90` karşılandı)*.
- **1/3 Ayrılmış Doğrulama Parçası (`n = 99`):** Kötü yakalama oranı **`%87,3`** (`55/63` — kadraj `16/17`, bulanık `17/20`, pozlama `22/26`), iyi fotoğraflarda haksız ret oranı **`%38,9`** (`14/36`) olarak ölçülmüştür. Her boyut tek başına `AUC > 0,93` vermesine karşın üç bağımsız kuralın `OR` ile birleştirilmesi yanlış pozitif oranlarının birikmesine yol açmakta; ayrıca koyu renkli kumaşlarda normal pozlama ile aşırı pozlama medyan parlaklıkları örtüşmektedir.

![Bulanıklık ROC](data/roc_all_blur.png)
![Yüzey Tipine Göre ROC](data/roc_by_surface.png)
![Üç Kalite Boyutu ROC](data/roc_all_dimensions.png)

### 8.2. Tek Fotoğraf Karar Süresi ve Çok İşçili Hızlanma (318 Fotoğraf)

- **Donanım:** 16 mantıksal çekirdekli işlemci (Windows, Python 3.11)
- **Tek fotoğraf karar süresi** *(100 fotoğraf, ilk 5 ısınma hariç, 1024 px)*: **Ortanca = `187,75 ms`** *(hedef `< 300 ms` karşılandı)*, **p95 = `425,74 ms`**.

| Mod | İşçi Sayısı | Ort. Süre (sn) | En İyi (sn) | En Yavaş (sn) | Hızlanma |
|---|---:|---:|---:|---:|---:|
| OpenCV Varsayılan (`16` thread) | 1 | `84,78` | `80,91` | `87,57` | `1,00×` |
| OpenCV Varsayılan (`16` thread) | 2 | `45,77` | `40,91` | `49,40` | `1,85×` |
| OpenCV Varsayılan (`16` thread) | 4 | `31,59` | `30,55` | `32,77` | `2,68×` |
| OpenCV Varsayılan (`16` thread) | 8 | `28,91` | `27,65` | `31,02` | `2,93×` |
| **OpenCV `setNumThreads(1)`** | 1 | `108,89` | `85,82` | `125,76` | `1,00×` |
| **OpenCV `setNumThreads(1)`** | 2 | `46,71` | `45,25` | `48,92` | `2,33×` |
| **OpenCV `setNumThreads(1)`** | 4 | `31,62` | `30,59` | `33,59` | `3,44×` |
| **OpenCV `setNumThreads(1)`** | **8** | **`27,06`** | **`26,01`** | **`28,24`** | **`4,02×`** |

**Doyma Noktası ve Paralellik Yorumu:** OpenCV'nin kendi iç iş parçacığı havuzu açıkken `ThreadPoolExecutor` ile iki paralellik katmanı yarışmakta ve 8 işçide süre `28,91 sn` (`2,93×`)'de kalmaktadır. `cv2.setNumThreads(1)` ile iç paralellik kapatıldığında yarışma ortadan kalkmış, 8 işçide hem en kısa toplam süreye (**`27,06 sn`**) hem de **`4,02×`** hızlanmaya ulaşılmıştır. 4 işçiden sonra disk I/O, JPEG çözme ve bellek bant genişliği doyma noktasına yaklaştığı gözlenmiştir.

![Toplu İşlem Hızlanma Grafiği](data/speedup_chart.png)

---

## 9. Geliştirme Durumu

- [x] Ön işleme (gri tonlama, 1024 px ölçekleme, opsiyonel `3×3` Gauss)
- [x] Üç bulanıklık ölçütü (`CV_64F` Laplacian, Tenengrad, FFT), pozlama ve Gauss+Otsu destekli ArUco kadraj modülü
- [x] Tüm ret sebeplerini döndüren karar katmanı (`gate.py`), SQLite kayıt/istatistik (`db.py`) ve FastAPI servisi (`api.py`)
- [x] 12 birim testi (`pytest`) ve GitHub Actions üzerinde çalışan otomatik CI akışı
- [x] 4 yüzey tipinde 318 gerçek fotoğraf, manuel etiketleme (`labels.csv`) ve 2/3–1/3 katmanlı ROC/AUC analizi
- [x] 318 fotoğrafta `ThreadPoolExecutor` 1, 2, 4, 8 işçi hızlanma ölçümü (`default` & `setNumThreads(1)`)
- [ ] A3 Proje Posteri ve ≤ 3 dk tanıtım videosu *(hocanın repo onayı sonrası hazırlanacaktır)*

---

## 10. Yapay Zekâ Kullanım Beyanı

Proje geliştirme sürecinde modüler mimari planlama, kod inceleme (code review), birim test tasarımı ve hata ayıklama (ör. ArUco toner gürültüsü teşhisi ve ROC analiz betiği kurgusu) aşamalarında yapay zekâ destekli mentorluk aracından yararlanılmıştır. Tüm fotoğraf çekimleri, manuel etiketleme, yerel deney çalıştırmaları ve doğrulamalar geliştirici tarafından gerçekleştirilmiştir.

## 11. Kaynakça

1. Szeliski, R. (2022). *Computer Vision: Algorithms and Applications* (2. bs.). Springer.
2. Corke, P. (2023). *Robotics, Vision and Control* (3. bs.). Springer.
3. OpenCV Resmi Dokümantasyonu — Image Gradients, Fourier Transform, Histograms ve ArUco Modülü (`docs.opencv.org`).
4. scikit-learn Resmi Dokümantasyonu — Receiver Operating Characteristic (ROC) ve AUC (`scikit-learn.org`).
5. Python Resmi Dokümantasyonu — `concurrent.futures` ve `sqlite3` Modülleri (`docs.python.org`).
