# GOR-13: Yüzey Denetim Fotoğraflarında Bulanıklık ve Pozlama Kalite Kapısı

Kayseri Üniversitesi · Mühendislik ve Tasarım Fakültesi · Bilgisayar Mühendisliği Bölümü  
**Ders:** Robotik (2026–2027 Güz Yarıyılı) · **Danışman:** Dr. Öğr. Üyesi Melih Erşen  
**Geliştirici:** Hatice Kübra Okut

## 1. Proje Nedir?

Yüzey denetimi için çekilen bir fotoğrafın işe yarayıp yaramadığına birkaç yüz milisaniye içinde karar veren bir **kalite kapısı (quality gate)** sistemidir. Fotoğrafı üç bağımsız açıdan inceler ve sorunluysa denetçiye **tüm ret sebeplerini** değer ve eşikleriyle birlikte döndürür:

- **Bulanıklık:** Laplacian varyansı (`CV_64F`), Sobel gradyan enerjisi (**Tenengrad**) ve **FFT** yüksek frekans enerji oranı
- **Pozlama:** Karanlık kırpılan piksel oranı (`< 5`), parlak kırpılan piksel oranı (`> 250`) ve medyan parlaklık
- **Kadraj:** ArUco işaretçisi (`DICT_4X4_50`, ID=0) tespiti, işaretçinin görüntü alanına oranı ve kenarlara en kısa mesafesi

> Tüm görüntüler çözünürlük bağımlılığını ortadan kaldırmak için ön işlemede gri tonlamaya çevrilir ve en-boy oranı korunarak **1024 piksel** genişliğe ölçeklenir.

## 2. Proje Klasör Yapısı

```text
GOR-13-Kalite-Kapisi/
├── src/
│   ├── preprocess.py      # Gri tonlama, 1024 px ölçekleme, opsiyonel 3x3 Gauss filtresi
│   ├── blur.py            # Laplacian (CV_64F), Tenengrad ve FFT yüksek frekans oranı
│   ├── exposure.py        # Kırpılan piksel oranları (<5, >250) ve medyan parlaklık
│   ├── framing.py         # ArUco işaretçi alanı ve kenar uzaklığı
│   ├── gate.py            # 3 değerlendiriciyi birleştiren karar katmanı ve eşikler
│   └── api.py             # FastAPI servisi (/health, /evaluate)
├── tests/                 # Sentetik görüntülerle pytest birim testleri
├── scripts/
│   ├── generate_aruco.py  # Baskıya hazır ArUco (ID=0) üretici
│   └── inspect_samples.py # Ham fotoğrafları ölçüp CSV özeti çıkaran betik
├── data/
│   ├── raw/               # 4 yüzey tipi (ahsap, baskili, duz_yuzey, kumas)
│   └── sample_scores.csv  # İlk 46 gerçek fotoğrafın ölçüm özeti
└── requirements.txt
```

## 3. Sıfırdan Kurulum (Windows PowerShell)

**Gereksinim:** Python 3.11+

1. Depoyu bilgisayarınıza indirin ve klasöre girin:
   ```powershell
   git clone https://github.com/okutkubra1/GOR-13-Kalite-Kapisi.git
   cd GOR-13-Kalite-Kapisi
   ```

2. Sanal ortam oluşturun ve aktif edin:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(PowerShell izin hatası verirse önce `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` çalıştırın.)*

3. Gerekli kütüphaneleri yükleyin:
   ```powershell
   pip install -r requirements.txt
   ```

## 4. Nasıl Çalıştırılır?

### A) Birim Testlerini Çalıştırma
```powershell
pytest -v
```
Beklenen çıktı: Tüm sentetik bulanıklık, pozlama, kadraj ve karar katmanı testlerinin (`10 passed`) yeşil geçmesi.

### B) Canlı FastAPI Servisini Başlatma
```powershell
uvicorn src.api:app --reload
```
Ardından tarayıcıda **`http://127.0.0.1:8000/docs`** adresini açın:
- `GET /health` → Servisin ayakta olduğunu doğrular (`{"status": "ok"}`).
- `POST /evaluate` → **Try it out** > **Choose File** ile bir fotoğraf yükleyip **Execute** butonuna basın.

**Örnek JSON Çıktısı:**
```json
{
  "accepted": false,
  "reasons": [
    { "code": "blur_laplacian", "metric": "laplacian", "value": 18.36, "threshold": 50.0 },
    { "code": "too_dark", "metric": "median_brightness", "value": 6.0, "threshold": 40.0 }
  ],
  "elapsed_ms": 210.4,
  "filename": "ornek.jpeg"
}
```

### C) Örnek Fotoğrafları Toplu Ölçme
```powershell
python scripts/inspect_samples.py
```

## 5. Geliştirme Durumu ve Yol Haritası

- [x] Ön işleme (gri tonlama, 1024 px ölçekleme, 3×3 Gauss)
- [x] 3 bulanıklık, pozlama ve ArUco kadraj ölçütü
- [x] Çoklu ret sebebi döndüren karar katmanı (`gate.py`) ve FastAPI servisi (`api.py`)
- [x] Sentetik `pytest` birim testleri (`10/10`) ve ilk 46 gerçek yüzey fotoğrafı
- [ ] Değerlendirme kümesinin 300+ fotoğrafa tamamlanması ve etiketlenmesi
- [ ] ROC eğrisi, AUC ve yüzey bazlı eşik seçimi / normalizasyon
- [ ] Karar kayıtları ve ret sebebi sorguları için SQLite veritabanı (`src/db.py`)
- [ ] `ThreadPoolExecutor` ile 1, 2, 4, 8 işçi hızlanma ölçümü
- [ ] GitHub Actions CI yapılandırması ve final raporu / A3 poster