# ⚽ SahaMatch — Yapay Zekâ Destekli Futbol Maç Analiz & Performans Sistemi

**SahaMatch**, ham maç videolarını uçtan uca işleyerek oyuncu/top tespiti, çoklu nesne takibi, forma rengine göre takım ayrımı, topa sahip olma, taktik olay çıkarımı (pas, top kaybı, sprint, şut/gol), otomatik özet klip üretimi ve dinamik **Overall** oyuncu/takım puanlaması yapan bilgisayarlı görü ve web tabanlı spor analitiği platformudur.

---

## 🚀 Öne Çıkan Özellikler

* **Nesne Tespiti & Çoklu Takip (`YOLO11s` + `ByteTrack`):** Saha içi oyuncuları ve topu kare bazlı takip eder; kısa süreli top kayıplarını doğrusal interpolasyonla telafi eder.
* **Otomatik Takım Ayrımı (`HSV` + `K-Means`):** Oyuncu üst-gövde (forma) kırpmalarından 27 boyutlu HSV renk histogramı çıkarır, saha maskesi ile saha dışı tespitleri eler ve kısa/gölgeli kliplerde kümeleme yedek mekanizmasıyla (`k=2` fallback) kararlı sınıflandırma yapar.
* **Topa Sahip Olma & Taktik Analiz:** Kare bazlı top kontrolü, pas, top kaybı, sprint, ısı haritası, şut ve gol adayı tespiti ile birleşik olay günlüğü (`match_event_log.csv`) oluşturur.
* **Saha Kalibrasyonu & 2D Radar (Opsiyonel):** Homografi dönüşümü ile kuş bakışı 2D radar, kat edilen mesafe ve hız analizi üretir; video uzunluğu/çözünürlüğü uyumsuzsa kalibrasyon adımını güvenli biçimde atlar.
* **Otomatik Özet Klip Motoru:** Önemli maç olaylarını video üzerinden keserek tekil klipler ve toplu özet video (`match_highlights.mp4`) oluşturur.
* **Dinamik Overall Puanlama & Eşleşme Dengesi:** Oyuncu ve takım performans skorlarını, güven düzeylerini ve iki takım arası denge değerlendirmesini hesaplar.
* **Etkileşimli Web Paneli (`Streamlit`):** Yerel ortamda yeni maç videosu yükleyip **canlı analiz** başlatma, izole maç arşivi (`data/matches/<mac_adi>/`), forma tasarımcısı ve bulut üzerinde hafif **Demo Modu** desteği sunar.

---

## 🏗️ 8 Aşamalı Analiz Boru Hattı

| Adım | Modül | Görev |
| :---: | :--- | :--- |
| **1/8** | `src/tracking/tracker.py` | YOLO11 + ByteTrack nesne tespiti, takip ve top interpolasyonu |
| **2/8** | `src/team_assigner/team_classifier.py` | Saha maskeleme, 27-bin HSV özellik çıkarımı ve K-Means takım sınıflandırması |
| **3/8** | `src/analytics/possesion_analyzer.py` | Topa sahip olma hesabı ve ana analiz videosu üretimi |
| **4/8** | `src/analytics/pitch_analytics.py` | Homografi tabanlı 2D saha radarı, mesafe ve hız analizi *(isteğe bağlı)* |
| **5/8** | `src/analytics/tactical_analyzer.py` | Pas, top kaybı, sprint tespiti ve saha ısı haritası |
| **6/8** | `src/analytics/shot_goal_detector.py` | Şut/gol adayı tespiti ve birleşik maç olay günlüğü |
| **7/8** | `src/analytics/highlight_generator.py` | Olay tabanlı otomatik özet klip ve özet video üretimi |
| **8/8** | `src/analytics/rating_engine.py` | Dinamik oyuncu & takım Overall puanlama motoru |
| **+** | `ffmpeg` (`src/pipeline.py`) | Tarayıcı uyumlu 720p H.264 (`+faststart`) web video optimizasyonu |

---

## 📂 Proje Dizin Yapısı

```text
SahaMatch/
├── app.py                              # Streamlit web arayüzü (Canlı Analiz & Demo Modu)
├── src/
│   ├── pipeline.py                     # 8 aşamalı uçtan uca orkestrasyon & homografi koruması
│   ├── detection/                      # Nesne tespiti yardımcıları
│   ├── tracking/tracker.py             # YOLO11 + ByteTrack takip betiği
│   ├── team_assigner/team_classifier.py# HSV + K-Means takım sınıflandırıcısı
│   ├── analytics/                      # Topa sahip olma, 2D radar, taktik, şut/gol, özet klip, puanlama
│   ├── jersey_designer/                # Forma & arma tasarım modülü
│   ├── rating/                         # Puanlama yardımcı bileşenleri
│   └── evaluation/
│       ├── evaluate_metrics.py         # Otomatik doğruluk, benchmark ve grafik üretici
│       └── label_ground_truth.py       # Klavye kısayollu hızlı ground-truth etiketleme aracı
├── tests/
│   └── test_sahamatch.py               # 13 birim ve entegrasyon testi (unittest)
├── data/
│   ├── outputs/                        # Varsayılan demo maç CSV/JSON/PNG çıktıları
│   ├── processed_videos/               # İşlenmiş web videoları
│   └── evaluation/                     # 13. Hafta metrik raporları ve grafikler
├── requirements.txt                    # Bulut / Streamlit Demo Modu bağımlılıkları
└── requirements-local.txt              # Tam yerel AI boru hattı bağımlılıkları
```

---

## ⚙️ Kurulum & Çalıştırma

### 1. Ortamı Hazırla
```bash
git clone https://github.com/YunusEmreMutlu/SahaMatch.git
cd SahaMatch
python -m venv .venv
```

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-local.txt
```

*(Yalnızca ön-hesaplanmış çıktılarla web panelini incelemek için `pip install -r requirements.txt` yeterlidir.)*

### 2. Web Arayüzünü Başlat
```bash
streamlit run app.py
```

### 3. Komut Satırından Uçtan Uca Analiz Çalıştır
```bash
python src/pipeline.py --video data/raw_videos/test_match.mp4 --match-name ornek_mac
```

---

## 📊 Doğrulama & Performans Bulguları (13. Hafta)

### 1. Tam Maç Değerlendirme Özeti (`4489` Kare / ~3 Dakika)
| Metrik | Değer |
| :--- | ---: |
| Ortalama Oyuncu / Kare | 12.13 (ort. güven skoru `0.758`) |
| Toplam Oyuncu Tespiti / Tekil Track ID | 54.474 / 804 (≥25 kare: 432) |
| Top Tespit Kapsaması | %21.63 (`971/4489` kare; %3.5 interpolasyon) |
| Takım Atama Oranı (`Takım A + B`) | **%85.67** (`23.027` A / `23.244` B / `7.737` Unknown) |
| Tespit Edilen Olay / Özet Klip | 13 olay / 2 özet klip |
| Takım Overall / Topa Sahip Olma | Takım A: `52.1` (%52.6) · Takım B: `53.3` (%47.4) |

### 2. Ground-Truth Takım Sınıflandırma Doğruluğu (`40` Etiketli Örnek)
| Metrik | Skor |
| :--- | ---: |
| **Takım A vs B Ayrım Doğruluğu (28 aktif oyuncu)** | **%100.0** |
| **Çapraz Takım Hatası (`A ↔ B`)** | **0** |
| **Weighted F1-Skoru** | **%75.87** (`Takım A F1: %83.33`, `Takım B F1: %86.67`) |
| **4 Sınıflı Genel Doğruluk (Accuracy)** | **%72.50** |

> Sistem, gölgeli veya kısmi görüntülerde yanlış takım atayıp istatistikleri bozmak yerine temkinli davranarak `Unknown` döndürür; aktif iki takım arasında `%0` çapraz karışma hatası elde edilmiştir.

### 3. Boru Hattı Darboğaz Analizi (`test_15sn` — `375` Kare, CPU)
| Adım | Süre (sn) | Toplam Pay (%) | Etkin Hız (FPS) |
| :--- | ---: | ---: | ---: |
| 1/8 • Nesne Tespiti & ByteTrack (`tracker.py`) | 108.11 | %76.85 | 3.47 |
| 2/8 • Takım Ayrımı (`team_classifier.py`) | 15.93 | %11.32 | 23.54 |
| 3/8 • Topa Sahip Olma & Analiz Videosu | 7.77 | %5.52 | 48.26 |
| 5/8–8/8 • Taktik, Şut/Gol, Klip & Puanlama | 5.80 | %4.12 | 163–469 |
| Web Oynatıcı Optimizasyonu (H.264) | 3.04 | %2.16 | 123.36 |
| **Toplam** | **140.68** | **%100.0** | **2.67** |

---

## 🧪 Otomatik Testler & Değerlendirme Komutları

Birim ve entegrasyon testlerini çalıştırmak için (`13/13` test):
```bash
python -m unittest discover -s tests -v
```

Metrik raporunu ve grafikleri yeniden üretmek için:
```bash
python src/evaluation/evaluate_metrics.py --outputs-dir data/outputs --report-dir data/evaluation/full_match --ground-truth-csv data/evaluation/full_match/team_ground_truth_labeled.csv
```

---

## ⚠️ Bilinen Sınırlamalar & Gelecek Çalışmalar

* **Top Tespit Kapsaması (%21.63):** Ön eğitimli genel COCO `yolo11s.pt` modeli küçük ve hızlı hareket eden futbol topunda kısıtlı kalmaktadır. Futbol topu veri setiyle ince ayar (fine-tuning) yapılarak kapsam ve olay tespit yoğunluğu belirgin biçimde artırılabilir.
* **Çalışma Hızı (2.67 FPS — CPU):** Toplam sürenin `%76.85`'i 1. adımda harcanmaktadır; CUDA GPU veya TensorRT/ONNX dönüşümü ile sistem gerçek zamana yaklaştırılabilir.
* **Otomatik Kaleci/Hakem Ayrımı:** Referanssız otomatik modda hakem ve kaleciler belirsiz (`Unknown`) bırakılmaktadır; gelecek sürümlerde saha içi pozisyon ve referans renk eşleştirmesiyle tam otomatik ayrım hedeflenmektedir.