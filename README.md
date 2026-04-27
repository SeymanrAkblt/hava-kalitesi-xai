# 🌍 Açıklanabilir Hava Kalitesi Tahmin Sistemi

> XGBoost + SHAP + Streamlit tabanlı Açıklanabilir Yapay Zeka (XAI) uygulaması

**Ders:** Açıklanabilir Yapay Zeka  
**Öğrenci:** Şeymanur AKBULUT — 22260810001  
**Bölüm:** Bilgisayar Mühendisliği  
**Tarih:** Nisan 2026

---

## 📌 Proje Hakkında

Bu proje, hava kalitesi verilerinden **AQI (Air Quality Index)** tahmin eden ve bu tahmini **neden yaptığını açıklayan** interaktif bir yapay zeka sistemidir.

Yalnızca "hava kötü" demek yetmez — sistem şu soruları da yanıtlıyor:

- 🔍 **Neden kötü?** → SHAP Waterfall & Force Plot (Yerel XAI)
- 🌐 **Genel olarak neye bakıyor?** → Global SHAP & PDP (Global XAI)
- 🔄 **Ne yapılmalı?** → Karşı-olgusal Analiz (Counterfactual)
- 📊 **Modele güvenebilir miyiz?** → Cross-validation & Residual Analizi

---

## 🖥️ Uygulama Ekran Görüntüsü

```
Sol Panel: 10 parametre (slider + sayısal giriş)
  ↓
Tahmin Yap butonu
  ↓
┌─────────────────────────────────────────────────────┐
│ Sekme 1: Tahmin & Yerel XAI                         │
│   → AQI gauge, SHAP waterfall, force plot           │
├─────────────────────────────────────────────────────┤
│ Sekme 2: Karşı-olgusal Analiz                       │
│   → "Hangi değişiklik AQI'yi hedefe indirir?"       │
├─────────────────────────────────────────────────────┤
│ Sekme 3: Global XAI                                 │
│   → SHAP önem sıralaması, PDP grafikleri            │
├─────────────────────────────────────────────────────┤
│ Sekme 4: Model Güvenilirliği                        │
│   → XGBoost vs LinearReg, CV skorları               │
└─────────────────────────────────────────────────────┘
```

---

## 🚀 Kurulum ve Çalıştırma

### Gereksinimler
- Python 3.8+

### 1. Repoyu klonla
```bash
git clone https://github.com/KULLANICI_ADIN/hava-kalitesi-xai.git
cd hava-kalitesi-xai
```

### 2. Sanal ortam oluştur (önerilir)
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # Mac/Linux
```

### 3. Paketleri yükle
```bash
pip install -r requirements.txt
```

### 4. Veriyi oluştur
```bash
python data_generator.py
```

### 5. Modeli eğit
```bash
python train_model.py
```

### 6. Uygulamayı başlat
```bash
streamlit run app.py
```

> 💡 Windows kullanıcıları `calistir.bat` dosyasına çift tıklayabilir.

---

## 📁 Proje Yapısı

```
hava-kalitesi-xai/
│
├── app.py                 # Streamlit dashboard (~1560 satır)
├── data_generator.py      # Sentetik veri üreteci
├── train_model.py         # Model eğitimi ve artifact kaydetme
├── requirements.txt       # Bağımlılıklar
├── calistir.bat           # Windows için hızlı başlatma
├── README.md              # Bu dosya
│
├── (otomatik üretilir — git'e dahil değil)
│   ├── air_quality_data.csv
│   ├── air_quality_model.pkl
│   ├── lr_model.pkl
│   ├── scaler.pkl
│   ├── shap_background.csv
│   ├── model_metrics.json
│   └── *.png
```

---

## 🔬 Kullanılan Özellikler

| Özellik | Açıklama | Birim | Aralık |
|---------|----------|-------|--------|
| PM2.5 | İnce partikül madde | µg/m³ | 0–300 |
| PM10 | Partikül madde | µg/m³ | 0–400 |
| NO2 | Azot dioksit | µg/m³ | 0–200 |
| SO2 | Kükürt dioksit | µg/m³ | 0–150 |
| CO | Karbon monoksit | mg/m³ | 0–20 |
| Sıcaklık | Ortam sıcaklığı | °C | -10–45 |
| Nem | Bağıl nem | % | 0–100 |
| Rüzgar Hızı | Rüzgar hızı | m/s | 0–20 |
| Trafik Yoğunluğu | Trafik endeksi | — | 0–100 |
| Sanayi Aktivitesi | Sanayi endeksi | — | 0–100 |

---

## 📐 AQI Formülü (Sentetik Veri)

```
AQI = PM2.5×1.2 + PM10×0.5 + NO2×0.8 + SO2×0.6 + CO×5 + ε
```

> ⚠️ **Not:** Veri sentetik olarak üretilmiştir. Bu formül XAI yöntemlerini kontrollü biçimde test etmek amacıyla tasarlanmıştır. Gerçek EPA/WHO standartlarını birebir yansıtmaz.

---

## 🎯 AQI Kategorileri

| AQI | Kategori | Durum |
|-----|----------|-------|
| 0–50 | İyi | ✅ Sağlıklı |
| 51–100 | Orta | 🟡 Kabul edilebilir |
| 101–150 | Hassas Gruplar için Sağlıksız | 🟠 Dikkat |
| 151–200 | Sağlıksız | 🔴 Herkes etkilenir |
| 201–300 | Çok Sağlıksız | 🟣 Ciddi risk |
| 301+ | Tehlikeli | ⚫ Acil durum |

---

## 📊 Model Performansı

| Metrik | XGBoost (Test) | LinearReg (Test) |
|--------|---------------|-----------------|
| R² | **0.9366** | 0.8777 |
| RMSE | **25.09** | 34.85 |
| MAE | **19.74** | 26.85 |
| CV R² (5-Fold) | **0.939 ± 0.004** | 0.900 ± 0.012 |

---

## 🧠 XAI Yöntemleri

### Yerel XAI (Tek tahmin için)
- **SHAP Waterfall Plot** — Her özelliğin katkısını adım adım gösterir
- **SHAP Force Plot** — Katkıları tek eksende özetler
- **Faktör Katkı Tablosu** — Sayısal SHAP değerleri

### Global XAI (Tüm veri için)
- **Global SHAP Önem Sıralaması** — Ortalama |SHAP| değerleri
- **XGBoost Feature Importance** — Built-in önem skoru (SHAP ile karşılaştırma)
- **Partial Dependence Plot (PDP)** — Tek özelliğin marjinal etkisi

### Karşı-olgusal Analiz
- Her faktörü izole biçimde değiştirerek hedef AQI'ye ulaşmak için gereken minimum değişimi hesaplar

---

## 🛠️ Teknoloji Yığını

| Katman | Teknoloji |
|--------|-----------|
| Model | XGBoost, scikit-learn |
| XAI | SHAP (TreeExplainer) |
| Arayüz | Streamlit |
| Görselleştirme | Plotly, Matplotlib |
| Veri | Pandas, NumPy |

---

## ⚠️ Bilinen Sınırlılıklar

1. **Veri Sızıntısı (Data Leakage):** AQI hedef değişkeni doğrudan girdi özelliklerinden türetildiğinden model bu formülü ezberliyor. Yüksek R² bu nedenle beklenen bir sonuç.
2. **Sentetik Veri:** Gerçek sensör verisi kullanılmamıştır. Sonuçlar akademik/eğitim amaçlıdır.
3. **Zaman Serisi Yok:** Anlık ölçüm tahmini yapılmaktadır; zaman bağımlılığı modellenmemiştir.

---

## 📚 Kaynaklar

- Chen & Guestrin (2016) — XGBoost
- Lundberg & Lee (2017) — SHAP
- Ribeiro et al. (2016) — LIME
- World Health Organization (2023) — Hava Kalitesi Kılavuzları

---

## 📝 Lisans

Bu proje **Açıklanabilir Yapay Zeka** dersi kapsamında eğitim amaçlı geliştirilmiştir.
