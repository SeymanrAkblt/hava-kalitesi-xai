"""
Açıklanabilir Hava Kalitesi Tahmin Sistemi
Streamlit Dashboard
"""

import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Sayfa ayarları
st.set_page_config(
    page_title="Açıklanabilir Hava Kalitesi Sistemi",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Stil ayarları - Modern Light Theme
st.markdown("""
    <style>
    /* Genel sayfa teması - Açık ve Modern */
    * {
        transition: all 0.3s ease;
    }
    
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #f8fafb !important;
    }
    
    [data-testid="stMain"] {
        background-color: #ffffff !important;
    }
    
    /* Sidebar - Profesyonel beyaz */
    [data-testid="stSidebar"] {
        background: linear-gradient(135deg, #ffffff 0%, #f0f4f9 100%) !important;
        border-right: 1px solid #e0e6f0 !important;
        box-shadow: 2px 0 8px rgba(0, 0, 0, 0.05) !important;
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #1a1a1a !important;
        font-size: 16px !important;
    }
    
    [data-testid="stSidebar"] label {
        color: #2c3e50 !important;
        font-size: 15px !important;
        font-weight: 600 !important;
        margin-top: 8px !important;
    }
    
    [data-testid="stSidebar"] .stSlider {
        font-size: 15px !important;
    }
    
    [data-testid="stSidebar"] .stNumberInput {
        font-size: 15px !important;
    }
    
    [data-testid="stSidebar"] h2 {
        font-size: 22px !important;
        color: #6366f1 !important;
        font-weight: 700 !important;
        margin-top: 20px !important;
        margin-bottom: 12px !important;
    }
    
    [data-testid="stSidebar"] h3 {
        font-size: 16px !important;
        color: #2c3e50 !important;
        font-weight: 600 !important;
        margin-top: 16px !important;
        margin-bottom: 12px !important;
    }
    
    /* Ana başlık */
    .main-title {
        font-size: 48px;
        font-weight: 800;
        color: #0d9488;
        text-align: center;
        margin-bottom: 30px;
        letter-spacing: -0.5px;
    }
    
    /* Bölüm başlıkları */
    .section-title {
        font-size: 32px;
        font-weight: 700;
        color: #1a1a1a;
        margin-top: 30px;
        margin-bottom: 20px;
        border-bottom: 3px solid #10b981;
        padding-bottom: 12px;
        letter-spacing: -0.3px;
    }
    
    /* Tabs - Modern ve açık */
    [data-testid="stTabs"] {
        background-color: #ffffff !important;
    }
    
    [data-testid="stTabButtonContainer"] {
        background: linear-gradient(to right, #ffffff 0%, #f8fafb 100%);
        border-bottom: 2px solid #e0e6f0 !important;
        padding: 8px 16px;
    }
    
    [data-testid="stTabButtonContainer"] button {
        font-size: 16px !important;
        font-weight: 600 !important;
        padding: 12px 20px !important;
        color: #476283 !important;
        background-color: transparent !important;
        border: none !important;
        border-radius: 6px 6px 0 0 !important;
        transition: all 0.3s ease !important;
    }
    
    [data-testid="stTabButtonContainer"] button:hover {
        color: #6366f1 !important;
        background-color: #f0f4f9 !important;
    }
    
    [data-testid="stTabButtonContainer"] button[aria-selected="true"] {
        color: #6366f1 !important;
        border-bottom: 3px solid #6366f1 !important;
        background-color: #f8fafb !important;
    }
    
    /* Metrik kartları */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafb 100%);
        padding: 24px;
        border-radius: 12px;
        text-align: center;
        border: 2px solid #e5e7eb;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        border-color: #10b981;
        box-shadow: 0 4px 16px rgba(16, 185, 129, 0.12);
    }
    
    /* Başlıklar */
    h1, h2, h3, h4, h5, h6 {
        color: #1a1a1a !important;
    }
    
    h1 {
        font-size: 36px !important;
        font-weight: 800 !important;
        margin-bottom: 16px !important;
    }
    
    h2 {
        font-size: 28px !important;
        font-weight: 700 !important;
        margin-top: 24px !important;
        margin-bottom: 12px !important;
    }
    
    h3 {
        font-size: 22px !important;
        font-weight: 600 !important;
        margin-top: 20px !important;
        margin-bottom: 12px !important;
    }
    
    h4 {
        font-size: 18px !important;
        font-weight: 600 !important;
        color: #2c3e50 !important;
    }
    
    /* Input fields - Modern */
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] > div > div {
        background-color: #ffffff !important;
        border: 2px solid #d0d9e6 !important;
        border-radius: 8px !important;
        color: #1a1a1a !important;
        font-size: 14px !important;
        padding: 10px 12px !important;
        transition: all 0.3s ease !important;
    }
    
    [data-testid="stNumberInput"] input:hover,
    [data-testid="stTextInput"] input:hover,
    [data-testid="stSelectbox"] > div > div:hover {
        border-color: #10b981 !important;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.08) !important;
    }
    
    [data-testid="stNumberInput"] input:focus,
    [data-testid="stTextInput"] input:focus {
        border-color: #10b981 !important;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.12) !important;
    }
    
    /* Slider - Modern */
    [data-testid="stSlider"] {
        padding: 12px 0;
    }
    
    [data-testid="stSlider"] .stSlider > div {
        background-color: transparent !important;
    }
    
    /* Grafikler ve Plotly */
    .plotly-graph-div {
        background-color: #ffffff !important;
        border-radius: 12px !important;
    }
    
    [data-testid="stPlotlyChart"] {
        border-radius: 12px !important;
    }
    
    /* Info/Warning boxes */
    .stAlert {
        border-radius: 12px !important;
        border-left: 4px solid #10b981 !important;
        background: linear-gradient(135deg, #f0fdf4 0%, #ecfdf5 100%) !important;
        color: #065f46 !important;
    }
    
    [data-testid="stAlert"] {
        background: linear-gradient(135deg, #f0fdf4 0%, #ecfdf5 100%) !important;
        border-radius: 12px !important;
        border-left: 4px solid #10b981 !important;
        padding: 16px 20px !important;
    }
    
    /* Buttons - Modern */
    button {
        font-size: 15px !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 12px 24px !important;
        background: linear-gradient(135deg, #6366f1 0%, #10b981 100%) !important;
        color: white !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 2px 8px rgba(99, 102, 241, 0.2) !important;
    }
    
    button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.3) !important;
    }
    
    button:active {
        transform: translateY(0) !important;
    }
    
    /* Tablolar - Modern */
    [data-testid="dataframe"] {
        border-radius: 12px !important;
        border: 1px solid #e0e6f0 !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05) !important;
    }
    
    [data-testid="dataframe"] th {
        background: linear-gradient(135deg, #f0f4f9 0%, #e8eef5 100%) !important;
        color: #2c3e50 !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #d0d9e6 !important;
    }
    
    [data-testid="dataframe"] td {
        border-bottom: 1px solid #e8eef5 !important;
        color: #1a1a1a !important;
    }
    
    [data-testid="dataframe"] tr:hover td {
        background-color: #f8fafb !important;
    }
    
    /* Expandable sections */
    [data-testid="stExpander"] {
        border: 1px solid #e0e6f0 !important;
        border-radius: 8px !important;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.04) !important;
    }
    
    [data-testid="stExpander"] summary {
        color: #2c3e50 !important;
        font-weight: 600 !important;
    }
    
    /* Metin */
    p, span, div {
        color: #1a1a1a !important;
    }
    
    .stCaption {
        color: #666d7a !important;
        font-size: 13px !important;
    }
    
    /* Divider */
    hr {
        border-color: #e0e6f0 !important;
        margin: 24px 0 !important;
    }
    
    /* Markdown */
    [data-testid="stMarkdownContainer"] {
        color: #1a1a1a !important;
    }
    
    /* Loading spinner */
    .stSpinner > div {
        border-color: #0066cc !important;
        border-right-color: transparent !important;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Modeli yükle"""
    try:
        model = joblib.load('air_quality_model.pkl')
        return model
    except FileNotFoundError:
        st.error("❌ 'air_quality_model.pkl' bulunamadı. Lütfen önce 'train_model.py' dosyasını çalıştırın.")
        return None
    except Exception as e:
        st.error(f"❌ Model yüklenirken hata oluştu: {e}")
        return None

@st.cache_resource
def load_lr_model():
    try:
        return joblib.load('lr_model.pkl'), joblib.load('scaler.pkl')
    except FileNotFoundError:
        st.error("❌ 'lr_model.pkl' veya 'scaler.pkl' bulunamadı. Lütfen önce 'train_model.py' dosyasını çalıştırın.")
        return None, None
    except Exception as e:
        st.error(f"❌ Doğrusal model yüklenirken hata oluştu: {e}")
        return None, None

@st.cache_data
def load_data():
    try:
        return pd.read_csv('air_quality_data.csv')
    except FileNotFoundError:
        st.error("❌ 'air_quality_data.csv' bulunamadı. Lütfen önce 'data_generator.py' dosyasını çalıştırın.")
        return None
    except Exception as e:
        st.error(f"❌ Veri yüklenirken hata oluştu: {e}")
        return None

@st.cache_data
def load_metrics():
    try:
        with open('model_metrics.json', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        st.error("❌ 'model_metrics.json' bulunamadı. Lütfen önce 'train_model.py' dosyasını çalıştırın.")
        return None
    except Exception as e:
        st.error(f"❌ Metrikler yüklenirken hata oluştu: {e}")
        return None

@st.cache_data
def load_shap_background():
    try:
        return pd.read_csv('shap_background.csv')
    except FileNotFoundError:
        st.error("❌ 'shap_background.csv' bulunamadı. Lütfen önce 'train_model.py' dosyasını çalıştırın.")
        return None
    except Exception as e:
        st.error(f"❌ SHAP arka plan verisi yüklenirken hata oluştu: {e}")
        return None

# ---------------------------------------------------------------------------
# DAĞILIM DIŞI GİRDİ KONTROLÜ
# ---------------------------------------------------------------------------
def check_input_distribution(input_dict, feature_stats):
    """Girdi değerlerinin eğitim dağılımı içinde olup olmadığını kontrol eder."""
    warnings = []
    for feat, val in input_dict.items():
        stats = feature_stats.get(feat)
        if stats is None:
            continue
        if val < stats['p5'] or val > stats['p95']:
            warnings.append(
                f"**{feat}** = {val:.1f}  "
                f"(Eğitim verisi %5–%95 aralığı: {stats['p5']:.1f} – {stats['p95']:.1f})"
            )
    return warnings

# ---------------------------------------------------------------------------
# KARŞI-OLGUSAL ANALİZ  ("Ne yaparsam iyi olur?")
# ---------------------------------------------------------------------------
def compute_counterfactual(model, input_data, current_aqi, target_category_threshold=100):
    """
    Her özelliği tek tek değiştirerek AQI'yi hedefe indirmek için gereken
    minimum değişimi hesaplar.
    target_category_threshold: Bu AQI değerinin altına inmeyi hedefliyoruz.
    """
    results = []
    feature_names = list(input_data.columns)
    base_vals = input_data.values[0].copy()

    # Hangi yönde değiştirilmeli (azaltıcı mı, artırıcı mı)?
    direction_map = {
        'PM2.5': -1, 'PM10': -1, 'NO2': -1, 'SO2': -1, 'CO': -1,
        'Sıcaklık': 1, 'Nem': -1, 'Rüzgar_Hızı': 1,
        'Trafik_Yoğunluğu': -1, 'Sanayi_Aktivitesi': -1,
    }
    bounds_map = {
        'PM2.5': (0, 300), 'PM10': (0, 400), 'NO2': (0, 200),
        'SO2': (0, 150), 'CO': (0, 20), 'Sıcaklık': (-10, 45),
        'Nem': (0, 100), 'Rüzgar_Hızı': (0, 20),
        'Trafik_Yoğunluğu': (0, 100), 'Sanayi_Aktivitesi': (0, 100),
    }
    units = {
        'PM2.5': 'µg/m³', 'PM10': 'µg/m³', 'NO2': 'µg/m³',
        'SO2': 'µg/m³', 'CO': 'mg/m³', 'Sıcaklık': '°C',
        'Nem': '%', 'Rüzgar_Hızı': 'm/s',
        'Trafik_Yoğunluğu': '/100', 'Sanayi_Aktivitesi': '/100',
    }

    for i, feat in enumerate(feature_names):
        test_vals = base_vals.copy()
        direction = direction_map.get(feat, -1)
        lo, hi = bounds_map.get(feat, (0, 100))
        step = (hi - lo) / 100

        # Binary search: ne kadar değişince target_aqi'yi geçiyor?
        found_val     = None
        new_aqi_found = None
        for pct in range(5, 101, 5):
            new_val = base_vals[i] + direction * pct * step
            new_val = np.clip(new_val, lo, hi)
            test_vals[i] = new_val
            test_df = pd.DataFrame([test_vals], columns=feature_names)
            new_aqi = model.predict(test_df)[0]
            if new_aqi <= target_category_threshold:
                found_val = new_val
                new_aqi_found = new_aqi
                break

        change = found_val - base_vals[i] if found_val is not None else None
        results.append({
            'Özellik': feat,
            'Mevcut Değer': base_vals[i],
            'Hedef Değer': found_val,
            'Değişim': change,
            'Birim': units.get(feat, ''),
            'Yeni AQI': new_aqi_found if found_val is not None else None,
            'Mümkün mü?': '✅ Evet' if found_val is not None else '❌ Tek başına yeterli değil',
        })

    return pd.DataFrame(results)

# ---------------------------------------------------------------------------
# PDP — Partial Dependence Plot
# ---------------------------------------------------------------------------
def compute_global_shap(_model, background_df):
    """Global SHAP hesaplamalarını hesapla."""
    try:
        global_explainer   = shap.TreeExplainer(_model)
        global_shap_values = global_explainer(background_df)
        mean_abs_shap      = np.abs(global_shap_values.values).mean(axis=0)
        global_shap_df     = pd.DataFrame({
            'Özellik':     background_df.columns,
            'Ortalama |SHAP|': mean_abs_shap,
        }).sort_values('Ortalama |SHAP|', ascending=True)
        return global_shap_df
    except Exception as e:
        st.error(f"❌ SHAP Hatası: {e}")
        return None

def compute_pdp(_model, background_df, feature_name, n_points=40):
    """Tek bir özellik için Partial Dependence hesaplar."""
    try:
        feature_vals = np.linspace(
            background_df[feature_name].quantile(0.02),
            background_df[feature_name].quantile(0.98),
            n_points
        )
        mean_preds = []
        for val in feature_vals:
            temp = background_df.copy()
            temp[feature_name] = val
            mean_preds.append(_model.predict(temp).mean())
        return feature_vals, np.array(mean_preds)
    except Exception as e:
        st.error(f"❌ PDP Hatası: {e}")
        return None, None

def get_aqi_category(aqi):
    """AQI kategorisini belirle"""
    if aqi <= 50:
        return "İyi", "#00e400"
    elif aqi <= 100:
        return "Orta", "#ffff00"
    elif aqi <= 150:
        return "Hassas Gruplar için Sağlıksız", "#ff7e00"
    elif aqi <= 200:
        return "Sağlıksız", "#ff0000"
    elif aqi <= 300:
        return "Çok Sağlıksız", "#8f3f97"
    else:
        return "Tehlikeli", "#7e0023"

def generate_human_explanation(shap_vals, feature_names, feature_values, prediction, category):
    """
    SHAP değerlerini insanın anlayacağı Türkçe açıklamaya çevirir.
    Hangi faktörler neden kötü/iyi olduğunu somut değerler ve eşiklerle anlatır.
    """
    # --- Güvenli sınırlar (WHO/EPA referans) ---
    thresholds = {
        'PM2.5':             {'birim': 'µg/m³', 'iyi': 12,  'orta': 35,  'kötü': 75,
                              'açıklama': 'ince partikül madde (PM2.5)'},
        'PM10':              {'birim': 'µg/m³', 'iyi': 50,  'orta': 100, 'kötü': 250,
                              'açıklama': 'kaba partikül madde (PM10)'},
        'NO2':               {'birim': 'µg/m³', 'iyi': 40,  'orta': 100, 'kötü': 200,
                              'açıklama': 'azot dioksit (NO2) — egzoz gazı'},
        'SO2':               {'birim': 'µg/m³', 'iyi': 20,  'orta': 60,  'kötü': 150,
                              'açıklama': 'kükürt dioksit (SO2) — sanayi gazı'},
        'CO':                {'birim': 'mg/m³', 'iyi': 4,   'orta': 10,  'kötü': 20,
                              'açıklama': 'karbon monoksit (CO) — yanma gazı'},
        'Sıcaklık':          {'birim': '°C',    'iyi': None, 'orta': None, 'kötü': None,
                              'açıklama': 'sıcaklık'},
        'Nem':               {'birim': '%',     'iyi': None, 'orta': None, 'kötü': None,
                              'açıklama': 'nem'},
        'Rüzgar_Hızı':       {'birim': 'm/s',   'iyi': 5,   'orta': 2,   'kötü': 0.5,
                              'açıklama': 'rüzgar hızı'},
        'Trafik_Yoğunluğu':  {'birim': '/100',  'iyi': 40,  'orta': 65,  'kötü': 80,
                              'açıklama': 'trafik yoğunluğu'},
        'Sanayi_Aktivitesi': {'birim': '/100',  'iyi': 30,  'orta': 60,  'kötü': 75,
                              'açıklama': 'sanayi aktivitesi'},
    }

    def kirletici_seviye(feat, val):
        t = thresholds.get(feat, {})
        if t.get('iyi') is None:
            return None
        if feat == 'Rüzgar_Hızı':
            # Rüzgar için ters mantık: düşük rüzgar = kötü
            if val >= t['iyi']:   return 'iyi'
            if val >= t['orta']:  return 'orta'
            return 'kötü'
        if val <= t['iyi']:   return 'iyi'
        if val <= t['orta']:  return 'orta'
        if val <= t['kötü']:  return 'yüksek'
        return 'çok yüksek'

    # SHAP değerlerine göre sırala
    pairs = list(zip(feature_names, feature_values, shap_vals))
    artiran  = sorted([p for p in pairs if p[2] > 0],  key=lambda x: -x[2])   # en çok kötüleştiren
    azaltan  = sorted([p for p in pairs if p[2] < 0],  key=lambda x:  x[2])   # en çok iyileştiren

    # --- Neden bu kadar kötü / iyi? cümleler ---
    neden_kotü = []
    for feat, val, sv in artiran[:3]:   # en etkili 3 faktör
        t = thresholds.get(feat, {})
        seviye = kirletici_seviye(feat, val)
        aciklama = t.get('açıklama', feat)
        birim    = t.get('birim', '')

        if feat == 'Rüzgar_Hızı':
            if val < 2:
                neden_kotü.append(f"**Rüzgar hızı çok düşük ({val:.1f} m/s)** — kirleticiler havada dağılamıyor ve birikti.")
            else:
                neden_kotü.append(f"**Rüzgar hızı ({val:.1f} m/s)** bu tahmin üzerinde artırıcı etki yaptı.")
        elif feat == 'Sıcaklık':
            if val < 5:
                neden_kotü.append(f"**Soğuk hava ({val:.1f} °C)** kirleticilerin atmosferde kalmasına yol açıyor.")
            else:
                neden_kotü.append(f"**Sıcaklık ({val:.1f} °C)** hava karışımını olumsuz etkiliyor.")
        elif feat == 'Nem':
            neden_kotü.append(f"**Yüksek nem (%{val:.0f})** partikül maddelerin havada asılı kalmasını kolaylaştırıyor.")
        elif seviye in ('yüksek', 'çok yüksek'):
            sinir = t.get('iyi')
            kat = round(val / sinir, 1) if sinir and sinir > 0 else None
            kat_str = f" — güvenli sınırın ({sinir} {birim}) **{kat}x üzerinde**" if kat else ""
            neden_kotü.append(f"**{aciklama.capitalize()} {val:.1f} {birim}{kat_str}**")
        elif seviye == 'orta':
            neden_kotü.append(f"**{aciklama.capitalize()} orta seviyede ({val:.1f} {birim})** — kabul edilebilir sınırı aşıyor.")
        else:
            neden_kotü.append(f"**{aciklama.capitalize()} ({val:.1f} {birim})** tahmin üzerinde artırıcı etki yaptı.")

    neden_iyi = []
    for feat, val, sv in azaltan[:2]:   # en çok iyileştiren 2 faktör
        t = thresholds.get(feat, {})
        aciklama = t.get('açıklama', feat)
        birim    = t.get('birim', '')
        if feat == 'Rüzgar_Hızı' and val >= 5:
            neden_iyi.append(f"**Rüzgar hızı ({val:.1f} m/s) iyi** — kirleticileri dağıtıyor.")
        elif feat == 'Sıcaklık' and val > 15:
            neden_iyi.append(f"**Sıcaklık ({val:.1f} °C)** hava karışımını destekliyor.")
        else:
            seviye = kirletici_seviye(feat, val)
            if seviye == 'iyi':
                neden_iyi.append(f"**{aciklama.capitalize()} ({val:.1f} {birim}) güvenli sınırda** — olumlu katkı sağladı.")
            else:
                neden_iyi.append(f"**{aciklama.capitalize()} ({val:.1f} {birim})** azaltıcı etki yaptı.")

    # --- Sağlık tavsiyesi ---
    tavsiye_map = {
        "İyi":                                "Hava kalitesi mükemmel. Dışarıda vakit geçirebilirsiniz.",
        "Orta":                               "Hava kalitesi kabul edilebilir, ancak aşırı hassas bireyler dikkat etmeli.",
        "Hassas Gruplar için Sağlıksız":      "Çocuklar, yaşlılar ve astım hastaları dışarıda yoğun aktiviteden kaçınmalı.",
        "Sağlıksız":                          "Herkes etkilenebilir. Uzun süreli dış mekan aktiviteleri sınırlandırılmalı. Maske takılması önerilir.",
        "Çok Sağlıksız":                      "Ciddi sağlık riski! Dışarı çıkmaktan kaçının. Pencere ve kapıları kapalı tutun.",
        "Tehlikeli":                           "ACİL DURUM! Zorunlu olmadıkça dışarı çıkmayın. Solunum cihazı veya N95 maske kullanın.",
    }
    tavsiye = tavsiye_map.get(category, "")

    return neden_kotü, neden_iyi, tavsiye


def create_gauge_chart(aqi_value):
    """AQI gösterge grafiği"""
    category, color = get_aqi_category(aqi_value)
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=aqi_value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Hava Kalitesi İndeksi (AQI)", 'font': {'size': 24}},
        delta={'reference': 50, 'increasing': {'color': "red"}},
        gauge={
            'axis': {'range': [None, 500], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#00e400'},
                {'range': [50, 100], 'color': '#ffff00'},
                {'range': [100, 150], 'color': '#ff7e00'},
                {'range': [150, 200], 'color': '#ff0000'},
                {'range': [200, 300], 'color': '#8f3f97'},
                {'range': [300, 500], 'color': '#7e0023'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': aqi_value
            }
        }
    ))
    
    fig.update_layout(height=400)
    return fig, category

def plot_shap_waterfall(shap_values, feature_names, feature_values):
    """SHAP waterfall graıfi"""
    fig, ax = plt.subplots(figsize=(12, 8))
    plt.sca(ax)
    shap.plots.waterfall(shap_values[0], show=False)
    
    # Arka plan beyaz yap
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#cccccc')
    ax.spines['bottom'].set_color('#cccccc')
    ax.tick_params(colors='#333333')
    ax.xaxis.label.set_color('#333333')
    ax.yaxis.label.set_color('#333333')
    
    plt.title("SHAP Waterfall Graıfi - Her Faktörün AQI'ye Katkısı", 
              fontsize=18, fontweight='bold', color='#2c3e50', pad=20)
    plt.tight_layout()
    return fig

def plot_shap_force_plotly(shap_vals, base_value, feature_names, feature_values):
    """SHAP Force Plot - Plotly ile (güvenilir görselleştirme)"""
    vals = shap_vals[0].values
    # Her özelliğin adı + değeri birleştirilmiş etiket
    labels = [f"{n}\n({v:.1f})" for n, v in zip(feature_names, feature_values)]
    colors = ['#e74c3c' if v > 0 else '#27ae60' for v in vals]

    # Sırala: en etkili üstte
    sorted_idx = np.argsort(np.abs(vals))[::-1]
    sorted_labels = [labels[i] for i in sorted_idx]
    sorted_vals = [vals[i] for i in sorted_idx]
    sorted_colors = [colors[i] for i in sorted_idx]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=sorted_vals,
        y=sorted_labels,
        orientation='h',
        marker_color=sorted_colors,
        marker_line=dict(color='rgba(0,0,0,0.1)', width=1),
        text=[f"+{v:.2f}" if v > 0 else f"{v:.2f}" for v in sorted_vals],
        textposition='auto',
        textfont=dict(size=12, color='#2c3e50'),
        hovertemplate="<b>%{y}</b><br>SHAP değeri: %{x:.3f}<extra></extra>",
        hoverlabel=dict(bgcolor='white', font_size=13),
    ))
    fig.add_vline(x=0, line_width=2, line_color='#34495e')
    fig.update_layout(
        title=dict(text=f"🎯 SHAP Force Analizi  |  Temel: {base_value:.1f}  →  Tahmin: {base_value + sum(vals):.1f}",
                  font=dict(size=18, color='#2c3e50', family='Arial, sans-serif')),
        xaxis_title="SHAP Katkısı (AQI'ye Etki)",
        yaxis_title="Özellik (Gırılen Değer)",
        xaxis_title_font=dict(size=14, color='#2c3e50'),
        yaxis_title_font=dict(size=14, color='#2c3e50'),
        height=500,
        plot_bgcolor='#f8f9fa',
        paper_bgcolor='#ffffff',
        font=dict(size=13, color='#2c3e50', family='Arial, sans-serif'),
        xaxis=dict(
            zeroline=True, 
            zerolinecolor='#34495e', 
            zerolinewidth=2,
            gridcolor='#ecf0f1',
            linecolor='#bdc3c7',
            linewidth=1,
            tickfont=dict(size=12, color='#2c3e50'),
        ),
        yaxis=dict(
            gridcolor='#ecf0f1',
            linecolor='#bdc3c7',
            linewidth=1,
            tickfont=dict(size=12, color='#2c3e50'),
        ),
        margin=dict(l=200, r=100, t=80, b=60),
        hovermode='closest',
    )
    return fig

def main():
    # Başlık
    st.markdown('<div class="main-title">🌍 Açıklanabilir Hava Kalitesi Tahmin Sistemi</div>',
                unsafe_allow_html=True)

    # Artifact'ları yükle
    model      = load_model()
    df         = load_data()
    metrics    = load_metrics()
    bg_df      = load_shap_background()
    lr, scaler = load_lr_model()

    if model is None:
        st.error("⚠️ Model bulunamadı! Önce `python train_model.py` çalıştırın.")
        return
    if df is None:
        st.error("⚠️ Veri bulunamadı! Önce `python data_generator.py` çalıştırın.")
        return

    feature_stats = metrics.get('feature_stats', {}) if metrics else {}

    # ── Sidebar ──────────────────────────────────────────────────────────────
    st.sidebar.header("📊 Çevresel Faktörler")
    st.sidebar.markdown("---")
    st.sidebar.subheader("💨 Hava Kirleticileri")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        pm25 = st.slider("PM2.5 (µg/m³)", 0.0, 300.0, 50.0, 1.0)
    with col2:
        pm25 = st.number_input("PM2.5", 0.0, 300.0, pm25, 1.0, label_visibility="collapsed")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        pm10 = st.slider("PM10 (µg/m³)", 0.0, 400.0, 75.0, 1.0)
    with col2:
        pm10 = st.number_input("PM10", 0.0, 400.0, pm10, 1.0, label_visibility="collapsed")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        no2 = st.slider("NO2 (µg/m³)", 0.0, 200.0, 40.0, 1.0)
    with col2:
        no2 = st.number_input("NO2", 0.0, 200.0, no2, 1.0, label_visibility="collapsed")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        so2 = st.slider("SO2 (µg/m³)", 0.0, 150.0, 20.0, 1.0)
    with col2:
        so2 = st.number_input("SO2", 0.0, 150.0, so2, 1.0, label_visibility="collapsed")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        co = st.slider("CO (mg/m³)", 0.0, 20.0, 2.0, 0.1)
    with col2:
        co = st.number_input("CO", 0.0, 20.0, co, 0.1, label_visibility="collapsed")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("🌡️ Hava Koşulları")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        temperature = st.slider("Sıcaklık (°C)", -10.0, 45.0, 20.0, 0.5)
    with col2:
        temperature = st.number_input("Sıcaklık", -10.0, 45.0, temperature, 0.5, label_visibility="collapsed")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        humidity = st.slider("Nem (%)", 0.0, 100.0, 60.0, 1.0)
    with col2:
        humidity = st.number_input("Nem", 0.0, 100.0, humidity, 1.0, label_visibility="collapsed")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        wind_speed = st.slider("Rüzgar Hızı (m/s)", 0.0, 20.0, 3.0, 0.1)
    with col2:
        wind_speed = st.number_input("Rüzgar Hızı", 0.0, 20.0, wind_speed, 0.1, label_visibility="collapsed")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("🏭 İnsan Aktivitesi")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        traffic = st.slider("Trafik Yoğunluğu (0-100)", 0.0, 100.0, 50.0, 1.0)
    with col2:
        traffic = st.number_input("Trafik", 0.0, 100.0, traffic, 1.0, label_visibility="collapsed")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        industrial = st.slider("Sanayi Aktivitesi (0-100)", 0.0, 100.0, 30.0, 1.0)
    with col2:
        industrial = st.number_input("Sanayi", 0.0, 100.0, industrial, 1.0, label_visibility="collapsed")
    
    predict_button = st.sidebar.button("🔮 Tahmin Yap", type="primary", use_container_width=True)

    input_data = pd.DataFrame({
        'PM2.5': [pm25], 'PM10': [pm10], 'NO2': [no2], 'SO2': [so2], 'CO': [co],
        'Sıcaklık': [temperature], 'Nem': [humidity], 'Rüzgar_Hızı': [wind_speed],
        'Trafik_Yoğunluğu': [traffic], 'Sanayi_Aktivitesi': [industrial],
    })
    
    # ── SEKMELEr ─────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Tahmin & Yerel XAI",
        "🔄 Karşı-olgusal Analiz",
        "🌐 Global XAI",
        "📊 Model Güvenilirliği",
    ])
    
    # Tab başlıklarının stilini güncelle
    st.markdown("""
        <style>
        [data-testid="stTabButtonContainer"] button {
            font-size: 18px !important;
            font-weight: 700 !important;
            padding: 16px 20px !important;
            color: #2c3e50 !important;
        }
        [data-testid="stTabButtonContainer"] button[aria-selected="true"] {
            border-radius: 8px 8px 0 0;
            box-shadow: 0 -2px 8px rgba(0,0,0,0.1) !important;
        }
        </style>
    """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════
    # TAB 1 — TAHMİN & YEREL XAI
    # ════════════════════════════════════════════════════════════════════════
    with tab1:
        if not predict_button:
            st.markdown("---")
            st.info("👈 Sol panelden değerleri girin ve **Tahmin Yap** butonuna tıklayın.", icon="ℹ️")

            # İstatistikler
            st.markdown('<div class="section-title">📊 Veri İstatistikleri</div>', unsafe_allow_html=True)
            col1, col2, col3, col4 = st.columns(4, gap="large")
            with col1:
                st.metric("Toplam Veri", f"{len(df):,}", delta=None)
            with col2:
                st.metric("Ort. AQI", f"{df['AQI'].mean():.1f}", delta=None)
            with col3:
                st.metric("Maks. AQI", f"{df['AQI'].max():.1f}", delta=None)
            with col4:
                st.metric("Min. AQI", f"{df['AQI'].min():.1f}", delta=None)

            st.markdown("---")

            # Grafikler
            col1, col2 = st.columns(2, gap="large")
            with col1:
                st.markdown("#### 📈 AQI Dağılımı")
                fig = px.histogram(df, x='AQI', nbins=50,
                                   title=None,
                                   color_discrete_sequence=['#3498db'])
                fig.update_layout(
                    xaxis_title="AQI Değeri",
                    yaxis_title="Frekans",
                    plot_bgcolor='#f8f9fa',
                    paper_bgcolor='#ffffff',
                    height=400,
                    hovermode='x unified',
                    font=dict(size=12, color='#2c3e50'),
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("#### 🔗 Kirletici Korelasyon Matrisi")
                corr = df[['PM2.5','PM10','NO2','SO2','CO','AQI']].corr()
                fig  = px.imshow(corr, text_auto='.2f', aspect="auto",
                                 title=None,
                                 color_continuous_scale='RdBu_r')
                fig.update_layout(
                    plot_bgcolor='#ffffff',
                    paper_bgcolor='#ffffff',
                    height=400,
                    font=dict(size=12, color='#2c3e50'),
                )
                st.plotly_chart(fig, use_container_width=True)

        if predict_button:
            # Session state'i diğer sekmeler için güncelle
            st.session_state['prediction_made'] = True
            st.session_state['prediction_data'] = input_data.copy()

            # ── Tahmin ───────────────────────────────────────────────────────
            prediction = model.predict(input_data)[0]
            gauge_fig, category = create_gauge_chart(prediction)

            # ── Dağılım dışı uyarısı ─────────────────────────────────────────
            if feature_stats:
                input_dict = {c: float(input_data[c].iloc[0]) for c in input_data.columns}
                dist_warnings = check_input_distribution(input_dict, feature_stats)
                if dist_warnings:
                    with st.expander("⚠️ Dağılım Dışı Girdi Uyarısı — Tahmin güvenilirliği düşebilir", expanded=True):
                        st.warning(
                            "Aşağıdaki özellikler eğitim verisinin normal aralığı dışında. "
                            "Model bu bölgede daha az güvenilirdir:\n\n" +
                            "\n".join(f"- {w}" for w in dist_warnings)
                        )

            st.markdown("---")

            # ── Gösterge + Girdi tablosu ──────────────────────────────────────
            col1, col2 = st.columns([1.2, 1], gap="large")
            with col1:
                st.markdown('<div class="section-title">📈 Tahmin Sonucu</div>', unsafe_allow_html=True)
                st.plotly_chart(gauge_fig, use_container_width=True)

                category_color_map = {
                    "İyi": "#00e400",
                    "Orta": "#ffff00",
                    "Hassas Gruplar için Sağlıksız": "#ff7e00",
                    "Sağlıksız": "#ff0000",
                    "Çok Sağlıksız": "#8f3f97",
                    "Tehlikeli": "#7e0023",
                }
                category_text_map = {
                    "İyi": "✅ İyi - Sağlıklı",
                    "Orta": "🟡 Orta - Kabul Edilebilir",
                    "Hassas Gruplar için Sağlıksız": "⚠️ Hassas Gruplar için Sağlıksız",
                    "Sağlıksız": "❌ Sağlıksız",
                    "Çok Sağlıksız": "🔴 Çok Sağlıksız",
                    "Tehlikeli": "💀 Tehlikeli - Acil",
                }

                cat_color = category_color_map.get(category, "#999999")
                cat_text = category_text_map.get(category, category)

                st.markdown(f"""
                <div style='
                    background: linear-gradient(135deg, {cat_color}22 0%, {cat_color}11 100%);
                    border: 2px solid {cat_color};
                    border-radius: 12px;
                    padding: 16px;
                    text-align: center;
                    margin: 12px 0;
                '>
                    <h3 style='margin: 0; color: {cat_color}; font-size: 20px;'>{cat_text}</h3>
                </div>
                """, unsafe_allow_html=True)

                if metrics:
                    res_std = metrics['metrics']['XGBoost'].get('residual_std', 0)
                    st.info(f"📏 Tahmin belirsizliği: ±{res_std:.1f} AQI (eğitim seti residual std)", icon="ℹ️")

            with col2:
                st.markdown('<div class="section-title">🎯 Girdi Değerleri</div>', unsafe_allow_html=True)
                input_df = pd.DataFrame({
                    'Parametre': ['PM2.5','PM10','NO2','SO2','CO','Sıcaklık','Nem','Rüzgar Hızı','Trafik','Sanayi'],
                    'Değer':     [f"{pm25:.1f} µg/m³", f"{pm10:.1f} µg/m³", f"{no2:.1f} µg/m³",
                                  f"{so2:.1f} µg/m³", f"{co:.2f} mg/m³", f"{temperature:.1f} °C",
                                  f"{humidity:.1f} %", f"{wind_speed:.1f} m/s",
                                  f"{traffic:.1f}/100", f"{industrial:.1f}/100"],
                })
                st.dataframe(
                    input_df.style.format().set_properties(
                        **{'background-color': '#f8f9fa', 'border': '1px solid #ddd'}
                    ),
                    use_container_width=True,
                    hide_index=True,
                    height=350
                )

            # ── SHAP hesapla ──────────────────────────────────────────────────
            explainer   = shap.TreeExplainer(model)
            shap_values = explainer(input_data)
            sv_array    = shap_values.values[0]

            # ── İnsan dili açıklama kutusu ────────────────────────────────────
            st.markdown("---")
            neden_kötü, neden_iyi, tavsiye = generate_human_explanation(
                sv_array, list(input_data.columns), input_data.values[0], prediction, category
            )
            bg_color_map = {
                "İyi": "#d4edda", "Orta": "#fff3cd",
                "Hassas Gruplar için Sağlıksız": "#ffe5b4",
                "Sağlıksız": "#f8d7da", "Çok Sağlıksız": "#ffebee", "Tehlikeli": "#ffcdd2",
            }
            border_color_map = {
                "İyi": "#28a745", "Orta": "#ffc107",
                "Hassas Gruplar için Sağlıksız": "#fd7e14",
                "Sağlıksız": "#dc3545", "Çok Sağlıksız": "#dc3545", "Tehlikeli": "#c41c3b",
            }
            bg_col     = bg_color_map.get(category, "#f8f9fa")
            border_col = border_color_map.get(category, "#6c757d")
            kötü_html  = "".join(f"<li>{s}</li>" for s in neden_kötü)
            iyi_html   = ""
            if neden_iyi:
                iyi_items = "".join(f"<li>{s}</li>" for s in neden_iyi)
                iyi_html  = f"<p style='margin-top:12px;font-size:15px;'>✅ <strong>Olumlu etkiler:</strong></p><ul style='font-size:15px;color:#155724;'>{iyi_items}</ul>"
            st.markdown(f"""
            <div style='background-color:{bg_col};border-left:6px solid {border_col};
                        border-radius:8px;padding:20px 24px;margin-bottom:16px;'>
              <h3 style='margin-top:0;color:{border_col};'>🩺 Bu hava neden <u>{category}</u>?</h3>
              <p style='font-size:15px;'>AQI = <strong>{prediction:.0f}</strong>. Buna yol açan başlıca sebepler:</p>
              <ul style='font-size:15px;color:#721c24;'>{kötü_html}</ul>
              {iyi_html}
              <hr style='border-color:{border_col};opacity:0.3;'/>
              <p style='font-size:15px;margin-bottom:0;'>💊 <strong>Sağlık Tavsiyesi:</strong> {tavsiye}</p>
            </div>""", unsafe_allow_html=True)

            # ── SHAP Teknik Grafikler ─────────────────────────────────────────
            st.markdown("---")
            st.markdown('<div class="section-title">🔬 Teknik SHAP Analizi</div>', unsafe_allow_html=True)
            st.caption("Bu grafikler modelin **bu spesifik tahmin** için her faktöre verdiği ağırlığı gösterir (Lokal XAI).")
            st.markdown("")

            with st.spinner("⏳ SHAP grafikleri hazırlanıyor..."):
                col1, col2 = st.columns(2, gap="large")
                with col1:
                    st.markdown("#### 📊 SHAP Waterfall")
                    st.pyplot(plot_shap_waterfall(shap_values, input_data.columns, input_data.values[0]), use_container_width=True)

                with col2:
                    st.markdown("#### 📉 Faktör Katkı Tablosu")
                    shap_df = pd.DataFrame({
                        'Özellik':      input_data.columns,
                        'Değer':        input_data.values[0].round(2),
                        'SHAP Katkısı': sv_array.round(3),
                    })
                    shap_df['Etki'] = shap_df['SHAP Katkısı'].apply(
                        lambda x: '🔴 AQI Artırır' if x > 0 else '🟢 AQI Azaltır'
                    )
                    shap_df = shap_df.sort_values('SHAP Katkısı', key=abs, ascending=False)
                    st.dataframe(
                        shap_df.style.format({
                            'Değer': '{:.2f}',
                            'SHAP Katkısı': '{:.3f}'
                        }).set_properties(
                            **{'background-color': '#f8f9fa', 'border': '1px solid #ddd'}
                        ),
                        use_container_width=True,
                        hide_index=True,
                        height=400
                    )

            st.markdown("---")
            st.markdown("#### 🎯 SHAP Force Plot - Kuvvet Analizi")
            force_fig = plot_shap_force_plotly(
                shap_values, explainer.expected_value,
                list(input_data.columns), input_data.values[0]
            )
            st.plotly_chart(force_fig, use_container_width=True)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("🔴 **Kırmızı**")
                st.caption("AQI'yi artırıyor")
            with col2:
                st.markdown("🟢 **Yeşil**")
                st.caption("AQI'yi azaltıyor")
            with col3:
                st.markdown("📏 **Çubuk Uzunluğu**")
                st.caption("Etki büyüklüğü")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 2 — KARŞI-OLGUSAL ANALİZ
    # ════════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("#### 🔄 Karşı-olgusal Analiz — Hava Kalitesini İyileştirmek İçin Ne Yapılmalı?")
        st.info("""
        **Karşı-olgusal açıklanabilirlik** (Counterfactual Explanation), XAI'nin en önemli 
        bileşenlerinden biridir. "Neden kötü?" sorusuna cevap vermek yetmez — **"Ne yaparsak iyi olur?"**
        sorusunu da cevaplamalıdır. Bu sekme, her faktörü tek tek değiştirerek AQI'yi hedefe 
        indirebilmek için gereken minimum değişimi hesaplar.
        """, icon="ℹ️")

        if not st.session_state.get('prediction_made', False):
            st.warning("👈 Önce sol panelden değer girin ve 'Tahmin Yap'a tıklayın.")
        else:
            prediction_data = st.session_state.get('prediction_data', input_data)
            prediction = model.predict(prediction_data)[0]
            category, _ = get_aqi_category(prediction)

            # Hedef eşiği seç
            thresholds_opts = {
                "İyi (AQI ≤ 50)":         50,
                "Orta (AQI ≤ 100)":       100,
                "Hassas (AQI ≤ 150)":     150,
            }
            
            # Initialize session state for selectbox
            if 'cf_target_label' not in st.session_state:
                st.session_state.cf_target_label = "Orta (AQI ≤ 100)"
            
            target_label = st.selectbox(
                "🎯 Hedef Kategori Seçin:",
                list(thresholds_opts.keys()),
                index=list(thresholds_opts.keys()).index(st.session_state.cf_target_label) if st.session_state.cf_target_label in thresholds_opts else 1,
                key='cf_target_selector',
                help="Hava kalitesini bu kategoriye indirmek için ne yapılması gerektiğini görelim"
            )
            st.session_state.cf_target_label = target_label
            
            target_thresh = thresholds_opts[target_label]
            if prediction <= target_thresh:
                st.success(f"✅ Mevcut tahmin ({prediction:.0f}) zaten '{target_label}' hedefinin altında!")
            else:
                st.markdown("---")
                try:
                    with st.spinner("⏳ Karşı-olgusal senaryolar hesaplanıyor..."):
                        prediction_data = st.session_state.get('prediction_data', input_data)
                        cf_df = compute_counterfactual(model, prediction_data, prediction, target_thresh)

                    feasible = cf_df[cf_df['Hedef Değer'].notna()].copy()
                    infeasible = cf_df[cf_df['Hedef Değer'].isna()].copy()

                    st.markdown(f"**📊 Analiz Sonucu**")
                    st.markdown(f"Mevcut AQI: **{prediction:.0f}** → Hedef: **≤ {target_thresh}** ({target_label})")
                    st.markdown("")

                    if not feasible.empty:
                        st.markdown("#### ✅ Tek başına hedefe ulaştırabilecek değişiklikler:")
                        # Görsel tablo
                        display_df = feasible[['Özellik','Mevcut Değer','Hedef Değer','Değişim','Birim','Yeni AQI']].copy()
                        display_df['Mevcut Değer'] = display_df.apply(lambda r: f"{r['Mevcut Değer']:.1f} {r['Birim']}", axis=1)
                        display_df['Hedef Değer']  = display_df.apply(lambda r: f"{r['Hedef Değer']:.1f} {r['Birim']}", axis=1)
                        display_df['Değişim']      = display_df.apply(
                            lambda r: f"{'▼' if r['Değişim'] < 0 else '▲'} {abs(r['Değişim']):.1f} {r['Birim']}", axis=1)
                        display_df['Yeni AQI']     = display_df['Yeni AQI'].apply(lambda x: f"{x:.0f}")
                        display_df = display_df.drop('Birim', axis=1).sort_values('Yeni AQI')
                        
                        st.dataframe(
                            display_df.style.format().set_properties(
                                **{'background-color': '#f0f8ff', 'border': '1px solid #ddd'}
                            ),
                            use_container_width=True, 
                            hide_index=True,
                            height=300
                        )

                        # Bar chart
                        fig = go.Figure()
                        for _, row in feasible.iterrows():
                            fig.add_trace(go.Bar(
                                x=[row['Özellik']],
                                y=[abs(row['Değişim'])],
                                name=row['Özellik'],
                                marker=dict(
                                    color='#e74c3c' if row['Değişim'] < 0 else '#3498db',
                                    line=dict(color='rgba(0,0,0,0.1)', width=1)
                                ),
                                text=f"{'↓' if row['Değişim'] < 0 else '↑'} {abs(row['Değişim']):.1f}",
                                textposition='auto',
                                textfont=dict(size=12, color='#2c3e50'),
                                hovertemplate="<b>%{x}</b><br>Değişim: %{y:.2f}<extra></extra>",
                                hoverlabel=dict(bgcolor='white', font_size=13),
                            ))
                        fig.update_layout(
                            title="<b>Hedefe Ulaşmak İçin Gereken Değişim Büyüklüğü</b>",
                            yaxis_title="<b>Değişim Miktarı</b>",
                            xaxis_title="<b>Özellik</b>",
                            showlegend=False,
                            height=400,
                            plot_bgcolor='#f8f9fa',
                            paper_bgcolor='#ffffff',
                            font=dict(size=12, color='#2c3e50'),
                            title_font=dict(size=16),
                            xaxis=dict(linecolor='#bdc3c7'),
                            yaxis=dict(gridcolor='#ecf0f1', linecolor='#bdc3c7'),
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        st.caption("🔴 Kırmızı = azaltılması gereken faktörler  |  🔵 Mavi = artırılması gereken faktörler")

                    if not infeasible.empty:
                        st.markdown("---")
                        st.markdown("#### ❌ Tek başına yeterli olmayan faktörler:")
                        st.dataframe(
                            infeasible[['Özellik','Mevcut Değer','Birim','Mümkün mü?']],
                            use_container_width=True, 
                            hide_index=True
                        )
                        st.caption("Bu faktörlerin kombinasyonu gerekebilir.")
                except Exception as e:
                    st.error(f"❌ Karşı-olgusal analiz hesaplanırken hata oluştu: {str(e)}")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 3 — GLOBAL XAI
    # ════════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("#### 🌐 Global XAI — Model Genel Olarak Neye Bakıyor?")
        st.info("""
        **Lokal XAI** (Tab 1) tek bir tahmini açıklar.  
        **Global XAI** ise modelin tüm veri seti üzerindeki genel davranışını gösterir.  
        İkisi birbirini tamamlar — XAI projelerinde her ikisi de zorunludur.
        """, icon="ℹ️")

        if bg_df is None:
            st.warning("⚠️ `shap_background.csv` bulunamadı. `python train_model.py` çalıştırın.")
        else:
            # ── Global SHAP (session state cache) ─────────────────────────
            if 'global_shap_df_cached' not in st.session_state:
                with st.spinner("⏳ Global SHAP hesaplanıyor (200 örnek arka plan)..."):
                    st.session_state.global_shap_df_cached = compute_global_shap(model, bg_df)
            
            global_shap_df = st.session_state.global_shap_df_cached
            
            if global_shap_df is None or len(global_shap_df) == 0:
                st.error("❌ Global SHAP hesaplaması başarısız oldu.")
            else:
                col1, col2 = st.columns(2, gap="large")
                with col1:
                    st.markdown("#### 📊 Global SHAP Önem Sıralaması")
                    fig = go.Figure(go.Bar(
                        x=global_shap_df['Ortalama |SHAP|'],
                        y=global_shap_df['Özellik'],
                        orientation='h',
                        marker=dict(
                            color=global_shap_df['Ortalama |SHAP|'],
                            colorscale='Blues',
                            cmid=global_shap_df['Ortalama |SHAP|'].mean(),
                            showscale=False,
                            line=dict(color='rgba(0,0,0,0.2)', width=1)
                        ),
                        text=global_shap_df['Ortalama |SHAP|'].round(3),
                        textposition='auto',
                        textfont=dict(size=12, color='#2c3e50'),
                        hovertemplate="<b>%{y}</b><br>Ort. |SHAP|: %{x:.3f}<extra></extra>",
                        hoverlabel=dict(bgcolor='white', font_size=13),
                    ))
                    fig.update_layout(
                        xaxis_title="Ortalama |SHAP| Değeri (AQI birimine katkı)",
                        yaxis_title="",
                        height=450,
                        plot_bgcolor='#f8f9fa',
                        paper_bgcolor='#ffffff',
                        font=dict(size=13, color='#2c3e50'),
                        xaxis=dict(gridcolor='#ecf0f1', linecolor='#bdc3c7'),
                        yaxis=dict(linecolor='#bdc3c7'),
                        margin=dict(l=150, r=80, t=40, b=40),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("Tüm eğitim verisi üzerinde her özelliğin **ortalama mutlak katkısı**. XGBoost feature importance'tan farklıdır — SHAP daha güvenilirdir.")

                with col2:
                    st.markdown("#### 📈 XGBoost Feature Importance")
                    fi_vals = model.feature_importances_
                    fi_df   = pd.DataFrame({
                        'Özellik': bg_df.columns,
                        'Önem':    fi_vals,
                    }).sort_values('Önem', ascending=True)
                    
                    fig = go.Figure(go.Bar(
                        x=fi_df['Önem'],
                        y=fi_df['Özellik'],
                        orientation='h',
                        marker=dict(
                            color=fi_df['Önem'],
                            colorscale='Oranges',
                            cmid=fi_df['Önem'].mean(),
                            showscale=False,
                            line=dict(color='rgba(0,0,0,0.2)', width=1)
                        ),
                        text=fi_df['Önem'].round(3),
                        textposition='auto',
                        textfont=dict(size=12, color='#2c3e50'),
                        hovertemplate="<b>%{y}</b><br>Önem: %{x:.3f}<extra></extra>",
                        hoverlabel=dict(bgcolor='white', font_size=13),
                    ))
                    fig.update_layout(
                        xaxis_title="XGBoost Gain Importance",
                        yaxis_title="",
                        height=450,
                        plot_bgcolor='#f8f9fa',
                        paper_bgcolor='#ffffff',
                        font=dict(size=13, color='#2c3e50'),
                        xaxis=dict(gridcolor='#ecf0f1', linecolor='#bdc3c7'),
                        yaxis=dict(linecolor='#bdc3c7'),
                        margin=dict(l=150, r=80, t=40, b=40),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("XGBoost kendi ağırlık hesabı. SHAP ile karşılaştırın — fark varsa SHAP daha doğrudur.")

                # ── PDP — Partial Dependence Plots ───────────────────────────
                st.markdown("---")
                st.markdown("#### 📉 Partial Dependence Plot (PDP)")
                st.caption("PDP, diğer tüm faktörler sabitken seçili faktörün AQI üzerindeki marjinal etkisini gösterir.")

                # En önemli 4 faktörü seç
                if len(global_shap_df) > 0:
                    top4 = global_shap_df.sort_values('Ortalama |SHAP|', ascending=False)['Özellik'].head(4).tolist()
                    all_features = top4 + [f for f in bg_df.columns if f not in top4]
                    
                    # Initialize session state for selectbox
                    if 'pdp_selected_feature' not in st.session_state:
                        st.session_state.pdp_selected_feature = all_features[0] if len(all_features) > 0 else None
                    
                    selected_feat = st.selectbox(
                        "📈 PDP için özellik seçin:", 
                        all_features,
                        index=all_features.index(st.session_state.pdp_selected_feature) if st.session_state.pdp_selected_feature in all_features else 0,
                        key='pdp_feature_selector',
                        help="Seçilen özelliğin hava kalitesi üzerindeki etkisini görmek için özellik seçin"
                    )
                    st.session_state.pdp_selected_feature = selected_feat

                    # Cache PDP results in session state
                    cache_key = f'pdp_{selected_feat}'
                    if cache_key not in st.session_state:
                        with st.spinner(f"⏳ PDP hesaplanıyor: {selected_feat}..."):
                            pdp_x, pdp_y = compute_pdp(model, bg_df, selected_feat)
                            st.session_state[cache_key] = (pdp_x, pdp_y)
                    
                    pdp_x, pdp_y = st.session_state[cache_key]
                    
                    if pdp_x is not None and pdp_y is not None:
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=pdp_x, y=pdp_y, mode='lines+markers',
                            line=dict(color='#3498db', width=3),
                            marker=dict(size=8, color='#2980b9'),
                            fill='tozeroy',
                            fillcolor='rgba(52,152,219,0.15)',
                            name=f'{selected_feat} Etkisi',
                            hovertemplate=f"{selected_feat}: <b>%{{x:.2f}}</b>  |  Ort. AQI: <b>%{{y:.1f}}</b><extra></extra>",
                            hoverlabel=dict(
                                bgcolor='#2c3e50',
                                font_size=13,
                                font_color='white',
                                bordercolor='#2c3e50',
                            ),
                        ))
                        fig.update_layout(
                            title=f"<b>{selected_feat}</b> değiştiğinde ortalama AQI nasıl değişiyor?",
                            xaxis_title=f"<b>{selected_feat}</b> Değeri",
                            yaxis_title="<b>Ortalama Tahmin Edilen AQI</b>",
                            height=450,
                            plot_bgcolor='#f8f9fa',
                            paper_bgcolor='#ffffff',
                            font=dict(size=13, color='#2c3e50'),
                            title_font=dict(size=16, color='#2c3e50'),
                            xaxis=dict(gridcolor='#ecf0f1', linecolor='#bdc3c7'),
                            yaxis=dict(gridcolor='#ecf0f1', linecolor='#bdc3c7'),
                            hovermode='x unified',
                            margin=dict(l=80, r=60, t=80, b=60),
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        st.caption(f"📊 **Grafik Analizi**: Bu grafikte monoton mu? Lineer mi? Eşik noktası var mı? — Bunlar modelin {selected_feat} ile kurduğu ilişkiyi açıklar.")
                    else:
                        st.error(f"❌ '{selected_feat}' için PDP hesaplanamadı.")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 4 — MODEL GÜVENİLİRLİĞİ
    # ════════════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown("#### 📊 Model Güvenilirliği — XGBoost vs LinearRegression")
        st.info("""
        **Neden baseline model gerekli?**  
        XAI'de "karmaşık model daha iyi" varsayımı tehlikelidir. Eğer basit bir lineer model 
        %95 doğruluğa ulaşabiliyorsa, XGBoost'un ekstra karmaşıklığı gereksizdir —  
        ve açıklanabilirliği zorlaştırır. Basit model yeterliyse onu seçin.
        """, icon="ℹ️")

        if metrics is None:
            st.warning("⚠️ `model_metrics.json` bulunamadı. `python train_model.py` çalıştırın.")
        else:
            m = metrics['metrics']
            
            st.markdown("---")
            st.markdown("#### 🎯 Performans Metrikleri")
            
            col1, col2, col3 = st.columns(3, gap="large")

            # R² karşılaştırması
            with col1:
                fig = go.Figure(data=[
                    go.Bar(x=['LinearReg', 'XGBoost'],
                           y=[m['LinearRegression']['r2_test'], m['XGBoost']['r2_test']],
                           marker=dict(
                               color=['#3498db', '#e74c3c'],
                               line=dict(color='rgba(0,0,0,0.2)', width=1)
                           ),
                           text=[f"{m['LinearRegression']['r2_test']:.4f}", 
                                 f"{m['XGBoost']['r2_test']:.4f}"],
                           textposition='auto',
                           textfont=dict(size=12, color='#2c3e50'),
                           hovertemplate="<b>%{x}</b><br>R²: %{y:.4f}<extra></extra>",
                           hoverlabel=dict(bgcolor='white', font_size=13),
                    )
                ])
                fig.update_layout(
                    title='<b>R² — Test</b>',
                    yaxis_range=[0, 1.1],
                    height=350,
                    plot_bgcolor='#f8f9fa',
                    paper_bgcolor='#ffffff',
                    font=dict(size=12, color='#2c3e50'),
                    xaxis=dict(linecolor='#bdc3c7'),
                    yaxis=dict(gridcolor='#ecf0f1', linecolor='#bdc3c7'),
                    yaxis_title='<b>R² Skoru</b>',
                )
                st.plotly_chart(fig, use_container_width=True)

            # RMSE
            with col2:
                fig = go.Figure(data=[
                    go.Bar(x=['LinearReg', 'XGBoost'],
                           y=[m['LinearRegression']['rmse_test'], m['XGBoost']['rmse_test']],
                           marker=dict(
                               color=['#3498db', '#e74c3c'],
                               line=dict(color='rgba(0,0,0,0.2)', width=1)
                           ),
                           text=[f"{m['LinearRegression']['rmse_test']:.1f}", 
                                 f"{m['XGBoost']['rmse_test']:.1f}"],
                           textposition='auto',
                           textfont=dict(size=12, color='#2c3e50'),
                           hovertemplate="<b>%{x}</b><br>RMSE: %{y:.1f}<extra></extra>",
                           hoverlabel=dict(bgcolor='white', font_size=13),
                    )
                ])
                fig.update_layout(
                    title='<b>RMSE — Test</b> (↓ iyi)',
                    height=350,
                    plot_bgcolor='#f8f9fa',
                    paper_bgcolor='#ffffff',
                    font=dict(size=12, color='#2c3e50'),
                    xaxis=dict(linecolor='#bdc3c7'),
                    yaxis=dict(gridcolor='#ecf0f1', linecolor='#bdc3c7'),
                    yaxis_title='<b>RMSE (AQI)</b>',
                )
                st.plotly_chart(fig, use_container_width=True)

            # CV R²
            with col3:
                fig = go.Figure()
                for i, (model_name, color) in enumerate(zip(
                    ['LinearRegression', 'XGBoost'], ['#3498db', '#e74c3c']
                )):
                    fig.add_trace(go.Bar(
                        x=[model_name],
                        y=[m[model_name]['cv_r2_mean']],
                        error_y=dict(
                            type='data', 
                            array=[m[model_name]['cv_r2_std']], 
                            visible=True,
                            color=color,
                            thickness=2,
                        ),
                        marker=dict(color=color, line=dict(color='rgba(0,0,0,0.2)', width=1)),
                        name=model_name,
                        text=f"{m[model_name]['cv_r2_mean']:.4f}±{m[model_name]['cv_r2_std']:.4f}",
                        textposition='auto',
                        textfont=dict(size=11, color='#2c3e50'),
                        hovertemplate="<b>%{x}</b><br>CV R²: %{y:.4f}<extra></extra>",
                        hoverlabel=dict(bgcolor='white', font_size=13),
                    ))
                fig.update_layout(
                    title='<b>5-Fold CV R²</b><br><sub>±std</sub>',
                    yaxis_range=[0, 1.15],
                    height=350,
                    showlegend=False,
                    plot_bgcolor='#f8f9fa',
                    paper_bgcolor='#ffffff',
                    font=dict(size=12, color='#2c3e50'),
                    xaxis=dict(linecolor='#bdc3c7'),
                    yaxis=dict(gridcolor='#ecf0f1', linecolor='#bdc3c7'),
                    yaxis_title='<b>CV R²</b>',
                )
                st.plotly_chart(fig, use_container_width=True)

            # Detay metrikler
            st.markdown("---")
            st.markdown("#### 📋 Detaylı Metrikler")
            
            overfit = m['XGBoost']['r2_train'] - m['XGBoost']['r2_test']
            res_std = m['XGBoost']['residual_std']

            col1, col2, col3, col4 = st.columns(4, gap="large")
            
            with col1:
                st.metric(
                    "XGBoost Eğitim R²",
                    f"{m['XGBoost']['r2_train']:.4f}",
                    delta=None
                )
            with col2:
                st.metric(
                    "XGBoost Test R²",
                    f"{m['XGBoost']['r2_test']:.4f}",
                    delta=f"Overfit: {overfit:.4f}",
                    delta_color="inverse"
                )
            with col3:
                st.metric(
                    "LinearReg Test R²",
                    f"{m['LinearRegression']['r2_test']:.4f}",
                    delta=None
                )
            with col4:
                st.metric(
                    "Tahmin Belirsizliği",
                    f"±{res_std:.1f} AQI",
                    delta=None
                )

            st.markdown("---")
            st.markdown("""
            #### 🔴 Bilinen Sınırlılık: Veri Sızıntısı (Data Leakage)
            Bu projede **AQI değeri, kirletici değerlerinin doğrusal kombinasyonuyla üretildi**:
            ```
            AQI = PM2.5 × 1.2 + PM10 × 0.5 + NO2 × 0.8 + SO2 × 0.6 + CO × 5
            ```
            Bu durum **veri sızıntısı** yaratır — model aslında bu formülü ezberliyor, gerçek 
            çevresel nedenselliği öğrenmiyor. R² = 0.97'nin yüksek görünmesinin asıl sebebi budur.

            **Gerçek dünya verisiyle** (sensör ölçümleri, meteoroloji istasyonları) bu değer 
            çok daha düşük olacak ve model gerçek bir öğrenme yapacaktır.

            > Bir XAI projesinde veri üretim sürecini ve bu tür kısıtları şeffaf şekilde 
            > belirtmek etik bir zorunluluktur.
            """)

            # Residual analizi grafikleri (kaydedildiyse göster)
            import os
            if os.path.exists('residual_analysis.png'):
                st.markdown("---")
                st.markdown("#### 📊 Residual Analizi")
                st.image('residual_analysis.png')
                st.caption("🔵 Sol: Artık vs Tahmin — desen olmamalı (rastgele dağılım idealdir). 🔴 Sağ: Artıkların normal dağılıma yakın olması modelin sağlıklı olduğunu gösterir.")

            if os.path.exists('cv_scores.png'):
                st.markdown("---")
                st.markdown("#### 📊 Cross-Validation Skorları")
                st.image('cv_scores.png')
                st.caption("Her fold'daki eğitim ve test skorlarını karşılaştırır — overfitting işareti aramak için.")


if __name__ == "__main__":
    main()
