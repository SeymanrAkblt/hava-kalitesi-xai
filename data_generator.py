"""
Hava Kalitesi Veri Üretici
Bu modül, hava kalitesi tahmin modeli için sentetik veri üretir.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_air_quality_data(n_samples=2000, save_path='air_quality_data.csv'):
    """
    Hava kalitesi verileri üretir - Geniş aralıklar için optimize edilmiş.
    
    Parametreler:
    - PM2.5: İnce partikül madde (µg/m³)
    - PM10: Partikül madde (µg/m³)
    - NO2: Azot dioksit (µg/m³)
    - SO2: Kükürt dioksit (µg/m³)
    - CO: Karbon monoksit (mg/m³)
    - Sıcaklık (°C): -10 — 45 (tam gamut)
    - Nem (%): 0 — 100
    - Rüzgar Hızı (m/s): 0 — 20
    - Trafik Yoğunluğu (0-100)
    - Sanayi Aktivitesi (0-100)
    
    Hedef: Hava Kalitesi İndeksi (AQI) - 0-500 arası
    """
    
    np.random.seed(42)
    
    # Temel çevresel faktörler - GENIŞ ARALIKLARA
    temperature = np.random.uniform(-10, 45, n_samples)  # Sıcaklık: -10 — 45°C
    humidity = np.random.uniform(0, 100, n_samples)  # Nem: 0 — 100%
    wind_speed = np.random.uniform(0, 20, n_samples)  # Rüzgar: 0 — 20 m/s
    
    # İnsan aktivitesi faktörleri
    traffic_density = np.random.uniform(0, 100, n_samples)  # Trafik: 0-100
    industrial_activity = np.random.uniform(0, 100, n_samples)  # Sanayi: 0-100
    
    # Kirleticiler - faktörlere bağlı olarak üretilir, GENIŞ ARALIKLARDA
    pm25 = (
        30 + 
        0.5 * traffic_density + 
        0.3 * industrial_activity + 
        np.maximum(0, 30 - temperature) * 0.8 -  # Soğuk hava daha fazla kirlilik
        wind_speed * 1.5 +  # Rüzgar kirleticiyi azaltır
        np.random.uniform(-50, 100, n_samples)
    )
    pm25 = np.clip(pm25, 0, 300)  # 0-300 µg/m³
    
    pm10 = (
        pm25 * 1.2 + 
        np.random.uniform(-30, 100, n_samples)
    )
    pm10 = np.clip(pm10, 0, 400)  # 0-400 µg/m³
    
    no2 = (
        25 + 
        0.8 * traffic_density + 
        0.3 * industrial_activity +
        np.random.uniform(-20, 80, n_samples)
    )
    no2 = np.clip(no2, 0, 200)  # 0-200 µg/m³
    
    so2 = (
        15 + 
        1.0 * industrial_activity + 
        0.2 * traffic_density +
        np.random.uniform(-10, 60, n_samples)
    )
    so2 = np.clip(so2, 0, 150)  # 0-150 µg/m³
    
    co = (
        1.0 + 
        0.08 * traffic_density + 
        0.03 * industrial_activity +
        np.random.uniform(-0.5, 8, n_samples)
    )
    co = np.clip(co, 0, 20)  # 0-20 mg/m³
    
    # Hava Kalitesi İndeksi (AQI) hesaplama
    aqi = (
        pm25 * 1.2 + 
        pm10 * 0.5 + 
        no2 * 0.8 + 
        so2 * 0.6 + 
        co * 5 +
        np.random.uniform(-30, 50, n_samples)
    )
    aqi = np.clip(aqi, 0, 500)
    
    # Tarih sütunu ekle
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(hours=i) for i in range(n_samples)]
    
    # DataFrame oluştur
    df = pd.DataFrame({
        'Tarih': dates,
        'PM2.5': pm25.round(2),
        'PM10': pm10.round(2),
        'NO2': no2.round(2),
        'SO2': so2.round(2),
        'CO': co.round(3),
        'Sıcaklık': temperature.round(1),
        'Nem': humidity.round(1),
        'Rüzgar_Hızı': wind_speed.round(2),
        'Trafik_Yoğunluğu': traffic_density.round(1),
        'Sanayi_Aktivitesi': industrial_activity.round(1),
        'AQI': aqi.round(0)
    })
    
    # Kaydet
    df.to_csv(save_path, index=False, encoding='utf-8')
    print(f"✓ {n_samples} satır veri üretildi ve '{save_path}' dosyasına kaydedildi.")
    print(f"\nVeri istatistikleri:")
    print(df.describe())
    
    return df

if __name__ == "__main__":
    df = generate_air_quality_data(n_samples=2000)
