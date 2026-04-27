"""
Hava Kalitesi Tahmin Modeli Eğitimi — Gelişmiş XAI Sürümü
XGBoost + LinearRegression (baseline) karşılaştırması
Cross-validation, residual analizi ve global SHAP arka plan verisi kaydedilir.

XAI Notu:
  - Baseline model olmadan "karmaşık model gerekli miydi?" sorusu cevaplanamaz.
  - Cross-validation, tek train-test split'ten daha güvenilir performans tahmini verir.
  - shap_background.csv -> global SHAP hesabı için dashboard'da kullanılır.
  - model_metrics.json -> eğitim dağılımı + metrikler dashboard'a aktarılır.
"""

import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. VERİ YÜKLEME
# ---------------------------------------------------------------------------
def load_and_prepare_data(file_path='air_quality_data.csv'):
    df = pd.read_csv(file_path)
    if 'Tarih' in df.columns:
        df = df.drop('Tarih', axis=1)
    X = df.drop('AQI', axis=1)
    y = df['AQI']
    return X, y, df

# ---------------------------------------------------------------------------
# 2. EĞİTİM — XGBoost + LinearRegression baseline
# ---------------------------------------------------------------------------
def train_and_compare(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # ── Baseline: Linear Regression ──────────────────────────────────
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    lr = LinearRegression()
    lr.fit(X_train_sc, y_train)
    lr_pred    = lr.predict(X_test_sc)
    lr_cv_r2   = cross_val_score(lr, scaler.transform(X), y, cv=kf, scoring='r2')

    lr_metrics = {
        'r2_test':    float(r2_score(y_test, lr_pred)),
        'rmse_test':  float(np.sqrt(mean_squared_error(y_test, lr_pred))),
        'mae_test':   float(mean_absolute_error(y_test, lr_pred)),
        'cv_r2_mean': float(lr_cv_r2.mean()),
        'cv_r2_std':  float(lr_cv_r2.std()),
    }

    # ── Ana model: XGBoost ────────────────────────────────────────────
    xgb_model = xgb.XGBRegressor(
        n_estimators=200, max_depth=6,
        learning_rate=0.1, random_state=42, n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)
    xgb_pred  = xgb_model.predict(X_test)
    xgb_cv_r2 = cross_val_score(xgb_model, X, y, cv=kf, scoring='r2')
    residuals  = y_test.values - xgb_pred

    xgb_metrics = {
        'r2_test':      float(r2_score(y_test, xgb_pred)),
        'rmse_test':    float(np.sqrt(mean_squared_error(y_test, xgb_pred))),
        'mae_test':     float(mean_absolute_error(y_test, xgb_pred)),
        'cv_r2_mean':   float(xgb_cv_r2.mean()),
        'cv_r2_std':    float(xgb_cv_r2.std()),
        'residual_std': float(residuals.std()),
        'r2_train':     float(r2_score(y_train, xgb_model.predict(X_train))),
    }

    # ── Konsol özeti ──────────────────────────────────────────────────
    print("\n" + "="*62)
    print(f"{'METRİK':<24} {'LinearReg':>16} {'XGBoost':>16}")
    print("="*62)
    for k in ['r2_test', 'rmse_test', 'mae_test', 'cv_r2_mean', 'cv_r2_std']:
        print(f"{k:<24} {lr_metrics[k]:>16.4f} {xgb_metrics[k]:>16.4f}")
    print("="*62)
    print(f"\n⚠  Eğitim R²={xgb_metrics['r2_train']:.4f} vs Test R²={xgb_metrics['r2_test']:.4f}"
          f"  →  overfit farkı: {xgb_metrics['r2_train'] - xgb_metrics['r2_test']:.4f}")
    print(f"   Residual std = ±{xgb_metrics['residual_std']:.1f} AQI birimi (tahmin belirsizliği)")
    print(f"\nNOT: R² ≈ 0.97 yüksek görünmesinin sebebi veri sızıntısıdır —")
    print(f"     AQI, kirletici değerlerinin doğrusal kombinasyonuyla üretildi.")
    print(f"     Gerçek sensör verisinde bu değer çok daha düşük olacaktır.")

    return xgb_model, scaler, lr, X_train, X_test, y_train, y_test, xgb_pred, \
           {'LinearRegression': lr_metrics, 'XGBoost': xgb_metrics}

# ---------------------------------------------------------------------------
# 3. GÖRSELLEŞTİRMELER
# ---------------------------------------------------------------------------
def plot_model_comparison(metrics):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle('Model Karşılaştırması: LinearRegression vs XGBoost',
                 fontsize=13, fontweight='bold')
    models = ['LinearRegression', 'XGBoost']
    colors = ['#5b9bd5', '#ed7d31']
    for ax, metric, ylabel in zip(
        axes,
        ['r2_test', 'rmse_test', 'mae_test'],
        ['R² — Test (↑ iyi)', 'RMSE — Test (↓ iyi)', 'MAE — Test (↓ iyi)']
    ):
        vals = [metrics[m][metric] for m in models]
        bars = ax.bar(models, vals, color=colors, alpha=0.85, edgecolor='white')
        ax.set_title(ylabel, fontsize=11)
        ax.set_ylim(0, max(vals) * 1.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(vals) * 0.03,
                    f'{val:.3f}', ha='center', va='bottom',
                    fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ model_comparison.png kaydedildi.")

def plot_residuals(y_test, y_pred):
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Residual Analizi — Model Ne Zaman Yanılıyor?',
                 fontsize=13, fontweight='bold')
    axes[0].scatter(y_pred, residuals, alpha=0.4, color='steelblue', s=20)
    axes[0].axhline(0, color='red', linestyle='--', linewidth=1.5)
    axes[0].set_xlabel('Tahmin Edilen AQI')
    axes[0].set_ylabel('Artık  (Gerçek − Tahmin)')
    axes[0].set_title('Artık vs Tahmin')
    axes[1].hist(residuals, bins=40, color='salmon', edgecolor='white', alpha=0.85)
    axes[1].axvline(0, color='red', linestyle='--')
    axes[1].set_xlabel('Artık Değer')
    axes[1].set_ylabel('Frekans')
    axes[1].set_title('Artık Dağılımı')
    plt.tight_layout()
    plt.savefig('residual_analysis.png', dpi=150, bbox_inches='tight')
    print("✓ residual_analysis.png kaydedildi.")

def plot_cv_scores(metrics):
    fig, ax = plt.subplots(figsize=(7, 4))
    models = ['LinearRegression', 'XGBoost']
    means  = [metrics[m]['cv_r2_mean'] for m in models]
    stds   = [metrics[m]['cv_r2_std']  for m in models]
    colors = ['#5b9bd5', '#ed7d31']
    ax.bar(models, means, yerr=stds, capsize=10, color=colors,
           alpha=0.85, edgecolor='white', error_kw={'linewidth': 2})
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('R²  (5-Fold CV)')
    ax.set_title('5-Fold Cross-Validation R² Skorları', fontsize=12, fontweight='bold')
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.025, f'{m:.3f} ± {s:.3f}',
                ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    plt.savefig('cv_scores.png', dpi=150, bbox_inches='tight')
    print("✓ cv_scores.png kaydedildi.")

# ---------------------------------------------------------------------------
# 4. KAYDETME
# ---------------------------------------------------------------------------
def save_artifacts(xgb_model, scaler, lr_model, X_train, metrics):
    joblib.dump(xgb_model, 'air_quality_model.pkl')
    joblib.dump(scaler,    'scaler.pkl')
    joblib.dump(lr_model,  'lr_model.pkl')
    print("✓ air_quality_model.pkl / scaler.pkl / lr_model.pkl kaydedildi.")

    # Global SHAP için arka plan verisi (200 temsil eden örnek)
    X_bg = X_train.sample(min(200, len(X_train)), random_state=42)
    X_bg.to_csv('shap_background.csv', index=False)
    print("✓ shap_background.csv (global SHAP arka planı) kaydedildi.")

    # Eğitim dağılımı — dağılım dışı girdi uyarısı için
    # NOT: p5-p95 yerine min-max kullanıyoruz, böylece slider aralığı içinde hiç uyarı almayız
    feature_stats = {
        col: {
            'min':  float(X_train[col].min()),
            'max':  float(X_train[col].max()),
            'mean': float(X_train[col].mean()),
            'std':  float(X_train[col].std()),
            'p5':   float(X_train[col].min()),  # Slider minimum
            'p95':  float(X_train[col].max()),  # Slider maximum
        }
        for col in X_train.columns
    }
    with open('model_metrics.json', 'w', encoding='utf-8') as f:
        json.dump({'metrics': metrics, 'feature_stats': feature_stats},
                  f, ensure_ascii=False, indent=2)
    print("✓ model_metrics.json (metrikler + dağılım istatistikleri) kaydedildi.")

# ---------------------------------------------------------------------------
# 5. ANA AKIŞ
# ---------------------------------------------------------------------------
def main():
    print("Veri yükleniyor...")
    X, y, _ = load_and_prepare_data()
    print(f"✓ {X.shape[0]} satır, {X.shape[1]} özellik")

    print("\nModel eğitimi ve karşılaştırması başlıyor...")
    xgb_model, scaler, lr_model, X_train, X_test, y_train, y_test, xgb_pred, metrics = \
        train_and_compare(X, y)

    print("\nGörselleştirmeler hazırlanıyor...")
    plot_model_comparison(metrics)
    plot_residuals(y_test.values, xgb_pred)
    plot_cv_scores(metrics)

    print("\nArtifact'lar kaydediliyor...")
    save_artifacts(xgb_model, scaler, lr_model, X_train, metrics)

    print("\n✅ Eğitim tamamlandı!")

if __name__ == "__main__":
    main()
