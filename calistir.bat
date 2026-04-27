@echo off
echo Aciklanabilir Hava Kalitesi Sistemi Baslatiyor...
echo.
echo 1. Veri olusturuluyor...
python data_generator.py
if errorlevel 1 (
    echo HATA: Veri olusturulamadi. Python kurulu mu? pip install -r requirements.txt yapildi mi?
    pause
    exit /b 1
)
echo.
echo 2. Model egitiliyor...
python train_model.py
if errorlevel 1 (
    echo HATA: Model egitilemedi.
    pause
    exit /b 1
)
echo.
echo 3. Dashboard baslatiliyor...
echo Tarayicinizda http://localhost:8501 adresini acin
python -m streamlit run app.py
