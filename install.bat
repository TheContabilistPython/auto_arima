@echo off
echo 🚀 Instalando dependencias basicas para o Site de Analise de Series Temporais...
echo.

echo 📦 Instalando bibliotecas essenciais...
pip install Flask pandas numpy matplotlib seaborn scipy scikit-learn

echo.
echo ✅ Instalacao concluida!
echo.
echo 🔧 Para funcionalidades completas de ARIMA (opcional):
echo    pip install statsmodels pmdarima
echo.
echo 🌐 Para iniciar o servidor:
echo    python app_simple.py
echo.
echo 📊 Depois acesse: http://localhost:5000
pause