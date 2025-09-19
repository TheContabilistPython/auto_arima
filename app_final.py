from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend não-interativo para evitar problemas
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import re
import io
import base64
import warnings
warnings.filterwarnings('ignore')

# Imports para análise estatística básica
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# Imports opcionais (será verificado se estão disponíveis)
try:
    import statsmodels.api as sm
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller, kpss
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan, het_white, linear_harvey_collier, het_goldfeldquandt
    from statsmodels.stats.stattools import jarque_bera, omni_normtest, durbin_watson
    STATSMODELS_AVAILABLE = True
    print("✅ statsmodels disponível - Funcionalidades completas de ARIMA!")
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("⚠️ statsmodels não disponível. Funcionalidades ARIMA limitadas.")

# Auto ARIMA
try:
    from pmdarima import auto_arima
    AUTO_ARIMA_AVAILABLE = True
    print("✅ pmdarima disponível - Auto-ARIMA funcionará!")
except ImportError:
    AUTO_ARIMA_AVAILABLE = False
    print("⚠️ pmdarima não disponível com Python 3.13")
    print("💡 Solução: ARIMA manual funciona perfeitamente!")
    print("🔧 Para Auto-ARIMA, use Python 3.11 ou 3.12")

app = Flask(__name__)

def make_json_serializable(obj):
    """Converte objetos para tipos serializáveis em JSON"""
    import numpy as np
    
    if isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif hasattr(obj, 'item'):  # numpy scalar
        return obj.item()
    else:
        return obj

class DataProcessor:
    """Classe para processamento de dados em formato brasileiro"""
    
    @staticmethod
    def parse_brazilian_currency(data_string):
        """
        Converte dados em formato brasileiro para float
        Aceita formatos: R$ 282.327,64 ou 282327,64
        """
        lines = data_string.strip().split('\n')
        values = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Remove R$ e espaços
            line = re.sub(r'R\$\s*', '', line)
            
            # Verifica se tem vírgula (formato brasileiro)
            if ',' in line:
                # Remove pontos (separadores de milhares) e converte vírgula para ponto
                line = line.replace('.', '').replace(',', '.')
            
            try:
                values.append(float(line))
            except ValueError:
                continue
                
        return values
    
    @staticmethod
    def generate_date_range(start_date, num_periods, freq='M'):
        """Gera sequência de datas"""
        start = pd.to_datetime(start_date)
        return pd.date_range(start=start, periods=num_periods, freq=freq)

class StatisticalAnalysis:
    """Classe para análises estatísticas completas"""
    
    def __init__(self, data, dates, x_vars=None):
        self.df = pd.DataFrame({'y': data, 'date': dates})
        self.df.set_index('date', inplace=True)
        
        if x_vars:
            for i, x_var in enumerate(x_vars):
                if len(x_var) == len(data):
                    self.df[f'x{i+1}'] = x_var
    
    def ols_regression(self):
        """Regressão OLS usando statsmodels se disponível, senão sklearn"""
        # Criar variável de tempo
        self.df['time'] = range(len(self.df))
        
        if STATSMODELS_AVAILABLE:
            # Usar statsmodels para análise completa
            X = sm.add_constant(self.df['time'])
            y = self.df['y']
            
            model = sm.OLS(y, X).fit()
            
            # Criar gráfico
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # Gráfico da série temporal com linha de tendência
            ax1.plot(self.df.index, y, 'o-', label='Dados Originais', markersize=6)
            ax1.plot(self.df.index, model.fittedvalues, 'r-', label='Linha de Tendência', linewidth=2)
            ax1.set_title('Regressão Linear - OLS (statsmodels)', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Valores', fontsize=12)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Gráfico de resíduos
            ax2.scatter(model.fittedvalues, model.resid, alpha=0.6)
            ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
            ax2.set_title('Gráfico de Resíduos', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Valores Ajustados', fontsize=12)
            ax2.set_ylabel('Resíduos', fontsize=12)
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            return str(model.summary()), self._fig_to_base64(fig)
        else:
            # Usar sklearn como fallback
            X = np.array(self.df['time']).reshape(-1, 1)
            y = np.array(self.df['y'])
            
            model = LinearRegression()
            model.fit(X, y)
            
            y_pred = model.predict(X)
            r2 = r2_score(y, y_pred)
            mse = mean_squared_error(y, y_pred)
            residuals = y - y_pred
            
            # Criar gráfico
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            ax1.plot(self.df.index, y, 'o-', label='Dados Originais', markersize=6)
            ax1.plot(self.df.index, y_pred, 'r-', label='Linha de Tendência', linewidth=2)
            ax1.set_title('Regressão Linear - OLS (sklearn)', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Valores', fontsize=12)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            ax2.scatter(y_pred, residuals, alpha=0.6)
            ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
            ax2.set_title('Gráfico de Resíduos', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Valores Ajustados', fontsize=12)
            ax2.set_ylabel('Resíduos', fontsize=12)
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            summary = f"""Regressão Linear Simples (sklearn):
R² = {r2:.4f}, MSE = {mse:.4f}, RMSE = {np.sqrt(mse):.4f}
Coeficiente = {model.coef_[0]:.4f}, Intercepto = {model.intercept_:.4f}"""
            
            return summary, self._fig_to_base64(fig)
    
    def multiple_regression(self):
        """Regressão múltipla"""
        x_cols = [col for col in self.df.columns if col.startswith('x')]
        
        if not x_cols:
            return None, None
        
        # Adicionar variável de tempo
        self.df['time'] = range(len(self.df))
        feature_cols = ['time'] + x_cols
        
        if STATSMODELS_AVAILABLE:
            # Usar statsmodels
            X = self.df[feature_cols]
            X = sm.add_constant(X)
            y = self.df['y']
            
            model = sm.OLS(y, X).fit()
            
            # Criar visualizações
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # Série temporal original vs ajustada
            axes[0,0].plot(self.df.index, y, 'o-', label='Original', markersize=6)
            axes[0,0].plot(self.df.index, model.fittedvalues, 'r-', label='Ajustado', linewidth=2)
            axes[0,0].set_title('Valores Originais vs Ajustados', fontweight='bold')
            axes[0,0].legend()
            axes[0,0].grid(True, alpha=0.3)
            
            # Resíduos vs valores ajustados
            axes[0,1].scatter(model.fittedvalues, model.resid, alpha=0.6)
            axes[0,1].axhline(y=0, color='r', linestyle='--', linewidth=2)
            axes[0,1].set_title('Resíduos vs Valores Ajustados', fontweight='bold')
            axes[0,1].set_xlabel('Valores Ajustados')
            axes[0,1].set_ylabel('Resíduos')
            axes[0,1].grid(True, alpha=0.3)
            
            # Q-Q plot dos resíduos
            stats.probplot(model.resid, dist="norm", plot=axes[1,0])
            axes[1,0].set_title('Q-Q Plot dos Resíduos', fontweight='bold')
            axes[1,0].grid(True, alpha=0.3)
            
            # Histograma dos resíduos
            axes[1,1].hist(model.resid, bins=15, alpha=0.7, edgecolor='black', color='skyblue')
            axes[1,1].axvline(model.resid.mean(), color='red', linestyle='--', 
                             label=f'Média: {model.resid.mean():.3f}')
            axes[1,1].set_title('Histograma dos Resíduos', fontweight='bold')
            axes[1,1].set_xlabel('Resíduos')
            axes[1,1].set_ylabel('Frequência')
            axes[1,1].legend()
            axes[1,1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            return str(model.summary()), self._fig_to_base64(fig)
        else:
            # Usar sklearn como fallback
            X = np.array(self.df[feature_cols])
            y = np.array(self.df['y'])
            
            model = LinearRegression()
            model.fit(X, y)
            
            y_pred = model.predict(X)
            r2 = r2_score(y, y_pred)
            mse = mean_squared_error(y, y_pred)
            
            # Gráfico simples
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            ax.plot(self.df.index, y, 'o-', label='Original', markersize=6)
            ax.plot(self.df.index, y_pred, 'r-', label='Ajustado', linewidth=2)
            ax.set_title('Regressão Múltipla (sklearn)', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            
            summary = f"""Regressão Múltipla (sklearn):
R² = {r2:.4f}, MSE = {mse:.4f}
Variáveis: {', '.join(feature_cols)}"""
            
            return summary, self._fig_to_base64(fig)
    
    def arima_analysis(self, order=None, auto=True, seasonal=False, exog_vars=None, seasonal_order=None, comparison_mode=False):
        """
        Análise ARIMA/ARIMAX/SARIMA/SARIMAX completa
        
        Args:
            order: Ordem (p,d,q) para modelos não-automáticos
            auto: Se True, usa auto-ARIMA/auto-SARIMAX
            seasonal: Se True, inclui componentes sazonais
            exog_vars: Lista de colunas para variáveis exógenas (ARIMAX/SARIMAX)
            seasonal_order: Ordem sazonal (P,D,Q,s) para modelos manuais
            comparison_mode: Se True, força comparação entre modelos com e sem variáveis exógenas
        """
        if not STATSMODELS_AVAILABLE:
            return self._arima_placeholder()
        
        y = self.df['y']
        X = None
        
        # Verificar se variáveis exógenas estão disponíveis
        has_exog_data = False
        if exog_vars:
            available_cols = [col for col in exog_vars if col in self.df.columns]
            if available_cols:
                X = self.df[available_cols]
                has_exog_data = True
                print(f"🔗 Variáveis exógenas disponíveis: {available_cols}")
            else:
                print(f"⚠️ Nenhuma variável exógena encontrada")
        
        # Se modo comparação está ativado E variáveis exógenas estão disponíveis, executar AMBOS os modelos
        if comparison_mode and AUTO_ARIMA_AVAILABLE and has_exog_data:
            print(f"🎯 Executando COMPARAÇÃO: Auto-ARIMA COM e SEM variáveis exógenas")
            
            # Modelo 1: SEM variáveis exógenas
            model_without_exog = self._run_single_auto_arima(y, None, seasonal, "SEM")
            
            # Modelo 2: COM variáveis exógenas  
            model_with_exog = self._run_single_auto_arima(y, X, seasonal, "COM")
            
            # Preparar resultados comparativos
            results = {
                'comparison_mode': True,
                'model_without_exog': model_without_exog,
                'model_with_exog': model_with_exog,
                'has_exog': True,
                'exog_vars': list(X.columns)
            }
            
            # Determinar qual modelo é melhor baseado no AIC
            if (model_without_exog.get('aic') and model_with_exog.get('aic')):
                aic_without = model_without_exog['aic']
                aic_with = model_with_exog['aic']
                if aic_with < aic_without:
                    results['better_model'] = 'with_exog'
                    results['aic_difference'] = aic_without - aic_with
                    print(f"🏆 Modelo COM exógenas é melhor (ΔAIC = {results['aic_difference']:.2f})")
                else:
                    results['better_model'] = 'without_exog'
                    results['aic_difference'] = aic_with - aic_without
                    print(f"🏆 Modelo SEM exógenas é melhor (ΔAIC = {results['aic_difference']:.2f})")
            
            # Usar o melhor modelo para visualizações
            best_model_data = model_with_exog if results.get('better_model') == 'with_exog' else model_without_exog
            fitted_model = best_model_data.get('fitted_model')
            
        else:
            # Execução normal (modelo único)
            print(f"📊 Executando modelo único...")
            
            # Determinar tipo de modelo
            if has_exog_data:
                model_type = 'SARIMAX' if seasonal else 'ARIMAX'
            else:
                model_type = 'SARIMA' if seasonal else 'ARIMA'
                X = None  # Garantir que X seja None se não há dados exógenos
            
            # Executar modelo único
            single_result = self._run_single_auto_arima(y, X, seasonal, "COM" if X is not None else "SEM") if auto and AUTO_ARIMA_AVAILABLE else self._run_manual_arima(y, X, seasonal, order, seasonal_order)
            
            results = {
                'comparison_mode': False,
                'model_type': model_type,
                'has_exog': X is not None,
                'exog_vars': list(X.columns) if X is not None else [],
                **single_result
            }
            
            fitted_model = single_result.get('fitted_model')
        
        # Aplicar testes de estacionariedade no melhor modelo
        if fitted_model is not None:
            stationarity_results = self._apply_stationarity_tests(fitted_model, y)
            if 'comparison_mode' in results and results['comparison_mode']:
                # Em modo comparação, adicionar aos dois modelos
                results['model_without_exog']['stationarity'] = stationarity_results
                results['model_with_exog']['stationarity'] = stationarity_results
            else:
                results['stationarity'] = stationarity_results
        
        # Criar visualizações
        plot = self._create_arima_visualizations(y, fitted_model)
        
        return results, plot
    
    def _run_single_auto_arima(self, y, X, seasonal, exog_description):
        """Executa um único modelo auto-ARIMA"""
        print(f"🤖 Executando Auto-ARIMA {exog_description} variáveis exógenas...")
        
        # Configurar parâmetros baseados no tipo de modelo
        auto_params = {
            'start_p': 0, 'start_q': 0,
            'max_p': 3, 'max_q': 3,
            'stepwise': True,
            'suppress_warnings': True,
            'error_action': 'ignore'
        }
        
        if seasonal:
            auto_params.update({
                'seasonal': True,
                'start_P': 0, 'start_Q': 0,
                'max_P': 2, 'max_Q': 2,
                'm': 12
            })
        else:
            auto_params['seasonal'] = False
        
        try:
            # Executar auto-ARIMA
            if X is not None:
                print(f"🔗 Preparando Auto-ARIMA COM variáveis exógenas: {list(X.columns)}")
                print(f"📋 Shape das variáveis exógenas: {X.shape}")
                print(f"📋 Shape da série temporal: {y.shape}")
                model = auto_arima(y, X=X, **auto_params)
                model_type = 'SARIMAX' if seasonal else 'ARIMAX'
            else:
                print(f"📈 Executando Auto-ARIMA SEM variáveis exógenas")
                model = auto_arima(y, **auto_params)
                model_type = 'SARIMA' if seasonal else 'ARIMA'
            
            # Extrair informações do modelo
            result = {
                'fitted_model': model,
                'model_type': model_type,
                'auto_order': list(model.order),
                'has_exog': X is not None,
                'exog_vars': list(X.columns) if X is not None else []
            }
            
            if seasonal and hasattr(model, 'seasonal_order'):
                result['auto_seasonal_order'] = list(model.seasonal_order)
            
            # Extrair AIC/BIC
            if hasattr(model, 'aic') and callable(model.aic):
                result['aic'] = float(model.aic())
                print(f"📊 AIC extraído via model.aic(): {result['aic']}")
            elif hasattr(model, 'arima_res_') and hasattr(model.arima_res_, 'aic'):
                result['aic'] = float(model.arima_res_.aic)
                print(f"📊 AIC extraído via arima_res_.aic: {result['aic']}")
            
            if hasattr(model, 'bic') and callable(model.bic):
                result['bic'] = float(model.bic())
                print(f"📊 BIC extraído via model.bic(): {result['bic']}")
            elif hasattr(model, 'arima_res_') and hasattr(model.arima_res_, 'bic'):
                result['bic'] = float(model.arima_res_.bic)
                print(f"📊 BIC extraído via arima_res_.bic: {result['bic']}")
            
            print(f"✅ Auto-{model_type} {exog_description} exógenas encontrou ordem: {model.order}")
            if result.get('aic') and result.get('bic'):
                print(f"📈 Métricas - AIC: {result['aic']:.2f}, BIC: {result['bic']:.2f}")
            
            # Extrair coeficientes e estatísticas
            self._extract_model_statistics(model, result, X)
            
            # Remove fitted_model before returning to avoid JSON serialization error
            if 'fitted_model' in result:
                del result['fitted_model']
            
            return result
            
        except Exception as e:
            print(f"❌ Erro no Auto-ARIMA {exog_description} exógenas: {e}")
            return {'model_error': str(e), 'model_type': 'ERRO', 'has_exog': X is not None}
    
    def _run_manual_arima(self, y, X, seasonal, order, seasonal_order):
        """Executa modelo ARIMA manual"""
        if order is None:
            order = (1, 1, 1)
        
        # Determinar tipo de modelo
        if X is not None:
            model_type = 'SARIMAX' if seasonal else 'ARIMAX'
        else:
            model_type = 'SARIMA' if seasonal else 'ARIMA'
        
        print(f"📊 Executando {model_type} manual com ordem: {order}")
        
        try:
            if seasonal:
                if seasonal_order is None:
                    seasonal_order = (1, 1, 1, 12)
                if X is not None:
                    from statsmodels.tsa.statespace.sarimax import SARIMAX
                    model = SARIMAX(y, exog=X, order=order, seasonal_order=seasonal_order)
                    print(f"🔗 SARIMAX manual COM variáveis exógenas: {list(X.columns)}")
                else:
                    model = ARIMA(y, order=order, seasonal_order=seasonal_order)
                    print(f"📈 SARIMA manual SEM variáveis exógenas")
            else:
                if X is not None:
                    from statsmodels.tsa.statespace.sarimax import SARIMAX
                    model = SARIMAX(y, exog=X, order=order)
                    print(f"🔗 ARIMAX manual COM variáveis exógenas: {list(X.columns)}")
                else:
                    model = ARIMA(y, order=order)
                    print(f"📈 ARIMA manual SEM variáveis exógenas")
            
            fitted_model = model.fit()
            
            result = {
                'fitted_model': fitted_model,
                'model_type': model_type,
                'manual_order': list(order),
                'has_exog': X is not None,
                'exog_vars': list(X.columns) if X is not None else []
            }
            
            if seasonal:
                result['manual_seasonal_order'] = list(seasonal_order)
            
            # Extrair AIC/BIC
            if hasattr(fitted_model, 'aic'):
                result['aic'] = float(fitted_model.aic)
                print(f"📊 AIC extraído de statsmodels: {result['aic']}")
            
            if hasattr(fitted_model, 'bic'):
                result['bic'] = float(fitted_model.bic)
                print(f"📊 BIC extraído de statsmodels: {result['bic']}")
            
            print(f"✅ {model_type} manual ajustado com AIC: {fitted_model.aic}")
            
            # Extrair coeficientes e estatísticas
            self._extract_model_statistics(fitted_model, result, X, is_pmdarima=False)
            
            # Remove fitted_model before returning to avoid JSON serialization error
            if 'fitted_model' in result:
                del result['fitted_model']
            
            return result
            
        except Exception as e:
            print(f"❌ Erro no modelo manual: {e}")
            return {'model_error': str(e), 'model_type': 'ERRO', 'has_exog': X is not None}
    
    def _extract_model_statistics(self, model, result, X, is_pmdarima=True):
        """Extrai coeficientes, p-valores e estatísticas do modelo"""
        try:
            # Para modelos pmdarima, usar arima_res_
            if is_pmdarima and hasattr(model, 'arima_res_') and model.arima_res_ is not None:
                statsmodels_result = model.arima_res_
            else:
                # Para modelos statsmodels diretos
                statsmodels_result = model
            
            # Extrair coeficientes
            if hasattr(statsmodels_result, 'params') and statsmodels_result.params is not None:
                coefficients = statsmodels_result.params
                result['coefficients'] = {str(k): float(v) for k, v in coefficients.items()}
                print(f"📊 Coeficientes extraídos: {list(coefficients.index)}")
            
            # Extrair p-valores
            if hasattr(statsmodels_result, 'pvalues') and statsmodels_result.pvalues is not None:
                pvalues = statsmodels_result.pvalues
                result['pvalues'] = {str(k): float(v) for k, v in pvalues.items()}
                print(f"📊 P-valores extraídos: {len(pvalues)} variáveis")
            
            # Extrair intervalos de confiança
            if hasattr(statsmodels_result, 'conf_int') and callable(statsmodels_result.conf_int):
                conf_int = statsmodels_result.conf_int()
                result['conf_int'] = {
                    str(idx): [float(row[0]), float(row[1])] 
                    for idx, row in conf_int.iterrows()
                }
                print(f"📊 Intervalos de confiança extraídos: {len(conf_int)} variáveis")
            
            # Extrair estatísticas t
            if hasattr(statsmodels_result, 'tvalues') and statsmodels_result.tvalues is not None:
                tvalues = statsmodels_result.tvalues
                result['tvalues'] = {str(k): float(v) for k, v in tvalues.items()}
                print(f"📊 Estatísticas t extraídas: {len(tvalues)} variáveis")
            
            # Informações sobre variáveis exógenas especificamente
            if X is not None and 'coefficients' in result:
                param_names = list(result['coefficients'].keys())
                exog_params = [name for name in param_names if any(col in name for col in X.columns)]
                if exog_params:
                    result['exog_coefficients'] = {
                        name: result['coefficients'][name] 
                        for name in exog_params if name in result['coefficients']
                    }
                    result['exog_pvalues'] = {
                        name: result['pvalues'][name] 
                        for name in exog_params if name in result.get('pvalues', {})
                    }
                    print(f"🔗 Coeficientes das variáveis exógenas: {exog_params}")
        
        except Exception as e:
            result['coefficients_error'] = str(e)
            print(f"❌ Erro ao extrair estatísticas: {e}")
    
    def _apply_stationarity_tests(self, fitted_model, y):
        """Aplica testes de estacionariedade nos resíduos do modelo"""
        try:
            # Obter resíduos do modelo ajustado - diferente para pmdarima vs statsmodels
            residuals = None
            model_source = "unknown"
            
            # Verificar se é modelo pmdarima (auto-ARIMA)
            if hasattr(fitted_model, 'arima_res_') and fitted_model.arima_res_ is not None:
                model_source = "pmdarima"
                print(f"🤖 Extraindo resíduos de modelo pmdarima...")
                statsmodels_result = fitted_model.arima_res_
                if hasattr(statsmodels_result, 'resid') and statsmodels_result.resid is not None:
                    residuals = statsmodels_result.resid
                    print(f"✅ Resíduos extraídos do arima_res_.resid: {len(residuals)} observações")
                elif hasattr(statsmodels_result, 'residuals') and callable(statsmodels_result.residuals):
                    residuals = statsmodels_result.residuals()
                    print(f"✅ Resíduos extraídos do arima_res_.residuals(): {len(residuals)} observações")
            elif hasattr(fitted_model, 'resid') and fitted_model.resid is not None:
                model_source = "statsmodels"
                residuals = fitted_model.resid
                print(f"📊 Resíduos extraídos de statsmodels.resid: {len(residuals)} observações")
            elif hasattr(fitted_model, 'residuals') and callable(fitted_model.residuals):
                model_source = "statsmodels_method"
                residuals = fitted_model.residuals()
                print(f"📊 Resíduos extraídos de statsmodels.residuals(): {len(residuals)} observações")
            
            # Converter para pandas Series e limpar NaN
            if residuals is not None:
                if not hasattr(residuals, 'dropna'):
                    residuals = pd.Series(residuals)
                
                residuals_clean = residuals.dropna()
                print(f"🧹 Resíduos após limpeza: {len(residuals_clean)} observações válidas (fonte: {model_source})")
                
                if len(residuals_clean) < 10:
                    raise ValueError(f"Muito poucos resíduos válidos ({len(residuals_clean)}) para testes estatísticos")
                
                # Teste ADF nos resíduos
                adf_result = adfuller(residuals_clean)
                adf_critical = adf_result[4] if len(adf_result) > 4 and isinstance(adf_result[4], dict) else {}
                
                stationarity_results = {
                    'test_applied_to': 'model_residuals',
                    'model_source': model_source,
                    'residuals_count': len(residuals_clean),
                    'adf_statistic': float(adf_result[0]),
                    'adf_pvalue': float(adf_result[1]),
                    'adf_critical_values': {str(k): float(v) for k, v in adf_critical.items()},
                    'is_stationary_adf': bool(adf_result[1] < 0.05)
                }
                
                # Teste KPSS nos resíduos
                try:
                    kpss_result = kpss(residuals_clean)
                    kpss_critical = kpss_result[3] if len(kpss_result) > 3 and isinstance(kpss_result[3], dict) else {}
                    stationarity_results['kpss_statistic'] = float(kpss_result[0])
                    stationarity_results['kpss_pvalue'] = float(kpss_result[1])
                    stationarity_results['kpss_critical_values'] = {str(k): float(v) for k, v in kpss_critical.items()}
                    stationarity_results['is_stationary_kpss'] = bool(kpss_result[1] > 0.05)
                except Exception as e:
                    stationarity_results['kpss_error'] = str(e)
                
                return stationarity_results
            else:
                raise ValueError("Não foi possível extrair resíduos do modelo ajustado")
                
        except Exception as e:
            print(f"❌ Erro ao testar resíduos: {e}")
            # Fallback para dados originais
            try:
                print("🔄 Aplicando testes nos dados originais como fallback...")
                adf_result = adfuller(y)
                adf_critical = adf_result[4] if len(adf_result) > 4 and isinstance(adf_result[4], dict) else {}
                return {
                    'test_applied_to': 'original_data_fallback',
                    'adf_statistic': float(adf_result[0]),
                    'adf_pvalue': float(adf_result[1]),
                    'adf_critical_values': {str(k): float(v) for k, v in adf_critical.items()},
                    'is_stationary_adf': bool(adf_result[1] < 0.05),
                    'fallback_reason': str(e)
                }
            except Exception as fallback_error:
                return {
                    'test_applied_to': 'failed',
                    'error': f'Falha total: resíduos={str(e)}, original={str(fallback_error)}'
                }
    
    def _create_arima_visualizations(self, y, fitted_model):
        """Cria visualizações para ARIMA"""
        try:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            
            # Série temporal original
            axes[0,0].plot(self.df.index, y, 'o-', markersize=4)
            axes[0,0].set_title('Série Temporal Original', fontweight='bold')
            axes[0,0].grid(True, alpha=0.3)
            
            # ACF
            plot_acf(y, ax=axes[0,1], lags=min(20, len(y)//4))
            axes[0,1].set_title('Autocorrelação (ACF)', fontweight='bold')
            
            # PACF
            plot_pacf(y, ax=axes[0,2], lags=min(20, len(y)//4))
            axes[0,2].set_title('Autocorrelação Parcial (PACF)', fontweight='bold')
            
            # Valores ajustados vs originais (se modelo foi ajustado)
            if fitted_model is not None:
                try:
                    # Obter valores ajustados
                    fitted_values = None
                    
                    if hasattr(fitted_model, 'arima_res_') and fitted_model.arima_res_ is not None:
                        statsmodels_result = fitted_model.arima_res_
                        if hasattr(statsmodels_result, 'fittedvalues') and statsmodels_result.fittedvalues is not None:
                            fitted_values = statsmodels_result.fittedvalues
                    elif hasattr(fitted_model, 'fittedvalues') and fitted_model.fittedvalues is not None:
                        fitted_values = fitted_model.fittedvalues
                    
                    if fitted_values is not None:
                        axes[1,0].plot(self.df.index, y, 'o-', label='Original', markersize=4)
                        fitted_idx = self.df.index[:len(fitted_values)]
                        axes[1,0].plot(fitted_idx, fitted_values, 'r-', label='Ajustado', linewidth=2)
                        axes[1,0].set_title('Valores Originais vs Ajustados', fontweight='bold')
                        axes[1,0].legend()
                        axes[1,0].grid(True, alpha=0.3)
                        
                        # Resíduos
                        residuals = None
                        if hasattr(fitted_model, 'arima_res_') and fitted_model.arima_res_ is not None:
                            statsmodels_result = fitted_model.arima_res_
                            if hasattr(statsmodels_result, 'resid') and statsmodels_result.resid is not None:
                                residuals = statsmodels_result.resid
                        elif hasattr(fitted_model, 'resid') and fitted_model.resid is not None:
                            residuals = fitted_model.resid
                        
                        if residuals is not None:
                            if not hasattr(residuals, 'dropna'):
                                residuals = pd.Series(residuals)
                            residuals_clean = residuals.dropna()
                            
                            axes[1,1].plot(self.df.index[:len(residuals_clean)], residuals_clean, 'o-', markersize=4)
                            axes[1,1].axhline(y=0, color='r', linestyle='--', linewidth=2)
                            axes[1,1].set_title('Resíduos do Modelo', fontweight='bold')
                            axes[1,1].grid(True, alpha=0.3)
                            
                            # ACF dos resíduos
                            if len(residuals_clean) > 10:
                                plot_acf(residuals_clean, ax=axes[1,2], lags=min(15, len(residuals_clean)//4))
                                axes[1,2].set_title('ACF dos Resíduos', fontweight='bold')
                            else:
                                axes[1,2].text(0.5, 0.5, 'Poucos resíduos\npara ACF', ha='center', va='center', transform=axes[1,2].transAxes)
                                axes[1,2].set_title('ACF dos Resíduos (insuficiente)', fontweight='bold')
                    else:
                        # Se não conseguir obter valores ajustados
                        axes[1,0].plot(self.df.index, y, 'o-', markersize=4)
                        axes[1,0].set_title('Série Original (valores ajustados indisponíveis)', fontweight='bold')
                        axes[1,0].grid(True, alpha=0.3)
                        
                except Exception as e:
                    print(f"❌ Erro na visualização: {e}")
                    axes[1,0].plot(self.df.index, y, 'o-', markersize=4)
                    axes[1,0].set_title('Série Original (erro no modelo)', fontweight='bold')
                    axes[1,0].grid(True, alpha=0.3)
            else:
                # Se modelo não foi ajustado
                axes[1,0].plot(self.df.index, y, 'o-', markersize=4)
                axes[1,0].set_title('Série Original (modelo não ajustado)', fontweight='bold')
                axes[1,0].grid(True, alpha=0.3)
            
            plt.tight_layout()
            return self._fig_to_base64(fig)
            
        except Exception as e:
            print(f"❌ Erro na criação de visualizações: {e}")
            return None
    
    def _arima_placeholder(self):
        """Placeholder para ARIMA quando statsmodels não está disponível"""
        # Criar um gráfico simples da série temporal
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Série temporal
        ax1.plot(self.df.index, self.df['y'], 'o-', markersize=6)
        ax1.set_title('Série Temporal - ARIMA não disponível', fontweight='bold')
        ax1.set_ylabel('Valores')
        ax1.grid(True, alpha=0.3)
        
        # Diferenças para simular análise de estacionariedade
        diff_y = np.diff(self.df['y'])
        ax2.plot(self.df.index[1:], diff_y, 'o-', color='orange', markersize=6)
        ax2.set_title('Primeira Diferença', fontweight='bold')
        ax2.set_ylabel('Diferenças')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        results = {
            'summary': """ARIMA - Funcionalidade Limitada:
Para usar ARIMA completo, instale: pip install statsmodels pmdarima

Análise básica disponível:
- Média da série: {:.2f}
- Desvio padrão: {:.2f}
- Variação média das diferenças: {:.2f}""".format(
                np.mean(self.df['y']), 
                np.std(self.df['y']),
                np.std(diff_y) if len(diff_y) > 0 else 0
            )
        }
        
        return results, self._fig_to_base64(fig)
    
    def correlation_analysis(self):
        """Análise de correlação"""
        x_cols = [col for col in self.df.columns if col.startswith('x')]
        
        if not x_cols:
            return None, None
        
        # Matriz de correlação
        corr_cols = ['y'] + x_cols
        corr_matrix = self.df[corr_cols].corr()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Heatmap de correlação
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                   ax=ax1, square=True, linewidths=0.5)
        ax1.set_title('Matriz de Correlação', fontweight='bold')
        
        # Scatter plot entre Y e primeira variável X
        if len(x_cols) > 0:
            ax2.scatter(self.df[x_cols[0]], self.df['y'], alpha=0.6)
            correlation = self.df['y'].corr(self.df[x_cols[0]])
            ax2.set_xlabel(f'{x_cols[0]}')
            ax2.set_ylabel('y')
            ax2.set_title(f'Y vs {x_cols[0]} (r = {correlation:.3f})', fontweight='bold')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return self._fig_to_base64(fig), corr_matrix
    
    def _fig_to_base64(self, fig):
        """Converte figura matplotlib para base64"""
        img = io.BytesIO()
        fig.savefig(img, format='png', bbox_inches='tight', dpi=150, 
                   facecolor='white', edgecolor='none')
        img.seek(0)
        
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close(fig)
        
        return plot_url

    def _calculate_error_metrics(self, actual, predicted):
        """Calcula métricas de erro do modelo"""
        try:
            # Garantir que os arrays tenham o mesmo tamanho
            min_len = min(len(actual), len(predicted))
            actual = actual[:min_len]
            predicted = predicted[:min_len]
            
            # Remover NaN
            mask = ~(np.isnan(actual) | np.isnan(predicted))
            actual_clean = actual[mask]
            predicted_clean = predicted[mask]
            
            if len(actual_clean) == 0:
                return {'error': 'Não há dados válidos para cálculo de métricas'}
            
            metrics = {
                'mae': float(mean_absolute_error(actual_clean, predicted_clean)),
                'mse': float(mean_squared_error(actual_clean, predicted_clean)),
                'rmse': float(np.sqrt(mean_squared_error(actual_clean, predicted_clean))),
                'mape': float(mean_absolute_percentage_error(actual_clean, predicted_clean) * 100),
                'r2': float(r2_score(actual_clean, predicted_clean))
            }
            
            # Métricas adicionais
            residuals = actual_clean - predicted_clean
            metrics['mean_residual'] = float(np.mean(residuals))
            metrics['std_residual'] = float(np.std(residuals))
            
            return metrics
            
        except Exception as e:
            return {'error': f'Erro no cálculo de métricas: {str(e)}'}

    def _perform_model_diagnostics(self, fitted_model, residuals):
        """Realiza testes de diagnóstico do modelo"""
        diagnostics = {}
        
        try:
            if residuals is None:
                print("❌ Resíduos são None")
                return {'error': 'Resíduos não disponíveis'}
            
            # Converter para array numpy primeiro
            try:
                residuals_array = np.array(residuals).flatten()
                residuals_clean = residuals_array[~np.isnan(residuals_array)]
            except Exception as e:
                print(f"❌ Erro ao processar resíduos: {e}")
                return {'error': f'Erro ao processar resíduos: {str(e)}'}
            
            if len(residuals_clean) < 10:
                print(f"❌ Resíduos insuficientes: {len(residuals_clean)}")
                return {'error': f'Resíduos insuficientes para testes: {len(residuals_clean)}'}
            
            print(f"✅ Processando {len(residuals_clean)} resíduos para diagnósticos")
            
            # 1. Teste de Normalidade (Jarque-Bera)
            try:
                jb_result = jarque_bera(residuals_clean)
                jb_stat = jb_result[0]
                jb_pvalue = jb_result[1]
                diagnostics['normality'] = {
                    'jarque_bera_stat': float(jb_stat),
                    'jarque_bera_pvalue': float(jb_pvalue),
                    'is_normal': bool(jb_pvalue > 0.05)
                }
            except Exception as e:
                diagnostics['normality'] = {'error': str(e)}
            
            # 2. Teste de Autocorrelação (Ljung-Box)
            try:
                max_lags = min(10, max(1, len(residuals_clean)//4))
                lb_result = acorr_ljungbox(residuals_clean, lags=max_lags, return_df=True)
                
                if len(lb_result) > 0:
                    # Pegar último resultado (maior lag)
                    last_row = lb_result.iloc[-1]
                    lb_stat = float(last_row.iloc[0])
                    lb_pvalue = float(last_row.iloc[1])
                    
                    diagnostics['autocorrelation'] = {
                        'ljung_box_stat': lb_stat,
                        'ljung_box_pvalue': lb_pvalue,
                        'no_autocorr': bool(lb_pvalue > 0.05)
                    }
                    print(f"✅ Teste Ljung-Box: estatística={lb_stat:.4f}, p-valor={lb_pvalue:.4f}")
                else:
                    diagnostics['autocorrelation'] = {'error': 'Resultado vazio do teste Ljung-Box'}
            except Exception as e:
                print(f"❌ Erro no teste Ljung-Box: {e}")
                diagnostics['autocorrelation'] = {'error': f'Erro no teste Ljung-Box: {str(e)}'}
            
            # 3. Teste de Heterocedasticidade (Breusch-Pagan)
            try:
                # Precisamos de dados para o teste de heterocedasticidade
                if hasattr(fitted_model, 'arima_res_') and fitted_model.arima_res_ is not None:
                    model_res = fitted_model.arima_res_
                    if hasattr(model_res, 'resid') and hasattr(model_res, 'fittedvalues'):
                        fitted_vals = model_res.fittedvalues
                        if fitted_vals is not None and len(fitted_vals) >= len(residuals_clean):
                            fitted_vals_clean = fitted_vals[:len(residuals_clean)]
                            X_test = sm.add_constant(fitted_vals_clean)
                            lm, lm_pvalue, fvalue, f_pvalue = het_breuschpagan(residuals_clean, X_test)
                            diagnostics['heteroscedasticity'] = {
                                'breusch_pagan_stat': float(lm),
                                'breusch_pagan_pvalue': float(lm_pvalue),
                                'is_homoscedastic': bool(lm_pvalue > 0.05)
                            }
                        else:
                            diagnostics['heteroscedasticity'] = {'error': 'Valores ajustados indisponíveis'}
                    else:
                        diagnostics['heteroscedasticity'] = {'error': 'Atributos do modelo indisponíveis'}
                else:
                    diagnostics['heteroscedasticity'] = {'error': 'Modelo statsmodels indisponível'}
            except Exception as e:
                diagnostics['heteroscedasticity'] = {'error': str(e)}
            
            # 4. Teste de Durbin-Watson
            try:
                dw_stat = durbin_watson(residuals_clean)
                diagnostics['durbin_watson'] = {
                    'statistic': float(dw_stat),
                    'interpretation': 'No autocorrelation' if 1.5 < dw_stat < 2.5 else 'Possible autocorrelation'
                }
            except Exception as e:
                diagnostics['durbin_watson'] = {'error': str(e)}
            
            return diagnostics
            
        except Exception as e:
            return {'error': f'Erro geral nos diagnósticos: {str(e)}'}

    def _create_enhanced_visualizations(self, y, fitted_model, forecast_periods=12):
        """Cria visualizações aprimoradas incluindo previsão futura"""
        try:
            print(f"🎨 Criando visualizações aprimoradas...")
            print(f"📊 Dados: {len(y)} observações, Modelo: {type(fitted_model).__name__ if fitted_model else 'None'}")
            
            # Configurar matplotlib para não mostrar gráficos
            plt.ioff()
            
            fig = plt.figure(figsize=(20, 16))
            
            # Layout de subplots 3x3
            gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.4)
            
            # 1. Série temporal original
            ax1 = fig.add_subplot(gs[0, 0])
            try:
                if hasattr(self, 'df') and hasattr(self.df, 'index'):
                    ax1.plot(self.df.index, y, 'o-', markersize=3, color='blue', label='Original')
                else:
                    ax1.plot(range(len(y)), y, 'o-', markersize=3, color='blue', label='Original')
                ax1.set_title('Série Temporal Original', fontweight='bold')
                ax1.grid(True, alpha=0.3)
                ax1.legend()
                print("✅ Gráfico 1: Série original criado")
            except Exception as e:
                ax1.text(0.5, 0.5, f'Erro:\n{str(e)[:50]}', ha='center', va='center', transform=ax1.transAxes)
                ax1.set_title('Série Original (erro)', fontweight='bold')
                print(f"❌ Erro no gráfico 1: {e}")
            
            # 2. ACF da série original
            ax2 = fig.add_subplot(gs[0, 1])
            try:
                max_lags = min(20, max(1, len(y)//4))
                plot_acf(y, ax=ax2, lags=max_lags, auto_ylims=True)
                ax2.set_title('Autocorrelação (ACF)', fontweight='bold')
                print("✅ Gráfico 2: ACF criado")
            except Exception as e:
                ax2.text(0.5, 0.5, f'Erro ACF:\n{str(e)[:30]}', ha='center', va='center', transform=ax2.transAxes)
                ax2.set_title('ACF (erro)', fontweight='bold')
                print(f"❌ Erro no gráfico ACF: {e}")
            
            # 3. PACF da série original
            ax3 = fig.add_subplot(gs[0, 2])
            try:
                max_lags = min(20, max(1, len(y)//4))
                plot_pacf(y, ax=ax3, lags=max_lags, auto_ylims=True)
                ax3.set_title('Autocorrelação Parcial (PACF)', fontweight='bold')
                print("✅ Gráfico 3: PACF criado")
            except Exception as e:
                ax3.text(0.5, 0.5, f'Erro PACF:\n{str(e)[:30]}', ha='center', va='center', transform=ax3.transAxes)
                ax3.set_title('PACF (erro)', fontweight='bold')
                print(f"❌ Erro no gráfico PACF: {e}")
            
            if fitted_model is not None:
                # 4. Valores Preditos vs Reais
                ax4 = fig.add_subplot(gs[1, 0])
                fitted_values = None
                residuals = None
                
                try:
                    if hasattr(fitted_model, 'arima_res_') and fitted_model.arima_res_ is not None:
                        statsmodels_result = fitted_model.arima_res_
                        if hasattr(statsmodels_result, 'fittedvalues'):
                            fitted_values = statsmodels_result.fittedvalues
                        if hasattr(statsmodels_result, 'resid'):
                            residuals = statsmodels_result.resid
                    elif hasattr(fitted_model, 'fittedvalues'):
                        fitted_values = fitted_model.fittedvalues
                        if hasattr(fitted_model, 'resid'):
                            residuals = fitted_model.resid
                    
                    if fitted_values is not None:
                        # Ajustar tamanhos
                        min_len = min(len(y), len(fitted_values))
                        y_plot = y[:min_len]
                        fitted_plot = fitted_values[:min_len]
                        
                        ax4.plot(self.df.index[:min_len], y_plot, 'o-', label='Real', markersize=4, color='blue')
                        ax4.plot(self.df.index[:min_len], fitted_plot, 's-', label='Predito', markersize=4, color='red')
                        ax4.set_title('Valores Reais vs Preditos', fontweight='bold')
                        ax4.legend()
                        ax4.grid(True, alpha=0.3)
                        
                        # 5. Dispersão Real vs Predito
                        ax5 = fig.add_subplot(gs[1, 1])
                        if fitted_values is not None and len(fitted_values) > 0:
                            try:
                                min_len = min(len(y), len(fitted_values))
                                y_plot = y[:min_len]
                                fitted_plot = np.array(fitted_values)[:min_len]
                                
                                ax5.scatter(y_plot, fitted_plot, alpha=0.7, color='green', s=20)
                                min_val, max_val = min(min(y_plot), min(fitted_plot)), max(max(y_plot), max(fitted_plot))
                                ax5.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
                                ax5.set_xlabel('Valores Reais')
                                ax5.set_ylabel('Valores Preditos')
                                ax5.set_title('Dispersão: Real vs Predito', fontweight='bold')
                                ax5.grid(True, alpha=0.3)
                                print("✅ Gráfico 5: Dispersão criado")
                            except Exception as e:
                                ax5.text(0.5, 0.5, f'Erro Dispersão:\n{str(e)[:40]}', ha='center', va='center', transform=ax5.transAxes)
                                ax5.set_title('Dispersão (erro)', fontweight='bold')
                                print(f"❌ Erro no gráfico de dispersão: {e}")
                        else:
                            ax5.text(0.5, 0.5, 'Valores ajustados\nnão disponíveis', ha='center', va='center', transform=ax5.transAxes)
                            ax5.set_title('Dispersão (indisponível)', fontweight='bold')
                    
                    # 6. Resíduos
                    ax6 = fig.add_subplot(gs[1, 2])
                    if residuals is not None and len(residuals) > 0:
                        try:
                            residuals_array = np.array(residuals).flatten()
                            residuals_clean = residuals_array[~np.isnan(residuals_array)]
                            
                            if len(residuals_clean) > 0:
                                if hasattr(self, 'df') and hasattr(self.df, 'index'):
                                    index_resid = self.df.index[:len(residuals_clean)]
                                else:
                                    index_resid = range(len(residuals_clean))
                                
                                ax6.plot(index_resid, residuals_clean, 'o-', markersize=3, color='purple')
                                ax6.axhline(y=0, color='r', linestyle='--', linewidth=2)
                                ax6.set_title('Resíduos do Modelo', fontweight='bold')
                                ax6.grid(True, alpha=0.3)
                                print(f"✅ Gráfico 6: Resíduos criado ({len(residuals_clean)} pontos)")
                                
                                # 7. Q-Q Plot dos Resíduos
                                ax7 = fig.add_subplot(gs[2, 0])
                                try:
                                    stats.probplot(residuals_clean, dist="norm", plot=ax7)
                                    ax7.set_title('Q-Q Plot dos Resíduos', fontweight='bold')
                                    ax7.grid(True, alpha=0.3)
                                    print("✅ Gráfico 7: Q-Q Plot criado")
                                except Exception as e:
                                    ax7.text(0.5, 0.5, f'Erro Q-Q:\n{str(e)[:30]}', ha='center', va='center', transform=ax7.transAxes)
                                    ax7.set_title('Q-Q Plot (erro)', fontweight='bold')
                                    print(f"❌ Erro no Q-Q Plot: {e}")
                                
                                # 8. ACF dos Resíduos
                                ax8 = fig.add_subplot(gs[2, 1])
                                try:
                                    if len(residuals_clean) > 10:
                                        max_lags = min(15, max(1, len(residuals_clean)//4))
                                        plot_acf(residuals_clean, ax=ax8, lags=max_lags, auto_ylims=True)
                                        ax8.set_title('ACF dos Resíduos', fontweight='bold')
                                        print("✅ Gráfico 8: ACF Resíduos criado")
                                    else:
                                        ax8.text(0.5, 0.5, 'Resíduos\ninsuficientes', ha='center', va='center', transform=ax8.transAxes)
                                        ax8.set_title('ACF Resíduos (insuficiente)', fontweight='bold')
                                except Exception as e:
                                    ax8.text(0.5, 0.5, f'Erro ACF Resíduos:\n{str(e)[:25]}', ha='center', va='center', transform=ax8.transAxes)
                                    ax8.set_title('ACF Resíduos (erro)', fontweight='bold')
                                    print(f"❌ Erro no ACF dos resíduos: {e}")
                            else:
                                ax6.text(0.5, 0.5, 'Resíduos\nválidos insuficientes', ha='center', va='center', transform=ax6.transAxes)
                                ax6.set_title('Resíduos (insuficiente)', fontweight='bold')
                                # Criar subplots vazios para manter layout
                                ax7 = fig.add_subplot(gs[2, 0])
                                ax7.text(0.5, 0.5, 'Dados\nindisponíveis', ha='center', va='center', transform=ax7.transAxes)
                                ax7.set_title('Q-Q Plot (indisponível)', fontweight='bold')
                                ax8 = fig.add_subplot(gs[2, 1])
                                ax8.text(0.5, 0.5, 'Dados\nindisponíveis', ha='center', va='center', transform=ax8.transAxes)
                                ax8.set_title('ACF Resíduos (indisponível)', fontweight='bold')
                        except Exception as e:
                            ax6.text(0.5, 0.5, f'Erro Resíduos:\n{str(e)[:30]}', ha='center', va='center', transform=ax6.transAxes)
                            ax6.set_title('Resíduos (erro)', fontweight='bold')
                            print(f"❌ Erro no gráfico de resíduos: {e}")
                            # Criar subplots vazios para manter layout
                            ax7 = fig.add_subplot(gs[2, 0])
                            ax7.text(0.5, 0.5, 'Erro nos\ndados', ha='center', va='center', transform=ax7.transAxes)
                            ax7.set_title('Q-Q Plot (erro)', fontweight='bold')
                            ax8 = fig.add_subplot(gs[2, 1])
                            ax8.text(0.5, 0.5, 'Erro nos\ndados', ha='center', va='center', transform=ax8.transAxes)
                            ax8.set_title('ACF Resíduos (erro)', fontweight='bold')
                        
                        # 9. Previsão Futura
                        ax9 = fig.add_subplot(gs[2, 2])
                        try:
                            print("🔮 Criando previsão futura...")
                            forecast_result = self._make_forecast(fitted_model, y, forecast_periods)
                            if forecast_result and 'forecast' in forecast_result:
                                # Plotar série histórica
                                historical_periods = min(36, len(y))  # Últimos 36 períodos
                                y_recent = y[-historical_periods:]
                                
                                if hasattr(self, 'df') and hasattr(self.df, 'index'):
                                    recent_index = self.df.index[-historical_periods:]
                                    last_date = self.df.index[-1]
                                    # Criar datas futuras simples
                                    if isinstance(last_date, pd.Timestamp):
                                        future_dates = pd.date_range(start=last_date, periods=forecast_periods+1, freq='M')[1:]
                                    else:
                                        future_dates = range(len(self.df.index), len(self.df.index) + forecast_periods)
                                else:
                                    recent_index = range(len(y)-historical_periods, len(y))
                                    future_dates = range(len(y), len(y) + forecast_periods)
                                
                                ax9.plot(recent_index, y_recent, 'o-', label='Histórico', markersize=3, color='blue')
                                
                                forecast_values = forecast_result['forecast']
                                ax9.plot(future_dates, forecast_values, 's-', label='Previsão', markersize=3, color='red')
                                
                                # Intervalo de confiança se disponível
                                if 'conf_int' in forecast_result and forecast_result['conf_int'] is not None:
                                    try:
                                        conf_int = forecast_result['conf_int']
                                        ax9.fill_between(future_dates, conf_int[:, 0], conf_int[:, 1], 
                                                       alpha=0.3, color='red', label='IC 95%')
                                    except Exception as e:
                                        print(f"⚠️ Erro no intervalo de confiança: {e}")
                                
                                ax9.set_title(f'Previsão para {forecast_periods} Períodos', fontweight='bold')
                                ax9.legend()
                                ax9.grid(True, alpha=0.3)
                                print("✅ Gráfico 9: Previsão criado")
                            else:
                                ax9.text(0.5, 0.5, 'Previsão\nindisponível', ha='center', va='center', transform=ax9.transAxes)
                                ax9.set_title('Previsão (erro)', fontweight='bold')
                                print("❌ Previsão indisponível")
                        except Exception as e:
                            ax9.text(0.5, 0.5, f'Erro na\nprevisão:\n{str(e)[:30]}', ha='center', va='center', transform=ax9.transAxes)
                            ax9.set_title('Previsão (erro)', fontweight='bold')
                            print(f"❌ Erro na previsão: {e}")
                    else:
                        # Se não há resíduos, criar todos os subplots vazios
                        ax6.text(0.5, 0.5, 'Dados\nindisponíveis', ha='center', va='center', transform=ax6.transAxes)
                        ax6.set_title('Resíduos (indisponível)', fontweight='bold')
                        
                        ax7 = fig.add_subplot(gs[2, 0])
                        ax7.text(0.5, 0.5, 'Dados\nindisponíveis', ha='center', va='center', transform=ax7.transAxes)
                        ax7.set_title('Q-Q Plot (indisponível)', fontweight='bold')
                        
                        ax8 = fig.add_subplot(gs[2, 1])
                        ax8.text(0.5, 0.5, 'Dados\nindisponíveis', ha='center', va='center', transform=ax8.transAxes)
                        ax8.set_title('ACF Resíduos (indisponível)', fontweight='bold')
                        
                        ax9 = fig.add_subplot(gs[2, 2])
                        ax9.text(0.5, 0.5, 'Dados\nindisponíveis', ha='center', va='center', transform=ax9.transAxes)
                        ax9.set_title('Previsão (indisponível)', fontweight='bold')
                        print("⚠️ Resíduos não disponíveis")
                except Exception as e:
                    print(f"❌ Erro na criação de gráficos avançados: {e}")
                    # Criar gráficos básicos em caso de erro
                    for i, (pos, title) in enumerate([(gs[1, 0], 'Real vs Predito'), (gs[1, 1], 'Dispersão'), 
                                                     (gs[1, 2], 'Resíduos'), (gs[2, 0], 'Q-Q Plot'), 
                                                     (gs[2, 1], 'ACF Resíduos'), (gs[2, 2], 'Previsão')]):
                        ax = fig.add_subplot(pos)
                        ax.text(0.5, 0.5, 'Erro na\nvisualização', ha='center', va='center', transform=ax.transAxes)
                        ax.set_title(f'{title} (erro)', fontweight='bold')
            
            plt.suptitle('Análise Completa do Modelo ARIMA', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            result = self._fig_to_base64(fig)
            print(f"✅ Visualizações aprimoradas criadas com sucesso")
            return result
            
        except Exception as e:
            print(f"❌ Erro geral na criação de visualizações aprimoradas: {e}")
            return None

    def _make_forecast(self, fitted_model, y, periods=12):
        """Realiza previsão futura usando o modelo ajustado"""
        try:
            if fitted_model is None:
                print("❌ Modelo não fornecido para previsão")
                return None
            
            print(f"🔮 Iniciando previsão de {periods} períodos...")
            print(f"📊 Tipo do modelo: {type(fitted_model).__name__}")
            
            forecast_result = {}
            
            # Tentar fazer previsão com pmdarima
            if hasattr(fitted_model, 'forecast'):
                try:
                    print("✅ Usando método forecast do pmdarima")
                    forecast, conf_int = fitted_model.forecast(n_periods=periods, return_conf_int=True)
                    forecast_result['forecast'] = forecast
                    forecast_result['conf_int'] = conf_int
                    print(f"✅ Previsão pmdarima concluída: {len(forecast)} valores")
                    return forecast_result
                except Exception as e:
                    print(f"❌ Erro no forecast pmdarima: {e}")
            
            # Tentar via statsmodels através do pmdarima
            if hasattr(fitted_model, 'arima_res_') and fitted_model.arima_res_ is not None:
                try:
                    print("✅ Tentando via arima_res_ (statsmodels)")
                    statsmodels_result = fitted_model.arima_res_
                    if hasattr(statsmodels_result, 'forecast'):
                        forecast_output = statsmodels_result.forecast(steps=periods)
                        if hasattr(forecast_output, 'predicted_mean'):
                            forecast_result['forecast'] = forecast_output.predicted_mean
                            if hasattr(forecast_output, 'conf_int'):
                                forecast_result['conf_int'] = forecast_output.conf_int()
                        else:
                            forecast_result['forecast'] = forecast_output
                        print(f"✅ Previsão statsmodels concluída")
                        return forecast_result
                    elif hasattr(statsmodels_result, 'predict'):
                        print("✅ Usando método predict do statsmodels")
                        start_idx = len(y)
                        end_idx = len(y) + periods - 1
                        forecast_output = statsmodels_result.predict(start=start_idx, end=end_idx)
                        forecast_result['forecast'] = forecast_output
                        print(f"✅ Previsão predict concluída: {len(forecast_output)} valores")
                        return forecast_result
                except Exception as e:
                    print(f"❌ Erro no forecast statsmodels: {e}")
            
            # Tentar predict direto
            if hasattr(fitted_model, 'predict'):
                try:
                    print("✅ Tentando método predict direto")
                    start_idx = len(y)
                    end_idx = len(y) + periods - 1
                    forecast_output = fitted_model.predict(start=start_idx, end=end_idx)
                    forecast_result['forecast'] = forecast_output
                    print(f"✅ Previsão predict direto concluída: {len(forecast_output)} valores")
                    return forecast_result
                except Exception as e:
                    print(f"❌ Erro no predict direto: {e}")
            
            print("❌ Nenhum método de previsão funcionou")
            return None
            
        except Exception as e:
            print(f"❌ Erro geral na previsão: {e}")
            return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        # Obter dados do formulário
        data_input = request.form['data_input']
        start_date = request.form['start_date']
        analysis_type = request.form['analysis_type']
        freq = request.form.get('frequency', 'M')
        
        # Processar dados
        processor = DataProcessor()
        values = processor.parse_brazilian_currency(data_input)
        
        if len(values) == 0:
            return jsonify({'error': 'Nenhum dado válido encontrado'})
        
        # Gerar datas
        dates = processor.generate_date_range(start_date, len(values), freq)
        
        # Processar variáveis X se fornecidas
        x_vars = []
        x_var_inputs = request.form.getlist('x_variables')
        if x_var_inputs:
            for x_input in x_var_inputs:
                if x_input and x_input.strip():
                    x_values = processor.parse_brazilian_currency(x_input)
                    if len(x_values) == len(values):
                        x_vars.append(x_values)
        
        # Criar objeto de análise
        analysis = StatisticalAnalysis(values, dates, x_vars if x_vars else None)
        
        results = {
            'data_summary': {
                'n_observations': len(values),
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }
        }
        
        # Executar análise baseada no tipo selecionado
        if analysis_type == 'ols':
            summary, plot = analysis.ols_regression()
            results['model_summary'] = summary
            results['plot'] = plot
            
        elif analysis_type == 'multiple':
            summary, plot = analysis.multiple_regression()
            if summary and plot:
                results['model_summary'] = summary
                results['plot'] = plot
            else:
                return jsonify({'error': 'Variáveis X são necessárias para regressão múltipla'})
                
        elif analysis_type == 'arima':
            # Parâmetros ARIMA básicos
            p = request.form.get('arima_p', 1, type=int)
            d = request.form.get('arima_d', 1, type=int)
            q = request.form.get('arima_q', 1, type=int)
            
            # Parâmetros sazonais manuais
            seasonal_p = request.form.get('seasonal_p', 1, type=int)
            seasonal_d = request.form.get('seasonal_d', 1, type=int)
            seasonal_q = request.form.get('seasonal_q', 1, type=int)
            seasonal_s = request.form.get('seasonal_s', 12, type=int)
            
            # Verificar opções avançadas
            auto_arima_flag = 'auto_arima' in request.form
            seasonal_flag = 'seasonal' in request.form
            use_exog_flag = 'use_exog' in request.form
            comparison_flag = 'comparison_mode' in request.form  # Novo: verificar checkbox de comparação
            
            # Preparar variáveis exógenas se solicitado
            exog_vars = None
            if use_exog_flag and x_vars:
                # Usar as variáveis X como exógenas
                exog_vars = [f'x{i+1}' for i in range(len(x_vars))]
            
            print(f"🔍 Debug ARIMA:")
            print(f"  - auto_arima: {auto_arima_flag}")
            print(f"  - seasonal: {seasonal_flag}")
            print(f"  - use_exog: {use_exog_flag}")
            print(f"  - comparison_mode: {comparison_flag}")  # Novo: log da comparação
            print(f"  - order: ({p}, {d}, {q})")
            print(f"  - seasonal_order: ({seasonal_p}, {seasonal_d}, {seasonal_q}, {seasonal_s})")
            print(f"  - exog_vars: {exog_vars}")
            
            # Verificar se deve fazer comparação (novo comportamento)
            should_compare = comparison_flag and use_exog_flag and x_vars
            
            if should_compare:
                print("🔄 Modo COMPARAÇÃO ativado - executando ambos os modelos...")
                # Forçar comparação: executar auto-ARIMA com e sem variáveis exógenas
                arima_results, plot = analysis.arima_analysis(
                    auto=True,  # Forçar auto no modo comparação
                    seasonal=seasonal_flag,
                    exog_vars=exog_vars,
                    comparison_mode=True  # Novo: ativar modo comparação explicitamente
                )
            elif auto_arima_flag:
                print("🤖 Executando Auto-ARIMA/SARIMAX...")
                arima_results, plot = analysis.arima_analysis(
                    auto=True, 
                    seasonal=seasonal_flag,
                    exog_vars=exog_vars
                )
            else:
                print(f"📊 Executando modelo manual...")
                # Preparar ordem sazonal se necessário
                seasonal_order = (seasonal_p, seasonal_d, seasonal_q, seasonal_s) if seasonal_flag else None
                arima_results, plot = analysis.arima_analysis(
                    order=(p, d, q), 
                    auto=False,
                    seasonal=seasonal_flag,
                    seasonal_order=seasonal_order,
                    exog_vars=exog_vars
                )
            
            results['arima_results'] = arima_results
            if plot:
                results['plot'] = plot
            
            # Adicionar análises avançadas se há modelo ARIMA
            if arima_results and isinstance(arima_results, dict):
                # Extrair dados do modelo se disponível
                fitted_model = None
                residuals = None
                fitted_values = None
                
                # Tentar extrair modelo do resultado - prioritizar o melhor modelo no modo comparação
                if 'model' in arima_results:
                    # Modo simples
                    fitted_model = arima_results['model']
                    print(f"🔍 Usando modelo simples")
                elif 'comparison_mode' in arima_results and arima_results['comparison_mode']:
                    # Modo comparação - usar o melhor modelo
                    better_model_key = arima_results.get('better_model', 'with_exog')
                    if better_model_key == 'with_exog' and 'model_with_exog' in arima_results:
                        fitted_model = arima_results['model_with_exog'].get('model')
                        print(f"🔍 Modo comparação: usando modelo COM variáveis exógenas (melhor)")
                    elif better_model_key == 'without_exog' and 'model_without_exog' in arima_results:
                        fitted_model = arima_results['model_without_exog'].get('model')
                        print(f"🔍 Modo comparação: usando modelo SEM variáveis exógenas (melhor)")
                    else:
                        # Fallback: usar qualquer modelo disponível
                        if 'model_with_exog' in arima_results and arima_results['model_with_exog'].get('model'):
                            fitted_model = arima_results['model_with_exog']['model']
                            print(f"🔍 Fallback: usando modelo COM variáveis exógenas")
                        elif 'model_without_exog' in arima_results and arima_results['model_without_exog'].get('model'):
                            fitted_model = arima_results['model_without_exog']['model']
                            print(f"🔍 Fallback: usando modelo SEM variáveis exógenas")
                else:
                    # Fallback para compatibilidade
                    if 'model_without_exog' in arima_results:
                        fitted_model = arima_results['model_without_exog']
                        print(f"🔍 Fallback: modelo sem exógenas")
                    elif 'model_with_exog' in arima_results:
                        fitted_model = arima_results['model_with_exog']
                        print(f"🔍 Fallback: modelo com exógenas")
                
                # Extrair resíduos e valores ajustados
                if fitted_model and not isinstance(fitted_model, str):
                    try:
                        print(f"🔍 Extraindo dados do modelo {type(fitted_model).__name__}")
                        
                        if hasattr(fitted_model, 'arima_res_') and fitted_model.arima_res_:
                            statsmodels_result = fitted_model.arima_res_
                            print("✅ Encontrado arima_res_")
                            if hasattr(statsmodels_result, 'resid'):
                                residuals = statsmodels_result.resid
                                print(f"✅ Resíduos extraídos: {len(residuals)} observações")
                            if hasattr(statsmodels_result, 'fittedvalues'):
                                fitted_values = statsmodels_result.fittedvalues
                                print(f"✅ Valores ajustados extraídos: {len(fitted_values)} observações")
                        elif hasattr(fitted_model, 'resid'):
                            residuals = fitted_model.resid
                            print(f"✅ Resíduos diretos extraídos: {len(residuals)} observações")
                            if hasattr(fitted_model, 'fittedvalues'):
                                fitted_values = fitted_model.fittedvalues
                                print(f"✅ Valores ajustados diretos extraídos: {len(fitted_values)} observações")
                        else:
                            print("❌ Não foi possível extrair resíduos ou valores ajustados")
                    except Exception as e:
                        print(f"❌ Erro ao extrair dados do modelo: {e}")
                
                # Calcular métricas de erro
                print(f"🔍 Verificando valores ajustados: {fitted_values is not None and len(fitted_values) > 0 if fitted_values is not None else False}")
                if fitted_values is not None and len(fitted_values) > 0:
                    try:
                        print(f"📊 Calculando métricas de erro...")
                        actual_values = np.array(values)
                        fitted_array = np.array(fitted_values)
                        print(f"📊 Tamanhos - Atual: {len(actual_values)}, Ajustado: {len(fitted_array)}")
                        error_metrics = analysis._calculate_error_metrics(actual_values, fitted_array)
                        print(f"✅ Métricas calculadas: {list(error_metrics.keys()) if isinstance(error_metrics, dict) else 'erro'}")
                        results['error_metrics'] = error_metrics
                    except Exception as e:
                        print(f"❌ Erro no cálculo de métricas: {e}")
                        results['error_metrics'] = {'error': str(e)}
                else:
                    print(f"⚠️ Valores ajustados não disponíveis para métricas")
                    results['error_metrics'] = {'error': 'Valores ajustados não disponíveis'}
                
                # Realizar testes de diagnóstico
                print(f"🔍 Verificando resíduos: {residuals is not None and len(residuals) > 0 if residuals is not None else False}")
                if residuals is not None and len(residuals) > 0:
                    try:
                        print(f"🔬 Realizando testes de diagnóstico...")
                        diagnostics = analysis._perform_model_diagnostics(fitted_model, residuals)
                        print(f"✅ Diagnósticos calculados: {list(diagnostics.keys()) if isinstance(diagnostics, dict) else 'erro'}")
                        results['diagnostics'] = diagnostics
                    except Exception as e:
                        print(f"❌ Erro nos diagnósticos: {e}")
                        results['diagnostics'] = {'error': str(e)}
                else:
                    print(f"⚠️ Resíduos não disponíveis para diagnósticos")
                    results['diagnostics'] = {'error': 'Resíduos não disponíveis'}
                
                # Criar visualizações aprimoradas
                try:
                    enhanced_plot = analysis._create_enhanced_visualizations(np.array(values), fitted_model)
                    if enhanced_plot:
                        results['enhanced_plot'] = enhanced_plot
                    else:
                        results['enhanced_plot'] = ""
                except Exception as e:
                    print(f"❌ Erro nas visualizações aprimoradas: {e}")
                    results['enhanced_plot'] = ""
        
        # Análise de correlação se houver variáveis X
        if x_vars:
            corr_result = analysis.correlation_analysis()
            if corr_result and corr_result[0] and corr_result[1] is not None:  # Se não retornou None
                results['correlation_plot'] = corr_result[0]
                # Converter matriz de correlação para formato JSON serializável
                corr_matrix = corr_result[1]
                results['correlation_matrix'] = {
                    str(k): {str(k2): float(v2) for k2, v2 in v.items()} 
                    for k, v in corr_matrix.to_dict().items()
                }
        
        # Garantir que todos os dados sejam JSON serializáveis
        results = make_json_serializable(results)
        
        # Log final para verificar o que está sendo enviado
        print(f"📦 Resultado final contém: {list(results.keys())}")
        if 'error_metrics' in results:
            print(f"📊 Métricas enviadas: {results['error_metrics']}")
        if 'diagnostics' in results:
            print(f"🔬 Diagnósticos enviados: {list(results['diagnostics'].keys()) if isinstance(results['diagnostics'], dict) else results['diagnostics']}")
        
        return jsonify(results)
        
    except Exception as e:
        return jsonify({'error': f'Erro na análise: {str(e)}'})

if __name__ == '__main__':
    print("🚀 Iniciando servidor Flask...")
    print("📊 Site de Análise de Séries Temporais")
    print(f"📦 statsmodels: {'✅ Disponível' if STATSMODELS_AVAILABLE else '❌ Não disponível'}")
    print(f"🤖 auto-ARIMA: {'✅ Disponível' if AUTO_ARIMA_AVAILABLE else '❌ Não disponível'}")
    print("🌐 Acesse: http://localhost:5000")
    app.run(debug=True)