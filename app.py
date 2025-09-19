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

# Imports básicos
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
from sklearn.metrics import r2_score, mean_squared_error

# Imports opcionais (será verificado se estão disponíveis)
try:
    import statsmodels.api as sm
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller, kpss
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    from statsmodels.stats.diagnostic import acorr_ljungbox
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("Aviso: statsmodels não disponível. Funcionalidades ARIMA limitadas.")

# Auto ARIMA
try:
    from pmdarima import auto_arima
    AUTO_ARIMA_AVAILABLE = True
    print("✅ pmdarima disponível - Auto-ARIMA funcionará!")
except ImportError:
    AUTO_ARIMA_AVAILABLE = False
    print("⚠️ pmdarima não disponível. Auto-ARIMA não funcionará.")

app = Flask(__name__)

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
    """Classe para análises estatísticas"""
    
    def __init__(self, data, dates, x_vars=None):
        self.df = pd.DataFrame({'y': data, 'date': dates})
        self.df.set_index('date', inplace=True)
        
        if x_vars:
            for i, x_var in enumerate(x_vars):
                self.df[f'x{i+1}'] = x_var
    
    def ols_regression(self):
        """Regressão OLS simples usando sklearn"""
        # Criar variável de tempo
        self.df['time'] = range(len(self.df))
        
        X = self.df[['time']].values
        y = self.df['y'].values
        
        # Usar sklearn para regressão
        model = LinearRegression()
        model.fit(X, y)
        
        # Predições e métricas
        y_pred = model.predict(X)
        r2 = r2_score(y, y_pred)
        mse = mean_squared_error(y, y_pred)
        residuals = y - y_pred
        
        # Criar gráfico
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Gráfico da série temporal com linha de tendência
        ax1.plot(self.df.index, self.df['y'], 'o-', label='Dados Originais')
        ax1.plot(self.df.index, y_pred, 'r-', label='Linha de Tendência')
        ax1.set_title('Regressão Linear - OLS')
        ax1.set_ylabel('Valores')
        ax1.legend()
        ax1.grid(True)
        
        # Gráfico de resíduos
        ax2.scatter(y_pred, residuals)
        ax2.axhline(y=0, color='r', linestyle='--')
        ax2.set_title('Gráfico de Resíduos')
        ax2.set_xlabel('Valores Ajustados')
        ax2.set_ylabel('Resíduos')
        ax2.grid(True)
        
        plt.tight_layout()
        
        # Criar resumo simples
        summary = f"""
Regressão Linear Simples - Resumo:
================================
R² (coeficiente de determinação): {r2:.4f}
MSE (erro quadrático médio): {mse:.4f}
RMSE (raiz do erro quadrático médio): {np.sqrt(mse):.4f}
Coeficiente angular: {model.coef_[0]:.4f}
Intercepto: {model.intercept_:.4f}

Equação: y = {model.intercept_:.4f} + {model.coef_[0]:.4f} * tempo
        """
        
        return {'summary': summary, 'r2': r2, 'mse': mse}, self._fig_to_base64(fig)
    
    def multiple_regression(self):
        """Regressão múltipla usando sklearn"""
        x_cols = [col for col in self.df.columns if col.startswith('x')]
        
        if not x_cols:
            return None, None
        
        # Adicionar variável de tempo
        self.df['time'] = range(len(self.df))
        feature_cols = ['time'] + x_cols
        
        X = self.df[feature_cols].values
        y = self.df['y'].values
        
        # Usar sklearn para regressão
        model = LinearRegression()
        model.fit(X, y)
        
        # Predições e métricas
        y_pred = model.predict(X)
        r2 = r2_score(y, y_pred)
        mse = mean_squared_error(y, y_pred)
        residuals = y - y_pred
        
        # Criar visualizações
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Série temporal original vs ajustada
        axes[0,0].plot(self.df.index, y, 'o-', label='Original')
        axes[0,0].plot(self.df.index, y_pred, 'r-', label='Ajustado')
        axes[0,0].set_title('Valores Originais vs Ajustados')
        axes[0,0].legend()
        axes[0,0].grid(True)
        
        # Resíduos vs valores ajustados
        axes[0,1].scatter(y_pred, residuals)
        axes[0,1].axhline(y=0, color='r', linestyle='--')
        axes[0,1].set_title('Resíduos vs Valores Ajustados')
        axes[0,1].set_xlabel('Valores Ajustados')
        axes[0,1].set_ylabel('Resíduos')
        axes[0,1].grid(True)
        
        # Q-Q plot dos resíduos
        stats.probplot(residuals, dist="norm", plot=axes[1,0])
        axes[1,0].set_title('Q-Q Plot dos Resíduos')
        
        # Histograma dos resíduos
        axes[1,1].hist(residuals, bins=20, alpha=0.7, edgecolor='black')
        axes[1,1].set_title('Histograma dos Resíduos')
        axes[1,1].set_xlabel('Resíduos')
        axes[1,1].set_ylabel('Frequência')
        
        plt.tight_layout()
        
        # Criar resumo
        summary = f"""
Regressão Múltipla - Resumo:
===========================
R² (coeficiente de determinação): {r2:.4f}
MSE (erro quadrático médio): {mse:.4f}
RMSE (raiz do erro quadrático médio): {np.sqrt(mse):.4f}
Intercepto: {model.intercept_:.4f}

Coeficientes:
"""
        for i, col in enumerate(feature_cols):
            summary += f"  {col}: {model.coef_[i]:.4f}\n"
        
        return {'summary': summary, 'r2': r2, 'mse': mse}, self._fig_to_base64(fig)
    
    def arima_analysis(self, order=None, auto=True):
        """Análise ARIMA"""
        y = self.df['y']
        
        results = {}
        
        # Teste de estacionariedade
        adf_result = adfuller(y)
        kpss_result = kpss(y)
        
        results['stationarity'] = {
            'adf_statistic': adf_result[0],
            'adf_pvalue': adf_result[1],
            'adf_critical_values': adf_result[4],
            'kpss_statistic': kpss_result[0],
            'kpss_pvalue': kpss_result[1],
            'kpss_critical_values': kpss_result[3]
        }
        
        # Auto ARIMA ou ARIMA manual
        if auto and auto_arima is not None:
            model = auto_arima(y, 
                              start_p=0, start_q=0, 
                              max_p=5, max_q=5, 
                              seasonal=False,
                              stepwise=True, 
                              suppress_warnings=True,
                              error_action='ignore')
            
            fitted_model = model
            results['auto_arima_order'] = model.order
        else:
            if order is None:
                order = (1, 1, 1)  # Default
            
            model = ARIMA(y, order=order)
            fitted_model = model.fit()
            results['manual_order'] = order
        
        # Criar visualizações
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Série temporal original
        axes[0,0].plot(self.df.index, y)
        axes[0,0].set_title('Série Temporal Original')
        axes[0,0].grid(True)
        
        # ACF
        plot_acf(y, ax=axes[0,1], lags=20)
        axes[0,1].set_title('Autocorrelação (ACF)')
        
        # PACF
        plot_pacf(y, ax=axes[0,2], lags=20)
        axes[0,2].set_title('Autocorrelação Parcial (PACF)')
        
        # Valores ajustados vs originais
        if hasattr(fitted_model, 'fittedvalues'):
            fitted_values = fitted_model.fittedvalues
        else:
            fitted_values = fitted_model.predict(start=0, end=len(y)-1)
            
        axes[1,0].plot(self.df.index, y, label='Original')
        axes[1,0].plot(self.df.index, fitted_values, 'r-', label='Ajustado')
        axes[1,0].set_title('Valores Originais vs Ajustados')
        axes[1,0].legend()
        axes[1,0].grid(True)
        
        # Resíduos
        if hasattr(fitted_model, 'resid'):
            residuals = fitted_model.resid
        else:
            residuals = y - fitted_values
            
        axes[1,1].plot(self.df.index, residuals)
        axes[1,1].axhline(y=0, color='r', linestyle='--')
        axes[1,1].set_title('Resíduos')
        axes[1,1].grid(True)
        
        # ACF dos resíduos
        plot_acf(residuals.dropna(), ax=axes[1,2], lags=20)
        axes[1,2].set_title('ACF dos Resíduos')
        
        plt.tight_layout()
        
        # Testes de diagnóstico
        ljung_box = acorr_ljungbox(residuals.dropna(), lags=10, return_df=True)
        results['ljung_box'] = ljung_box
        
        # Informações do modelo
        if hasattr(fitted_model, 'summary'):
            results['summary'] = str(fitted_model.summary())
        
        return fitted_model, self._fig_to_base64(fig), results
    
    def correlation_analysis(self):
        """Análise de correlação"""
        if len([col for col in self.df.columns if col.startswith('x')]) == 0:
            return None
        
        # Matriz de correlação
        corr_matrix = self.df.corr()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Heatmap de correlação
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax1)
        ax1.set_title('Matriz de Correlação')
        
        # Scatter plot matrix (apenas algumas variáveis se houver muitas)
        vars_to_plot = ['y'] + [col for col in self.df.columns if col.startswith('x')][:3]
        if len(vars_to_plot) > 1:
            pd.plotting.scatter_matrix(self.df[vars_to_plot], ax=ax2, alpha=0.7)
            ax2.set_title('Scatter Plot Matrix')
        
        plt.tight_layout()
        
        return self._fig_to_base64(fig), corr_matrix
    
    def _fig_to_base64(self, fig):
        """Converte figura matplotlib para base64"""
        img = io.BytesIO()
        fig.savefig(img, format='png', bbox_inches='tight', dpi=150)
        img.seek(0)
        
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close(fig)
        
        return plot_url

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
        x_vars = None
        x_var_inputs = request.form.getlist('x_variables')
        if x_var_inputs and x_var_inputs[0]:
            x_vars = []
            for x_input in x_var_inputs:
                if x_input.strip():
                    x_values = processor.parse_brazilian_currency(x_input)
                    if len(x_values) == len(values):
                        x_vars.append(x_values)
        
        # Criar objeto de análise
        analysis = StatisticalAnalysis(values, dates, x_vars)
        
        results = {
            'data_summary': {
                'n_observations': len(values),
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
        }
        
        # Executar análise baseada no tipo selecionado
        if analysis_type == 'ols':
            model, plot = analysis.ols_regression()
            results['model_summary'] = str(model.summary())
            results['plot'] = plot
            
        elif analysis_type == 'multiple':
            model, plot = analysis.multiple_regression()
            if model:
                results['model_summary'] = str(model.summary())
                results['plot'] = plot
            else:
                return jsonify({'error': 'Variáveis X são necessárias para regressão múltipla'})
                
        elif analysis_type == 'arima':
            # Parâmetros ARIMA manuais se fornecidos
            p = request.form.get('arima_p', 1, type=int)
            d = request.form.get('arima_d', 1, type=int)
            q = request.form.get('arima_q', 1, type=int)
            auto_arima_flag = request.form.get('auto_arima', 'false') == 'true'
            
            if auto_arima_flag:
                model, plot, arima_results = analysis.arima_analysis(auto=True)
            else:
                model, plot, arima_results = analysis.arima_analysis(order=(p, d, q), auto=False)
            
            results['arima_results'] = arima_results
            results['plot'] = plot
        
        # Análise de correlação se houver variáveis X
        if x_vars:
            corr_plot, corr_matrix = analysis.correlation_analysis()
            if corr_plot:
                results['correlation_plot'] = corr_plot
                results['correlation_matrix'] = corr_matrix.to_dict()
        
        return jsonify(results)
        
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)