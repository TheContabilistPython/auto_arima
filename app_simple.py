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
from sklearn.metrics import r2_score, mean_squared_error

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
    """Classe para análises estatísticas básicas"""
    
    def __init__(self, data, dates, x_vars=None):
        self.df = pd.DataFrame({'y': data, 'date': dates})
        self.df.set_index('date', inplace=True)
        
        if x_vars:
            for i, x_var in enumerate(x_vars):
                if len(x_var) == len(data):
                    self.df[f'x{i+1}'] = x_var
    
    def ols_regression(self):
        """Regressão OLS simples usando sklearn"""
        # Criar variável de tempo
        self.df['time'] = range(len(self.df))
        
        X = np.array(self.df['time']).reshape(-1, 1)
        y = np.array(self.df['y'])
        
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
        ax1.plot(self.df.index, y, 'o-', label='Dados Originais', markersize=6)
        ax1.plot(self.df.index, y_pred, 'r-', label='Linha de Tendência', linewidth=2)
        ax1.set_title('Regressão Linear - OLS', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Valores', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Gráfico de resíduos
        ax2.scatter(y_pred, residuals, alpha=0.6)
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax2.set_title('Gráfico de Resíduos', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Valores Ajustados', fontsize=12)
        ax2.set_ylabel('Resíduos', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Criar resumo simples
        summary = f"""Regressão Linear Simples - Resumo:
================================
R² (coeficiente de determinação): {r2:.4f}
MSE (erro quadrático médio): {mse:.4f}
RMSE (raiz do erro quadrático médio): {np.sqrt(mse):.4f}
Coeficiente angular: {model.coef_[0]:.4f}
Intercepto: {model.intercept_:.4f}

Equação: y = {model.intercept_:.4f} + {model.coef_[0]:.4f} * tempo

Interpretação:
- R² indica que {r2*100:.1f}% da variação é explicada pelo modelo
- Tendência: {'crescente' if model.coef_[0] > 0 else 'decrescente'} de {abs(model.coef_[0]):.2f} unidades por período"""
        
        return {'summary': summary, 'r2': r2, 'mse': mse}, self._fig_to_base64(fig)
    
    def multiple_regression(self):
        """Regressão múltipla usando sklearn"""
        x_cols = [col for col in self.df.columns if col.startswith('x')]
        
        if not x_cols:
            return None, None
        
        # Adicionar variável de tempo
        self.df['time'] = range(len(self.df))
        feature_cols = ['time'] + x_cols
        
        X = np.array(self.df[feature_cols])
        y = np.array(self.df['y'])
        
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
        axes[0,0].plot(self.df.index, y, 'o-', label='Original', markersize=6)
        axes[0,0].plot(self.df.index, y_pred, 'r-', label='Ajustado', linewidth=2)
        axes[0,0].set_title('Valores Originais vs Ajustados', fontweight='bold')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # Resíduos vs valores ajustados
        axes[0,1].scatter(y_pred, residuals, alpha=0.6)
        axes[0,1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0,1].set_title('Resíduos vs Valores Ajustados', fontweight='bold')
        axes[0,1].set_xlabel('Valores Ajustados')
        axes[0,1].set_ylabel('Resíduos')
        axes[0,1].grid(True, alpha=0.3)
        
        # Q-Q plot dos resíduos
        stats.probplot(residuals, dist="norm", plot=axes[1,0])
        axes[1,0].set_title('Q-Q Plot dos Resíduos', fontweight='bold')
        axes[1,0].grid(True, alpha=0.3)
        
        # Histograma dos resíduos
        axes[1,1].hist(residuals, bins=15, alpha=0.7, edgecolor='black', color='skyblue')
        axes[1,1].axvline(residuals.mean(), color='red', linestyle='--', 
                         label=f'Média: {residuals.mean():.3f}')
        axes[1,1].set_title('Histograma dos Resíduos', fontweight='bold')
        axes[1,1].set_xlabel('Resíduos')
        axes[1,1].set_ylabel('Frequência')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Criar resumo
        summary = f"""Regressão Múltipla - Resumo:
===========================
R² (coeficiente de determinação): {r2:.4f}
R² Ajustado (aproximado): {1 - (1-r2)*(len(y)-1)/(len(y)-len(feature_cols)-1):.4f}
MSE (erro quadrático médio): {mse:.4f}
RMSE (raiz do erro quadrático médio): {np.sqrt(mse):.4f}
Intercepto: {model.intercept_:.4f}

Coeficientes:"""
        
        for i, col in enumerate(feature_cols):
            summary += f"\n  {col}: {model.coef_[i]:.4f}"
        
        summary += f"""

Interpretação:
- R² indica que {r2*100:.1f}% da variação é explicada pelo modelo
- Número de variáveis: {len(feature_cols)}
- Número de observações: {len(y)}"""
        
        return {'summary': summary, 'r2': r2, 'mse': mse}, self._fig_to_base64(fig)
    
    def arima_placeholder(self):
        """Placeholder para ARIMA - será implementado quando statsmodels estiver disponível"""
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
        
        summary = """ARIMA - Funcionalidade Limitada:
==============================
Para usar ARIMA completo, instale: pip install statsmodels pmdarima

Análise básica disponível:
- Média da série: {:.2f}
- Desvio padrão: {:.2f}
- Variação média das diferenças: {:.2f}

Sugestão: Use regressão linear ou múltipla por enquanto.""".format(
            np.mean(self.df['y']), 
            np.std(self.df['y']),
            np.std(diff_y)
        )
        
        return {'summary': summary}, self._fig_to_base64(fig)
    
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
            model_info, plot = analysis.ols_regression()
            results['model_summary'] = model_info['summary']
            results['plot'] = plot
            
        elif analysis_type == 'multiple':
            model_info, plot = analysis.multiple_regression()
            if model_info and plot:
                results['model_summary'] = model_info['summary']
                results['plot'] = plot
            else:
                return jsonify({'error': 'Variáveis X são necessárias para regressão múltipla'})
                
        elif analysis_type == 'arima':
            model_info, plot = analysis.arima_placeholder()
            results['model_summary'] = model_info['summary']
            results['plot'] = plot
        
        # Análise de correlação se houver variáveis X
        if x_vars:
            corr_result = analysis.correlation_analysis()
            if corr_result[0]:  # Se não retornou None
                results['correlation_plot'] = corr_result[0]
                results['correlation_matrix'] = corr_result[1].to_dict()
        
        return jsonify(results)
        
    except Exception as e:
        return jsonify({'error': f'Erro na análise: {str(e)}'})

if __name__ == '__main__':
    print("🚀 Iniciando servidor Flask...")
    print("📊 Site de Análise de Séries Temporais")
    print("🌐 Acesse: http://localhost:5000")
    print("\n⚠️  Para funcionalidades completas de ARIMA, instale:")
    print("   pip install statsmodels pmdarima")
    app.run(debug=True)