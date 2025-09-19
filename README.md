# 📊 Auto ARIMA - Análise de Séries Temporais

Uma aplicação web completa para análise de séries temporais usando modelos ARIMA, ARIMAX, SARIMA e SARIMAX com interface intuitiva em português brasileiro.

## 🚀 Funcionalidades

### 📈 Modelos Suportados
- **ARIMA**: Modelo básico para séries temporais
- **ARIMAX**: ARIMA com variáveis explicativas externas
- **SARIMA**: ARIMA com componentes sazonais
- **SARIMAX**: SARIMA com variáveis explicativas externas

### 🤖 Auto-Otimização
- **Auto-ARIMA**: Seleção automática dos melhores parâmetros
- **Comparação de Modelos**: Compare modelos com e sem variáveis exógenas
- **Seleção Automática**: Identifica o melhor modelo baseado no AIC

### 📊 Análises Avançadas
- **Métricas de Erro**: MAE, MAPE, MSE, RMSE, R²
- **Testes Estatísticos**: 
  - Normalidade (Jarque-Bera)
  - Autocorrelação (Ljung-Box)
  - Heterocedasticidade (Breusch-Pagan)
  - Linearidade (Durbin-Watson)
- **Visualizações**: Gráficos de resíduos, previsões e diagnósticos

### 🇧🇷 Formato Brasileiro
- **Entrada de Dados**: Aceita formato brasileiro (vírgula como decimal)
- **Interface**: Completamente em português
- **Validação**: Parsing inteligente de dados no formato nacional

## 🛠️ Instalação

### Pré-requisitos
- Python 3.12 (recomendado para compatibilidade com pmdarima)
- pip

### 1. Clone o repositório
```bash
git clone https://github.com/TheContabilistPython/auto_arima.git
cd auto_arima
```

### 2. Crie um ambiente virtual
```bash
# Windows
python -m venv venv_312
venv_312\Scripts\activate

# Linux/Mac
python3 -m venv venv_312
source venv_312/bin/activate
```

### 3. Instale as dependências
```bash
pip install flask statsmodels pmdarima scikit-learn pandas numpy matplotlib seaborn
```

### 4. Execute a aplicação
```bash
python app_final.py
```

### 5. Acesse no navegador
```
http://localhost:5000
```

## 📝 Como Usar

### 1. **Entrada de Dados**
- Cole seus dados no formato brasileiro (ex: 1.234,56)
- Defina a data inicial e frequência
- Adicione variáveis exógenas se necessário

### 2. **Configuração do Modelo**
- Escolha entre Auto-ARIMA ou parâmetros manuais
- Configure componentes sazonais se aplicável
- Ative variáveis exógenas se disponíveis

### 3. **Modo Comparação**
- Marque "Comparar modelos COM e SEM variáveis X"
- O sistema executará ambos os modelos
- Mostra qual modelo tem melhor performance

### 4. **Resultados**
- Visualize estatísticas do modelo
- Analise métricas de erro
- Examine testes de diagnóstico
- Veja gráficos de previsão

## 🔧 Estrutura do Projeto

```
auto_arima/
├── app_final.py              # Aplicação Flask principal
├── templates/
│   └── index.html            # Interface web
├── dados_teste.py            # Dados de exemplo para testes
├── .gitignore               # Arquivos ignorados pelo Git
└── README.md                # Este arquivo
```

## 📚 Classes Principais

### `DataProcessor`
- Processamento de dados no formato brasileiro
- Geração de séries temporais
- Validação de entrada

### `StatisticalAnalysis`
- Análises ARIMA/ARIMAX/SARIMA/SARIMAX
- Testes de estacionariedade
- Cálculo de métricas de erro
- Diagnósticos estatísticos
- Visualizações

## 🧪 Exemplo de Uso

```python
# Dados de exemplo
dados = "1.234,56\n2.345,67\n3.456,78\n..."

# Variáveis exógenas (opcional)
var_x1 = "100,00\n200,00\n300,00\n..."

# Configure através da interface web ou use programaticamente
```

## 📋 Dependências

- **Flask 3.1.2**: Framework web
- **statsmodels 0.14.5**: Modelos estatísticos
- **pmdarima 2.0.4**: Auto-ARIMA
- **scikit-learn**: Métricas de erro
- **pandas**: Manipulação de dados
- **numpy**: Computação numérica
- **matplotlib/seaborn**: Visualizações

## 🐛 Solução de Problemas

### pmdarima não funciona
- Use Python 3.12 ou inferior
- Evite Python 3.13+ (incompatibilidade atual)

### Erro de importação
- Verifique se todas as dependências estão instaladas
- Use um ambiente virtual limpo

### Dados não são reconhecidos
- Use vírgula como separador decimal
- Uma observação por linha
- Remova caracteres especiais

## 🤝 Contribuição

1. Fork o projeto
2. Crie uma branch para sua feature (`git checkout -b feature/AmazingFeature`)
3. Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. Push para a branch (`git push origin feature/AmazingFeature`)
5. Abra um Pull Request

## 📄 Licença

Este projeto está sob a licença MIT.

## 👨‍💻 Autor

TheContabilistPython - [GitHub](https://github.com/TheContabilistPython)

## 🔗 Links Úteis

- [Documentação pmdarima](https://alkaline-ml.com/pmdarima/)
- [Documentação statsmodels](https://www.statsmodels.org/)
- [Flask Documentation](https://flask.palletsprojects.com/)

---

**⭐ Se este projeto foi útil, deixe uma estrela no GitHub!**