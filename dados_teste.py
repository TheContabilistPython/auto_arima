# Dados de exemplo para teste das funcionalidades avançadas
# Simula vendas mensais de uma empresa (valores em formato brasileiro)

# Série de vendas mensais com tendência crescente e sazonalidade
dados_vendas = """
120.500,00
125.300,00
118.900,00
132.400,00
145.600,00
158.200,00
171.800,00
165.300,00
149.700,00
156.400,00
162.900,00
178.500,00
185.200,00
192.800,00
188.600,00
201.300,00
215.700,00
229.400,00
243.100,00
237.800,00
224.500,00
231.200,00
238.900,00
254.600,00
"""

# Variáveis exógenas (investimento em marketing e temperatura média)
investimento_marketing = """
15.200,00
16.800,00
14.500,00
18.300,00
19.700,00
21.400,00
23.100,00
20.600,00
17.900,00
19.200,00
20.800,00
22.500,00
24.100,00
25.600,00
23.900,00
26.700,00
28.400,00
30.200,00
31.800,00
29.500,00
26.200,00
28.900,00
30.600,00
32.400,00
"""

temperatura_media = """
22,5
24,3
26,8
28,1
25,7
23,2
20,9
19,4
21,6
24,0
26,5
28,9
30,2
32,1
29,8
27,4
25,6
22,1
19,8
18,5
20,7
23,9
27,2
29,6
"""

print("📊 Dados de Teste para Análise ARIMA")
print("\n🔹 Cole os dados de vendas no campo 'Valores da Série Temporal':")
print(dados_vendas.strip())

print("\n🔹 Cole o investimento em marketing na primeira variável X:")
print(investimento_marketing.strip())

print("\n🔹 Cole a temperatura média na segunda variável X:")
print(temperatura_media.strip())

print("\n📝 Instruções de teste:")
print("1. Cole os dados acima nos respectivos campos")
print("2. Defina data de início (ex: 2023-01-01)")
print("3. Selecione frequência 'Mensal'")
print("4. Marque 'Auto-ARIMA' e 'Sazonal'")
print("5. Marque 'Usar Variáveis X (ARIMAX/SARIMAX)'")
print("6. Execute a análise")
print("\n✅ Você verá:")
print("   - Comparação de modelos com/sem variáveis exógenas")
print("   - Métricas de erro detalhadas (MAPE, MAE, MSE, etc.)")
print("   - Testes estatísticos completos")
print("   - Visualizações com 9 gráficos incluindo previsão futura")