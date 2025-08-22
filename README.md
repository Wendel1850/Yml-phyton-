import pandas as pd
import matplotlib.pyplot as plt

# Carregar um conjunto de dados
df = pd.read_csv('dados.csv')

# Visualizar os primeiros registros do conjunto de dados
print(df.head())

# Visualizar a estrutura do conjunto de dados
print(df.info())

# Visualizar estatísticas descritivas do conjunto de dados
print(df.describe())

# Plotar um gráfico de barras
plt.bar(df['categoria'], df['valor'])
plt.show()
import pandas as pd
import numpy as np

# Calcular a média de uma variável
media = df['valor'].mean()
print(media)

# Calcular a mediana de uma variável
mediana = df['valor'].median()
print(mediana)

# Calcular a correlação entre duas variáveis
correlacao = df['valor1'].corr(df['valor2'])
print(correlacao)

# Realizar uma análise de variância (ANOVA)
from scipy.stats import f_oneway
f_oneway(df['valor1'], df['valor2'])
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Dividir o conjunto de dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(df.drop('target', axis=1), df['target'], test_size=0.2, random_state=42)

# Criar um modelo de regressão linear
modelo = LinearRegression()

# Treinar o modelo
modelo.fit(X_train, y_train)

# Realizar previsões
previsoes = modelo.predict(X_test)

# Avaliar o modelo
mse = mean_squared_error(y_test, previsoes)
print(mse)
import matplotlib.pyplot as plt
import seaborn as sns

# Plotar um gráfico de dispersão
sns.scatterplot(x='valor1', y='valor2', data=df)
plt.show()

# Plotar um gráfico de barras
sns.barplot(x='categoria', y='valor', data=df)
plt.show()

# Plotar um histograma
sns.histplot(df['valor'], bins=10)
plt.show()
