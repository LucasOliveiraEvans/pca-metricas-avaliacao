# Redução de Dimensionalidade com PCA e seus Impactos em Métricas de Avaliação

## Descrição do Projeto
Este projeto investiga como a **Análise de Componentes Principais (PCA)** impacta o desempenho, tempo de treinamento e a interpretabilidade de aprendizado de máquina. 

Comparamos o comportamento de um classificador **SVM** utilizando uma base de dados com 30 atributos e diferentes cenários de redução de dimensionalidade com PCA, avaliando as variações nas métricas.

---

## Tecnologias Utilizadas
* **Linguagem:** Python
* **Manipulação de Dados:** `numpy`, `pandas`
* **Aprendizado de Máquina e Pré-processamento:** `scikit-learn`
* **Visualização Gráfica:** `matplotlib`

---

## Metodologia
1. **Base de Dados:** dataset *(Diagnostic)*
 (`load_breast_cancer`), com 569 amostras e 30 atributos divididos em duas classes.
2. **Data Leakage:** Os dados foram separados  em **75% para treino** e **25% para teste** antes de aplicar qualquer transformação.
3. **Padronização:** `StandardScaler` ajustado sobre o conjunto de treino para evitar que variáveis com escalas maiores dominem os componentes principais.
4. **Cenários Experimentais:** Foram 7 cenários utilizando o `SVC(kernel='rbf', C=1.0)`:
   * Base original 30 dimensões;
   * Retenção de 99%, 95%, 90% e 80% da variância;
   * Projeções reduzidas a **2 componentes (`PC1` e `PC2`)** e **1 componente (`PC1`)**.
5. **Métricas Avaliadas:** Acurácia, Precisão, Recall, F1-Score, ROC-AUC e Tempo Relativo de Treinamento.

---

## Resultados

### Tabela Comparativa de Desempenho

| Cenário | Dimensões | Variância Retida (%) | Acurácia (%) | Precisão (%) | Recall (%) | F1-Score (%) | ROC-AUC | Tempo Relativo (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original (30 dims)** | 30 | 100.0 | 97.9 | 98.9 | 97.8 | 98.3 | 0.9969 | 100.0 |
| **PCA (99% variância)** | 17 | 99.1 | 97.9 | 98.9 | 97.8 | 98.3 | 0.9971 | 76.5 |
| **PCA (95% variância)** | 10 | 95.4 | 97.2 | 97.8 | 97.8 | 97.8 | 0.9966 | 66.5 |
| **PCA (90% variância)** | 7 | 91.4 | 95.8 | 96.7 | 96.7 | 96.7 | 0.9954 | 78.7 |
| **PCA (80% variância)** | 5 | 85.2 | 95.8 | 96.7 | 96.7 | 96.7 | 0.9952 | 340.1 |
| **PCA (2 componentes)** | 2 | 63.4 | 95.1 | 94.6 | 97.8 | 96.2 | 0.9889 | 47.7 |
| **PCA (1 componente)** | 1 | 43.9 | 91.6 | 92.4 | 94.4 | 93.4 | 0.9761 | 54.2 |

### Gráfico Comparativo
![Comparativo PCA e Métricas](comparativo_pca_metricas.png)

### Síntese das Análises
* **Equilíbrio entre compressão e desempenho:** Com **10 componentes**, o modelo manteve **97,2% de acurácia** e **97,8% de F1-Score**, reduzindo o tempo de treinamento para **66,5%**.
* **Atributos mais relevantes em `PC1`:** As variáveis com maior peso na formação do primeiro componente principal foram `mean concave points`, `mean concavity`, `worst concave points`, `mean compactness` e `worst perimeter`.
* **Compressão extrema (1 a 2 componentes):** A projeção em 2 componentes (`PC1` + `PC2` = 63,4% da variância) permite visualizar a separação entre as classes, mas comprimir os dados em apenas 1 componente reduz a informação e derruba a acurácia para **91,6%**.

---

## Como Executar o Código

1. Instale as dependências:
   ```bash
   pip install -r requirements.txt

2. apos isso, ***crie um terminal e escreva**: python experimento_pca_metricas.py

ou

2. clique com o botão direito no arquvivo experimento_pca_metricas.py e selecione Run code
