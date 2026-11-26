import time
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def executar_experimento():
    # 1. Carregamento dos dados (30 atributos numéricos)
    dados = load_breast_cancer()
    X = pd.DataFrame(dados.data, columns=dados.feature_names)
    y = dados.target

    # 2. Separação Treino (75%) e Teste (25%) antes de qualquer transformação
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # 3. Padronização (média 0, desvio padrão 1) ajustada apenas no treino
    scaler = StandardScaler()
    X_treino_pad = scaler.fit_transform(X_treino)
    X_teste_pad = scaler.transform(X_teste)

    # 4. Cenários de teste: Original vs diferentes retenções de variância/componentes
    cenarios = [
        ("Original (30 dims)", None),
        ("PCA (99% variância)", 0.99),
        ("PCA (95% variância)", 0.95),
        ("PCA (90% variância)", 0.90),
        ("PCA (80% variância)", 0.80),
        ("PCA (2 componentes)", 2),
        ("PCA (1 componente)", 1),
    ]

    resultados = []
    tempo_base = None

    for nome, param in cenarios:
        if param is None:
            X_tr_atual = X_treino_pad
            X_te_atual = X_teste_pad
            n_componentes = X.shape[1]
            variancia_retida = 100.0
        else:
            pca = PCA(n_components=param, random_state=42)
            X_tr_atual = pca.fit_transform(X_treino_pad)
            X_te_atual = pca.transform(X_teste_pad)
            n_componentes = pca.n_components_
            variancia_retida = np.sum(pca.explained_variance_ratio_) * 100

        # Treinamento e medição de tempo do classificador SVM
        modelo = SVC(kernel="rbf", C=1.0, probability=True, random_state=42)
        inicio = time.perf_counter()
        modelo.fit(X_tr_atual, y_treino)
        tempo_treino_ms = (time.perf_counter() - inicio) * 1000

        if tempo_base is None:
            tempo_base = tempo_treino_ms

        tempo_relativo = (tempo_treino_ms / tempo_base) * 100

        # Predições e métricas de avaliação
        y_pred = modelo.predict(X_te_atual)
        y_prob = modelo.predict_proba(X_te_atual)[:, 1]

        resultados.append(
            {
                "Cenário": nome,
                "Dimensões": n_componentes,
                "Variância (%)": round(variancia_retida, 1),
                "Acurácia (%)": round(accuracy_score(y_teste, y_pred) * 100, 1),
                "Precisão (%)": round(precision_score(y_teste, y_pred) * 100, 1),
                "Recall (%)": round(recall_score(y_teste, y_pred) * 100, 1),
                "F1-Score (%)": round(f1_score(y_teste, y_pred) * 100, 1),
                "ROC-AUC": round(roc_auc_score(y_teste, y_prob), 4),
                "Tempo Relativo (%)": round(tempo_relativo, 1),
            }
        )

    df_resultados = pd.DataFrame(resultados)
    print("\n=== COMPARATIVO DE DESEMPENHO: PCA x MÉTRICAS DE AVALIAÇÃO ===\n")
    print(df_resultados.to_string(index=False))

    # 5. Análise dos pesos (loadings) de PC1 e PC2
    pca_completo = PCA(random_state=42).fit(X_treino_pad)
    pesos = pd.DataFrame(
        pca_completo.components_[:2].T,
        columns=["PC1", "PC2"],
        index=dados.feature_names,
    )
    print("\n=== TOP 5 ATRIBUTOS COM MAIOR PESO EM PC1 ===")
    print(pesos["PC1"].abs().sort_values(ascending=False).head(5))

    # 6. Geração e exibição dos gráficos comparativos
    gerar_graficos(df_resultados, pca_completo, X_teste_pad, y_teste)


def gerar_graficos(df, pca_completo, X_teste_pad, y_teste):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    fig.patch.set_facecolor("#0B0F14")

    cor_jade = "#10B981"
    cor_roxo = "#8B5CF6"
    cor_ciano = "#06B6D4"

    # Gráfico 1: Variância Acumulada
    var_acumulada = np.cumsum(pca_completo.explained_variance_ratio_) * 100
    componentes = np.arange(1, len(var_acumulada) + 1)
    axes[0].plot(componentes, var_acumulada, color=cor_jade, linewidth=2.5)
    axes[0].axhline(95, color=cor_roxo, linestyle="--", label="Limite 95% Variância")
    axes[0].set_title("Variância Explicada Acumulada", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Número de Componentes")
    axes[0].set_ylabel("Variância Retida (%)")
    axes[0].grid(alpha=0.2)
    axes[0].legend()

    # Gráfico 2: Trade-off Acurácia vs F1-Score
    eixo_x = df["Cenário"].str.replace("PCA ", "").str.replace("Original ", "Orig. ")
    axes[1].plot(
        eixo_x,
        df["Acurácia (%)"],
        marker="o",
        color=cor_jade,
        linewidth=2.5,
        label="Acurácia (%)",
    )
    axes[1].plot(
        eixo_x,
        df["F1-Score (%)"],
        marker="s",
        color=cor_ciano,
        linestyle="--",
        label="F1-Score (%)",
    )
    axes[1].set_title("Impacto nas Métricas de Classificação", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Pontuação (%)")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].set_ylim(85, 100)
    axes[1].grid(alpha=0.2)
    axes[1].legend()

    # Gráfico 3: Projeção 2D (PC1 x PC2)
    X_2d = pca_completo.transform(X_teste_pad)[:, :2]
    for classe, label, cor in [(0, "Maligno", cor_roxo), (1, "Benigno", cor_jade)]:
        idx = y_teste == classe
        axes[2].scatter(
            X_2d[idx, 0],
            X_2d[idx, 1],
            c=cor,
            label=label,
            alpha=0.85,
            edgecolors="none",
            s=45,
        )
    axes[2].set_title("Projeção em 2 Dimensões (PC1 x PC2)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel(f"PC1 ({pca_completo.explained_variance_ratio_[0]*100:.1f}% var.)")
    axes[2].set_ylabel(f"PC2 ({pca_completo.explained_variance_ratio_[1]*100:.1f}% var.)")
    axes[2].grid(alpha=0.2)
    axes[2].legend()

    plt.tight_layout()
    nome_arquivo = "comparativo_pca_metricas.png"
    plt.savefig(nome_arquivo, dpi=300, facecolor="#0B0F14")
    print(f"\nGráfico salvo na pasta do projeto: {nome_arquivo}")

    # Abre a janela do gráfico na tela se estiver em ambiente interativo/desktop
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    executar_experimento()