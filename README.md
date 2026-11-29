# Sistema Inteligente para Análise e Classificação de Padrões em Imagens de Diagnóstico

**Classificação de tumores de mama (benigno × maligno) a partir de atributos extraídos de imagens de biópsia (PAAF)**

Projeto Final da disciplina **Modelagem de Análise e Aquisição de Padrões em IA**
Curso de Sistemas de Informação, 8º período, Centro Universitário Salesiano (UniSales), 2026/2
Professor: Alexandre Barbosa de Souza
Aluno: **Caio Nalli de Souza**

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CaioNalliSouza/projeto-final-ia/blob/main/notebooks/projeto_final.ipynb)

---

## 1. Problema

O câncer de mama é o tipo de câncer mais incidente entre as mulheres no Brasil e no mundo. Um dos exames usados
na investigação de nódulos é a **punção aspirativa por agulha fina (PAAF)**: as células coletadas são observadas
ao microscópio e a imagem é analisada. Este projeto constrói um sistema que, a partir de **30 medidas morfológicas
dos núcleos celulares extraídas dessas imagens**, classifica o tumor como **benigno (B)** ou **maligno (M)**.
A proposta é servir de **apoio à decisão** do patologista, e não substituí-lo.

## 2. Base de dados

| Item | Descrição |
|---|---|
| Nome | Breast Cancer Wisconsin (Diagnostic), WDBC |
| Origem | UCI Machine Learning Repository (Wolberg, Street & Mangasarian, 1995), distribuída no scikit-learn |
| Aquisição | `sklearn.datasets.load_breast_cancer`, salva em [`data/wdbc.csv`](data/wdbc.csv) no formato original (coluna `diagnosis` = M/B) |
| Amostras | 569 (357 benignos = 62,7%; 212 malignos = 37,3%) |
| Atributos | 30 numéricos: 10 características do núcleo (raio, textura, perímetro, área, suavidade, compacidade, concavidade, pontos côncavos, simetria, dimensão fractal) × 3 estatísticas (média, erro padrão, pior valor) |
| Valores ausentes | Nenhum |

## 3. Pipeline

```
Aquisição → EDA → Pré-processamento → Redução (PCA/LDA) → Modelagem + GridSearchCV → Avaliação → Análise de erros/ética
```

| Etapa | Técnicas |
|---|---|
| EDA | Distribuição das classes, estatísticas descritivas, densidades por classe, boxplots/outliers (regra IQR), correlação |
| Pré-processamento | `SimpleImputer` (mediana), `LabelEncoder` (B→0, M→1), `StandardScaler`, divisão treino/teste 80/20 estratificada, tudo dentro de `Pipeline` para evitar vazamento de dados |
| Redução de dimensionalidade | **PCA** (10 componentes = 95% da variância) e **LDA** (1 componente discriminante) |
| **Supervisionado (obrigatório)** | Regressão Logística, SVM, KNN e Árvore de Decisão, todos com `GridSearchCV` (CV estratificada de 5 dobras, métrica F1) |
| **Deep Learning (à escolha)** | Rede neural **MLP** (ReLU, Adam, L2, *early stopping*) com busca de arquitetura via `GridSearchCV` |
| **Não supervisionado (bônus)** | **K-Means** (escolha de *k* pelo cotovelo e pelo Silhouette) |
| Avaliação | Validação cruzada de 10 dobras, Acurácia, Precisão, Recall, F1, AUC-ROC, matriz de confusão, curvas ROC; Silhouette, Davies-Bouldin, Calinski-Harabasz, ARI para o K-Means |
| Análise de erros | Casos errados por modelo, perfil dos casos difíceis, posição na projeção LDA, ajuste do limiar de decisão |

## 4. Principais resultados (conjunto de teste: 114 amostras nunca vistas)

| Modelo | Paradigma | Acurácia | Precisão | Recall | F1 | AUC-ROC | Falsos negativos |
|---|---|---|---|---|---|---|---|
| **Regressão Logística** (C=0,1, PCA 95%) | Supervisionado | **0,982** | **1,000** | **0,952** | **0,976** | **0,998** | **2** |
| SVM (RBF, C=10) | Supervisionado | 0,974 | 1,000 | 0,929 | 0,963 | 0,993 | 3 |
| KNN (k=3, Manhattan) | Supervisionado | 0,965 | 1,000 | 0,905 | 0,950 | 0,974 | 4 |
| Árvore de Decisão (prof. 5, PCA 95%) | Supervisionado | 0,956 | 0,974 | 0,905 | 0,938 | 0,957 | 4 |
| MLP (64 neurônios) | Deep Learning | 0,921 | 0,923 | 0,857 | 0,889 | 0,985 | 6 |
| K-Means (k=2) | Não supervisionado | 0,895 | 0,917 | 0,786 | 0,846 | n/a | 9 |

Na validação cruzada de 10 dobras, a MLP empata com os melhores modelos (F1 = 0,964 ± 0,035). No teste, com a
semente 42, ela ficou abaixo; repetindo o treino com 20 sementes, o F1 médio no teste foi 0,959 ± 0,019. Ou seja,
a rede é competitiva, mas **mais instável** que os modelos clássicos nesta base pequena.

**Conclusões principais**

- O problema é **quase linearmente separável** (o LDA separa as classes com uma única dimensão). Por isso a
  **Regressão Logística**, simples e interpretável, foi o melhor modelo.
- A **padronização** é decisiva para SVM e KNN (F1 do SVM: 0,875 → 0,960).
- O **K-Means**, sem ver os rótulos, reencontra boa parte da divisão benigno/maligno (ARI = 0,62), mas erra muitos
  malignos.
- Reduzir o limiar de decisão de 0,5 para 0,3 (escolhido por validação cruzada) reduz os falsos negativos de 2 para 1,
  ao custo de 5 falsos positivos.

## 5. Estrutura do repositório

```
projeto-final-ia/
├── README.md
├── requirements.txt
├── data/
│   └── wdbc.csv                      # base adquirida (gerada pelo notebook)
├── notebooks/
│   └── projeto_final.ipynb           # notebook principal, comentado e já executado
├── figures/                          # 17 figuras geradas pelo notebook (usadas no relatório)
├── results/                          # métricas em CSV/JSON geradas pelo notebook
│   ├── metricas_teste.csv
│   ├── validacao_cruzada_10fold.csv
│   ├── gridsearch_supervisionados.csv
│   ├── impacto_preprocessamento.csv
│   ├── kmeans_metricas.csv
│   ├── efeito_limiar.csv
│   ├── casos_de_erro.csv
│   ├── mlp_sementes.csv
│   └── resumo.json
└── relatorio/
    ├── main.tex                      # relatório (pronto para o Overleaf)
    ├── referencias.bib
    ├── plainnat-pt.bst               # estilo de referências em português
    ├── figuras/
    └── relatorio_final.pdf
```

## 6. Como executar

**Opção 1: Google Colab**, sem instalar nada: clique no botão "Abrir no Colab" acima e use *Ambiente de execução →
Executar tudo*. A base é carregada pelo próprio scikit-learn, então não é preciso baixar arquivos.

**Opção 2: localmente**

```bash
git clone https://github.com/CaioNalliSouza/projeto-final-ia.git
cd projeto-final-ia
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/projeto_final.ipynb
```

Tempo total de execução: cerca de 1 minuto em um notebook comum. Todos os resultados são reprodutíveis
(`random_state = 42`).

## 7. Considerações éticas

- O sistema é uma **ferramenta de apoio**: a decisão final é sempre do médico.
- A base tem 569 casos de **uma única instituição dos EUA (início dos anos 1990)**. Isso limita a generalização
  para outras populações, outros equipamentos e outros protocolos de laboratório.
- **Falsos negativos** (malignos classificados como benignos) são o erro mais grave. Por isso o projeto analisa o
  Recall e o ajuste do limiar de decisão.
- Os dados são anonimizados (não há informação pessoal identificável). Em uso real, aplicam-se a LGPD e a
  regulamentação de software como dispositivo médico (ANVISA).

## 8. Referências principais

- Street, W. N.; Wolberg, W. H.; Mangasarian, O. L. *Nuclear feature extraction for breast tumor diagnosis*. SPIE, 1993.
- Wolberg, W. H. et al. *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository, 1995. DOI: 10.24432/C5DW2B.
- Pedregosa, F. et al. *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2011.
- Géron, A. *Mãos à Obra: Aprendizado de Máquina com Scikit-Learn, Keras & TensorFlow*. Alta Books, 2021.

Licença: MIT.
