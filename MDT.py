# ==============================================================================
# 0. INSTALAÇÕES E IMPORTAÇÕES
# ==============================================================================
!pip install datasets pyarrow wordcloud nltk scikit-learn seaborn matplotlib pandas numpy plotly -q

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from wordcloud import WordCloud
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from IPython.display import display
import plotly.graph_objects as go

# Configurações visuais para os gráficos do artigo
sns.set_theme(style="whitegrid")
nltk.download('vader_lexicon', quiet=True)
nltk.download('stopwords', quiet=True)

# ==============================================================================
# 1. INGESTÃO E CLASSIFICAÇÃO DOS DADOS
# ==============================================================================
print("Carregando e minerando a base nativa do DreamBank...")
try:
    from datasets import load_dataset
    ds_main = load_dataset("DREAMy-lib/DreamBank-dreams-en", split="train")
    df_main = ds_main.to_pandas()
except Exception as e:
    url = "https://huggingface.co/datasets/DREAMy-lib/DreamBank-dreams-en/resolve/main/data/train-00000-of-00001.parquet"
    df_main = pd.read_parquet(url)

series_trauma_vet = ["vietnam_vet", "vietnam_vet2", "vietnam_vet3"]
series_exclusao = ["bosnak", "edna", "blind-f", "blind-m", "chris"]
series_controle_ouro = [
    "norms-m", "norms-f", "b", "b2", "b-baseline", "david",
    "angie", "arlie", "alta", "college students",
    "midwest_teens-m", "midwest_teens-f", "bay_area_girls",
]

termos_trauma = ["abuse", "abused", "accident", "abyss", "attacked", "rape", "terror", "trauma", "ptsd", "murder", "torture", "nightmare"]
regex_trauma = "|".join(termos_trauma)

def classificar_e_mapear(row):
    serie = row["series"]
    texto = str(row["dreams"]).lower()
    if serie in series_trauma_vet:
        return "Classe 1: Trauma", "Trauma de Combate (Veterano)", 1
    elif pd.Series(texto).str.contains(regex_trauma).any() and serie not in series_exclusao:
        return "Classe 1: Trauma", "Trauma Civil (Resgatado via Regex)", 1
    elif serie in series_exclusao:
        return "Excluídos", "Ruído ou Privação Sensorial", -1
    elif serie in series_controle_ouro:
        return "Classe 0: Controle", "Controle Padrão-Ouro", 0
    else:
        return "Classe 0: Controle", "Controle Geral (Bruto)", 0

resultados = df_main.apply(classificar_e_mapear, axis=1)
df_main["superclasse"] = [r[0] for r in resultados]
df_main["subcategoria"] = [r[1] for r in resultados]
df_main["trauma_label"] = [r[2] for r in resultados]

df_limpo = df_main[df_main["trauma_label"] != -1].copy()

# ==============================================================================
# 2. BALANCEAMENTO (1:2) E GRÁFICO 1: DISTRIBUIÇÃO (PARA O ARTIGO)
# ==============================================================================
print("Balanceando os dados (Proporção 1:2) e gerando gráfico comparativo...")
df_classe_1 = df_limpo[df_limpo["trauma_label"] == 1].copy()
df_classe_0_total = df_limpo[df_limpo["trauma_label"] == 0].copy()

df_classe_0_under = df_classe_0_total[df_classe_0_total["series"].isin(series_controle_ouro)].copy()
volume_alvo = len(df_classe_1) * 2
df_classe_0_under = df_classe_0_under.sample(n=min(volume_alvo, len(df_classe_0_under)), random_state=42).copy()

df_final = pd.concat([df_classe_1, df_classe_0_under], ignore_index=True)

# Prepara dados para o gráfico de barras
dist_desbal = df_limpo['superclasse'].value_counts().reset_index()
dist_desbal['Base'] = '1. Desbalanceada (Bruta)'
dist_bal = df_final['superclasse'].value_counts().reset_index()
dist_bal['Base'] = '2. Balanceada (1:2)'
df_comparacao = pd.concat([dist_desbal, dist_bal])
df_comparacao.rename(columns={'count': 'volume'}, inplace=True)

# ---> GRÁFICO 1: BALANCEAMENTO <---
plt.figure(figsize=(10, 6))
ax = sns.barplot(data=df_comparacao, x="Base", y="volume", hue="superclasse", palette={"Classe 0: Controle": "#1f77b4", "Classe 1: Trauma": "#d62728"})
plt.title("Impacto do Undersampling na Distribuição das Classes", fontsize=14, fontweight='bold')
plt.ylabel("Volume de Relatos")
plt.xlabel("")
for p in ax.patches:
    ax.annotate(format(p.get_height(), '.0f'),
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha = 'center', va = 'center', xytext = (0, 9), textcoords = 'offset points')
plt.legend(title="")
plt.tight_layout()
plt.savefig('grafico_balanceamento.png', dpi=300) # SALVA A IMAGEM
print("-> Imagem salva: grafico_balanceamento.png")
plt.show()

# ==============================================================================
# 3. GRÁFICO 2: NUVEM DE PALAVRAS LADO A LADO (PARA O ARTIGO)
# ==============================================================================
print("\nGerando Nuvens de Palavras...")
stop_words_en = set(stopwords.words('english'))
stop_words_en.update(['dream', 'dreamt', 'one', 'like', 'got', 'went', 'said', 'back', 'could'])

texto_trauma = " ".join(df_final[df_final['trauma_label'] == 1]['dreams'].astype(str))
texto_controle = " ".join(df_final[df_final['trauma_label'] == 0]['dreams'].astype(str))

wc_trauma = WordCloud(width=800, height=400, background_color='white', stopwords=stop_words_en, colormap="Reds", max_words=80).generate(texto_trauma)
wc_controle = WordCloud(width=800, height=400, background_color='white', stopwords=stop_words_en, colormap="Blues", max_words=80).generate(texto_controle)

# ---> GRÁFICO 2: NUVENS <---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
axes[0].imshow(wc_controle, interpolation='bilinear')
axes[0].set_title("Classe 0: Controle", fontsize=16, fontweight='bold')
axes[0].axis("off")

axes[1].imshow(wc_trauma, interpolation='bilinear')
axes[1].set_title("Classe 1: Trauma", fontsize=16, fontweight='bold')
axes[1].axis("off")

plt.tight_layout()
plt.savefig('nuvem_palavras.png', dpi=300) # SALVA A IMAGEM
print("-> Imagem salva: nuvem_palavras.png")
plt.show()

# ==============================================================================
# 4. NLP E VETORIZAÇÃO
# ==============================================================================
print("\nLimpando e Vetorizando Textos...")
def limpar_texto(texto):
    texto = re.sub(r'\[.*?\]', '', str(texto).lower())
    texto = re.sub(r'[^a-z\s]', '', texto)
    return " ".join([p for p in texto.split() if p not in stop_words_en])

df_limpo['dreams_clean'] = df_limpo['dreams'].apply(limpar_texto)
df_final['dreams_clean'] = df_final['dreams'].apply(limpar_texto)

vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))

# Desbalanceado
X_desbal = vectorizer.fit_transform(df_limpo['dreams_clean'])
Xd_train, Xd_test, yd_train, yd_test = train_test_split(X_desbal, df_limpo['trauma_label'], test_size=0.2, random_state=42, stratify=df_limpo['trauma_label'])

# Balanceado
X_bal = vectorizer.fit_transform(df_final['dreams_clean'])
Xb_train, Xb_test, yb_train, yb_test = train_test_split(X_bal, df_final['trauma_label'], test_size=0.2, random_state=42, stratify=df_final['trauma_label'])

# ==============================================================================
# 5. TREINAMENTO BASE E GRÁFICO 3: MATRIZES DE CONFUSÃO (PARA O ARTIGO)
# ==============================================================================
print("\nTreinando Random Forest inicial para Matriz de Confusão...")
rf_desbal = RandomForestClassifier(random_state=42, n_estimators=100).fit(Xd_train, yd_train)
yd_pred = rf_desbal.predict(Xd_test)

rf_bal = RandomForestClassifier(random_state=42, n_estimators=100).fit(Xb_train, yb_train)
yb_pred = rf_bal.predict(Xb_test)

# ---> NOVO: Geração dos dicionários de relatórios para evitar NameError <---
relatorio_desbal = classification_report(yd_test, yd_pred, output_dict=True)
relatorio_bal = classification_report(yb_test, yb_pred, output_dict=True)

cm_desbal = confusion_matrix(yd_test, yd_pred)
cm_bal = confusion_matrix(yb_test, yb_pred)

# ---> GRÁFICO 3: MATRIZ DE CONFUSÃO <---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.heatmap(cm_desbal, annot=True, fmt='d', cmap='Reds', ax=axes[0], cbar=False, xticklabels=["Controle", "Trauma"], yticklabels=["Controle", "Trauma"], annot_kws={"size": 14})
axes[0].set_title("Treino Desbalanceado\n(Alto número de Falsos Negativos)", fontweight='bold')
axes[0].set_ylabel('Rótulo Real')
axes[0].set_xlabel('Previsão do Modelo')

sns.heatmap(cm_bal, annot=True, fmt='d', cmap='Blues', ax=axes[1], cbar=False, xticklabels=["Controle", "Trauma"], yticklabels=["Controle", "Trauma"], annot_kws={"size": 14})
axes[1].set_title("Treino Balanceado 1:2\n(Mitigação do Paradoxo da Acurácia)", fontweight='bold')
axes[1].set_ylabel('Rótulo Real')
axes[1].set_xlabel('Previsão do Modelo')

plt.tight_layout()
plt.savefig('matriz_confusao.png', dpi=300) # SALVA A IMAGEM
print("-> Imagem salva: matriz_confusao.png")
plt.show()

# ==============================================================================
# 6. MODELAGEM AVANÇADA (RF TUNED, SVM, GB)
# ==============================================================================
print("\nIniciando Modelagem Avançada na base balanceada...")

print("1/3 Otimizando Random Forest (GridSearchCV)...")
param_grid_rf = {'n_estimators': [100], 'max_depth': [None, 20]} # Reduzido para rodar rápido
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid_rf, cv=3, scoring='f1', n_jobs=-1)
rf_grid.fit(Xb_train, yb_train)
yb_pred_rf_tuned = rf_grid.predict(Xb_test)

print("2/3 Treinando SVM (Kernel Linear)...")
svm_clf = SVC(kernel='linear', C=1.0, random_state=42).fit(Xb_train, yb_train)
yb_pred_svm = svm_clf.predict(Xb_test)

print("3/3 Treinando Gradient Boosting...")
gb_clf = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42).fit(Xb_train, yb_train)
yb_pred_gb = gb_clf.fit(Xb_train, yb_train).predict(Xb_test)

# Coletando relatórios de classificação estruturados como dicionários
relatorio_rf_tuned = classification_report(yb_test, yb_pred_rf_tuned, output_dict=True)
relatorio_svm = classification_report(yb_test, yb_pred_svm, output_dict=True)
relatorio_gb = classification_report(yb_test, yb_pred_gb, output_dict=True)

# Coletando métricas focadas especificamente na classe TRAUMA (mapeada internamente pelo rótulo numérico 1)
rep_rf = relatorio_rf_tuned['1']
rep_svm = relatorio_svm['1']
rep_gb = relatorio_gb['1']

# ==============================================================================
# 7. GRÁFICO 4: COMPARAÇÃO DOS MODELOS FINAIS (PARA O ARTIGO)
# ==============================================================================
print("\nGerando Gráfico Comparativo dos Modelos Avançados...")
df_metrics = pd.DataFrame({
    'Modelo': ['Random Forest (Tuned)', 'Random Forest (Tuned)', 'Random Forest (Tuned)',
               'SVM (Linear)', 'SVM (Linear)', 'SVM (Linear)',
               'Gradient Boosting', 'Gradient Boosting', 'Gradient Boosting'],
    'Métrica': ['Precision', 'Recall', 'F1-Score', 'Precision', 'Recall', 'F1-Score', 'Precision', 'Recall', 'F1-Score'],
    'Pontuação': [rep_rf['precision'], rep_rf['recall'], rep_rf['f1-score'],
                  rep_svm['precision'], rep_svm['recall'], rep_svm['f1-score'],
                  rep_gb['precision'], rep_gb['recall'], rep_gb['f1-score']]
})

# ---> GRÁFICO 4: COMPARAÇÃO DE MODELOS <---
plt.figure(figsize=(10, 6))
ax = sns.barplot(data=df_metrics, x='Modelo', y='Pontuação', hue='Métrica', palette='viridis')
plt.title("Comparação de Desempenho na Detecção de Trauma (Classe 1)", fontsize=14, fontweight='bold')
plt.ylim(0.5, 1.05) # Ajusta o eixo Y para dar zoom nas diferenças

# Adiciona os números em cima das barras
for p in ax.patches:
    ax.annotate(format(p.get_height(), '.2f'),
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha = 'center', va = 'center', xytext = (0, 8), textcoords = 'offset points', fontsize=10)

plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('comparativo_modelos.png', dpi=300) # SALVA A IMAGEM
print("-> Imagem salva: comparativo_modelos.png")
plt.show()

print("\n SUCESSO! Todos os modelos rodaram e todas as imagens (4) foram salvas no formato .png com 300 DPI.")
print("Verifique a aba 'Arquivos' (ícone de pasta à esquerda no Colab) para baixar as imagens e colocar no LaTeX.")

# ==============================================================================
# 11. VALIDAÇÃO E FECHAMENTO: ANÁLISE CLÍNICA E RELATÓRIO FINAL
# ==============================================================================
print("\nConsolidando métricas clínicas da Classe 1 (Trauma) para todos os modelos...")

# A chave usada internamente pelo dicionário do classification_report é a string do rótulo numérico ('1')
chave_trauma = '1'

# Construindo um DataFrame focado na capacidade de detectar Trauma (Classe 1)
metricas_finais = {
    "Modelo": [
        "1. RF (Base Desbalanceada)",
        "2. RF (Base Balanceada 1:2)",
        "3. RF Tuned (GridSearchCV)",
        "4. SVM (Kernel Linear)",
        "5. Gradient Boosting"
    ],
    "Recall (Detectar Trauma)": [
        relatorio_desbal[chave_trauma]['recall'],
        relatorio_bal[chave_trauma]['recall'],
        relatorio_rf_tuned[chave_trauma]['recall'],
        relatorio_svm[chave_trauma]['recall'],
        relatorio_gb[chave_trauma]['recall']
    ],
    "F1-Score (Equilíbrio Geral)": [
        relatorio_desbal[chave_trauma]['f1-score'],
        relatorio_bal[chave_trauma]['f1-score'],
        relatorio_rf_tuned[chave_trauma]['f1-score'],
        relatorio_svm[chave_trauma]['f1-score'],
        relatorio_gb[chave_trauma]['f1-score']
    ]
}

df_metricas = pd.DataFrame(metricas_finais)

# --- Gráfico Comparativo Final (Plotly) ---
fig_final = go.Figure()

fig_final.add_trace(go.Bar(
    x=df_metricas["Modelo"],
    y=df_metricas["Recall (Detectar Trauma)"],
    name="Recall (Evita Falsos Negativos)",
    marker_color="#d62728", # Vermelho para alerta clínico
    text=df_metricas["Recall (Detectar Trauma)"].round(3),
    textposition='auto'
))

fig_final.add_trace(go.Bar(
    x=df_metricas["Modelo"],
    y=df_metricas["F1-Score (Equilíbrio Geral)"],
    name="F1-Score (Precisão x Recall)",
    marker_color="#1f77b4", # Azul padrão
    text=df_metricas["F1-Score (Equilíbrio Geral)"].round(3),
    textposition='auto'
))

fig_final.update_layout(
    title="Validação Final: Comparativo de Performance na Detecção de Traumas",
    xaxis_title="Modelos Treinados",
    yaxis_title="Score (0.0 a 1.0)",
    barmode='group',
    height=550,
    width=1000,
    legend_title="Métrica Clínica Mapeada:",
    template="plotly_white"
)

fig_final.show()
