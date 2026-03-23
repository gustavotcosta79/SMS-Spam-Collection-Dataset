import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, validation_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

print("A preparar os dados e o Pipeline...")
df = pd.read_pickle("spam_features.pkl")
X = df.drop('target', axis=1)
y = df['target'].copy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pre_processador = ColumnTransformer(
    transformers=[
        # O teu GridSearch descobriu que ngram_range=(1,2) era o melhor, vamos usar!
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1,2)), 'clean_text'),
        ('numericas', StandardScaler(), ['tamanho', 'pontuacao', 'maiusculas', 'tem_link'])
    ]
)

pipeline_campeao = Pipeline([
    ('processamento', pre_processador),
    ('modelo', LinearSVC(class_weight='balanced', max_iter=2000, random_state=42))
])

# Os valores de C que queremos testar (de muito regularizado a pouco regularizado)
# Usamos logspace para criar valores como 0.01, 0.1, 1, 10, 100
param_range = np.logspace(-3, 2, 6)

print("A calcular a curva de Validação... (Pode demorar uns segundos)")

# A magia acontece aqui!
train_scores, test_scores = validation_curve(
    pipeline_campeao, X_train, y_train,
    param_name="modelo__C", # O parâmetro que queremos desenhar no eixo X
    param_range=param_range,
    cv=3,
    scoring="f1",
    n_jobs=-1
)

# Calcular a média dos F1-Scores (pois o CV faz 3 testes por cada C)
train_scores_mean = np.mean(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)

# DESENHAR O GRÁFICO
plt.figure(figsize=(10, 6))
plt.title("Validation Curve - SVM (Impacto da Regularização C no F1-Score)")
plt.xlabel("Valor de C (Força da Trela)")
plt.ylabel("F1-Score")
# Usamos escala logarítmica no eixo X para ficar legível
plt.semilogx(param_range, train_scores_mean, label="Performance no Treino", color="darkorange", lw=2, marker='o')
plt.semilogx(param_range, test_scores_mean, label="Performance na Validação (Mundo Real)", color="navy", lw=2, marker='s')

plt.legend(loc="best")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
plt.title("Validation Curve - Random Forest (Impacto do Max Depth no F1-Score)")
plt.xlabel("Profundidade Máxima da Árvore (max_depth)")
plt.ylabel("F1-Score")

# Usamos plot normal porque são números inteiros seguidos
plt.plot(param_range, train_scores_mean, label="Performance no Treino (Memorização)", color="darkorange", lw=2, marker='o')
plt.plot(param_range, test_scores_mean, label="Performance na Validação (Mundo Real)", color="navy", lw=2, marker='s')

plt.legend(loc="best")
plt.grid(True)
plt.tight_layout()
plt.show()

