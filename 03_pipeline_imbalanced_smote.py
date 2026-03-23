import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

df = pd.read_pickle("spam_features.pkl")
pd.set_option('display.width', None)
pd.set_option('display.max_columns', None)

X = df.drop('target', axis = 1)
y = df['target'].copy()

X_train, X_test, y_train, y_test = train_test_split (X,y,test_size=0.2,random_state=42,stratify=y)

pre_processador = ColumnTransformer(
    transformers=[
        ('tfidf', TfidfVectorizer(stop_words='english'), 'clean_text'),
        ('numericos', StandardScaler(), ['tamanho', 'maiusculas', 'pontuacao','tem_link'])
    ]
)

pipeline_smote = ImbPipeline([
    ('processamento',pre_processador),
    ('smote', SMOTE(random_state=42)),
    ('modelo', RandomForestClassifier(random_state=42))
])

param_grid = [
    {
        'modelo' : [RandomForestClassifier (random_state=42)],
        'modelo__n_estimators': [50,100,200,300],
        'modelo__max_depth': [None,10,20,30],
        'modelo__class_weight' : [None,'balanced']
    },
    {
        'modelo': [LogisticRegression(random_state=42)],
        'modelo__C': [0.1, 1.0,5.0],
        'modelo__class_weight': [None,'balanced'],
        'modelo__max_iter' : [1000,1500],
        'processamento__tfidf__ngram_range': [(1,1), (1,2), (2,2)]
    }
]

grid_search = GridSearchCV(
    pipeline_smote,
    param_grid,
    cv=3,
    scoring='f1',
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X_train,y_train)
print (f"\nMelhores parâmetros: {grid_search.best_params_}")
best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

print ("\nClassification Report: \n",classification_report(y_test,y_pred))
print("\nMatriz confusão:\n", confusion_matrix(y_test,y_pred))
