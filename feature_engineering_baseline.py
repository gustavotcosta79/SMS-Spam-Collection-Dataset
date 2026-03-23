import string

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
#from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import re


df = pd.read_csv("spam.csv", encoding='latin - 1')

pd.set_option('display.width', None)
pd.set_option('display.max_columns', None)

print ("\n", df.head())

df = df.drop (['Unnamed: 2', "Unnamed: 3", "Unnamed: 4"], axis= 1)

print ("\n", df.head())
print ("\n", df.describe())

df = df.rename(columns={'v1' : 'label', 'v2' : 'texto'})
print ("\n", df.head())

df['target'] = df['label'].map({'ham' : 0, "spam" : 1})
print ("\n", df.head())
print ("\n", df['target'].value_counts(normalize=True) * 100)

print ("\nTotal mensagens: ", df.shape[0])

duplicados = df.duplicated().sum()
print("Duplicados:", duplicados)

df = df.drop_duplicates(keep='first')
print ("Total mensagens:", df.shape[0])
print ("\n", df['target'].value_counts(normalize=True) * 100)
print ("Valores nulos: \n", df.isnull().sum())

df['tamanho'] = df['texto'].apply(len)
df['maiusculas'] = df['texto'].apply(lambda x: sum(1 for c in x if c.isupper()))
df['pontuacao'] = df['texto'].apply(lambda x: sum(1 for c in x if c in string.punctuation))
df['tem_link'] = df['texto'].apply(lambda  x: 1 if re.search(r'http|www\.|co\.uk\|.com', x.lower()) else 0)


# MODELO BASELINE

def limpar_sms(texto):
    texto = re.sub(r'[^A-Za-z]', ' ',texto)
    return texto.lower()

df['clean_texto'] = df['texto'].apply(limpar_sms)

X = df[['clean_texto','tamanho' , 'maiusculas', 'pontuacao','tem_link']].copy()
y = df['target'].copy()

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42, stratify=y)

pre_processador = ColumnTransformer (
    transformers=[
        ('texto_tfidf', TfidfVectorizer(stop_words='english'),'clean_texto'),
        ('numericas','passthrough', ['tamanho' , 'maiusculas', 'pontuacao','tem_link'])
    ]
)

pipeline_baseline = Pipeline([
    ('processamento_dados', pre_processador),
   # ('modelo', MultinomialNB())
    ('modelo',RandomForestClassifier(n_estimators=100))
])

pipeline_baseline.fit(X_train,y_train)
y_pred_baseline = pipeline_baseline.predict(X_test)

print ("\nClassification report Feature Engineering: \n", classification_report(y_test,y_pred_baseline))
print ("\nConfusion Matrix Feature Engineering \n", confusion_matrix(y_test,y_pred_baseline))