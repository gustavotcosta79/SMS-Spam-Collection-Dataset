import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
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

# MODELO BASELINE

def limpar_sms(texto):
    texto = re.sub(r'[^A-Za-z]', ' ',texto)
    return texto.lower()

df['clean_texto'] = df['texto'].apply(limpar_sms)

X = df['clean_texto'].copy()
y = df['target'].copy()

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42, stratify=y)

pipeline_baseline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english')),
    ('nb', MultinomialNB())
])

pipeline_baseline.fit(X_train,y_train)
y_pred_baseline = pipeline_baseline.predict(X_test)

print ("\nClassification report: \n", classification_report(y_test,y_pred_baseline))
print ("\nConfusion Matrix \n", confusion_matrix(y_test,y_pred_baseline))