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
