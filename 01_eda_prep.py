import pandas as pd
import re
import string

df = pd.read_csv("spam.csv", encoding='latin - 1')

pd.set_option('display.width', None)
pd.set_option('display.max_columns', None)

print (df.head())
df = df.drop(['Unnamed: 2', "Unnamed: 3","Unnamed: 4"], axis=1)
df = df.rename(columns={'v1' : 'label', 'v2' : 'texto'})

print (df.head())

df['target'] = df['label'].map({'ham' : 0, 'spam' : 1})
print ("\n", df.head())
print ("\n", df['target'].value_counts(normalize=True) * 100)

print ("\nDuplicados: ", df.duplicated().sum())
df = df.drop_duplicates(keep='first')

df['tamanho'] = df['texto'].apply(len)
df['maiusculas'] = df['texto'].apply(lambda x: sum(1 for c in x if c.isupper()))
df['pontuacao'] = df['texto'].apply(lambda x: sum(1 for c in x if c in string.punctuation))
df['tem_link'] = df['texto'].apply(lambda x: 1 if re.search(r'http|www\.|co\.uk|\.com',x.lower()) else 0)

def limpar_sms(texto):
    texto = re.sub(r'[^A-Za-z]',' ',texto)
    return texto.lower()

df['clean_text'] = df['texto'].apply(limpar_sms)

df_final = df [['clean_text','tamanho','maiusculas','pontuacao','tem_link','target']]
df_final.to_pickle("spam_features.pkl")
print ("Dados processados e transformados num ficheiro pkl!")
