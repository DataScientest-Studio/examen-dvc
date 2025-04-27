import pandas as pd
from sklearn.model_selection import train_test_split

# Chargement des données
df = pd.read_csv(r'./data/raw_data/raw.csv')

def preprocess(df):
    # Conversion et distribution date
    df['date'] = pd.to_datetime(df['date'])
    df['Year'] = df['date'].dt.year
    df['Month'] = df['date'].dt.month
    df['Day'] = df['date'].dt.day
    df = df.drop(['date'], axis=1)
    return df

def split_data(df):
    target = df['silica_concentrate']
    feats = df.drop(['silica_concentrate'], axis=1)
    X_train, X_test, y_train, y_test = train_test_split(feats, target, test_size=0.3, random_state=42)

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Prétraitement des données
    df = preprocess(df)

    # Division des données en ensembles d'entraînement et de test
    X_train, X_test, y_train, y_test = split_data(df)

    # Sauvegarde des données
    df.to_csv(r'./data/processed_data/processed.csv', index=False)
    X_train.to_csv(r'./data/processed_data/X_train.csv', index=False)
    X_test.to_csv(r'./data/processed_data/X_test.csv', index=False)
    y_train.to_csv(r'./data/processed_data/y_train.csv', index=False)
    y_test.to_csv(r'./data/processed_data/y_test.csv', index=False)
