import pandas as pd
import pickle
from sklearn.linear_model import Ridge

DATA_PATH = "data/processed_data"
MODEL_PATH = "models"

def main():
    X_train = pd.read_csv(f"{DATA_PATH}/X_train_scaled.csv")
    y_train = pd.read_csv(f"{DATA_PATH}/y_train.csv").values.ravel()

    with open(f"{MODEL_PATH}/best_params.pkl", "rb") as f:
        best_params = pickle.load(f)

    model = Ridge(**best_params)
    model.fit(X_train, y_train)

    with open(f"{MODEL_PATH}/model.pkl", "wb") as f:
        pickle.dump(model, f)

if __name__ == "__main__":
    main()
