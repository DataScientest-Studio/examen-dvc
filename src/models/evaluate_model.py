import pandas as pd
import pickle
import json
from sklearn.metrics import mean_squared_error, r2_score

DATA_PATH = "data/processed_data"
MODEL_PATH = "models"
METRICS_PATH = "metrics"

def main():
    X_test = pd.read_csv(f"{DATA_PATH}/X_test_scaled.csv")
    y_test = pd.read_csv(f"{DATA_PATH}/y_test.csv").values.ravel()

    with open(f"{MODEL_PATH}/model.pkl", "rb") as f:
        model = pickle.load(f)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    pd.DataFrame({"prediction": predictions}).to_csv(f"{DATA_PATH}/predictions.csv", index=False)

    with open(f"{METRICS_PATH}/scores.json", "w") as f:
        json.dump({"mse": mse, "r2": r2}, f, indent=4)

if __name__ == "__main__":
    main()
