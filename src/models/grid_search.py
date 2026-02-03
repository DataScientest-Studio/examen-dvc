import pandas as pd
import pickle
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

DATA_PATH = "data/processed_data"
MODEL_PATH = "models"

def main():
    X_train = pd.read_csv(f"{DATA_PATH}/X_train_scaled.csv")
    y_train = pd.read_csv(f"{DATA_PATH}/y_train.csv").values.ravel()

    model = Ridge()

    param_grid = {
        "alpha": [0.01, 0.1, 1.0, 10.0]
    }

    grid = GridSearchCV(
        model,
        param_grid,
        cv=5,
        scoring="neg_mean_squared_error"
    )

    grid.fit(X_train, y_train)

    with open(f"{MODEL_PATH}/best_params.pkl", "wb") as f:
        pickle.dump(grid.best_params_, f)

if __name__ == "__main__":
    main()
