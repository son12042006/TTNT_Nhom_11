from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "housing_dataset.csv"
MODEL_PATH = BASE_DIR / "house_price_models.pkl"

FEATURES = [
    "Area", "Floors", "Bedrooms", "Distance_Center_km", "Road_Width_m",
    "School_Score", "House_Age", "Elevator", "Legal_Document",
    "TotalArea_Est", "CenterProximity", "Area_x_Road"
]
RAW_FEATURES = [
    "Area", "Floors", "Bedrooms", "Distance_Center_km", "Road_Width_m",
    "School_Score", "House_Age", "Elevator", "Legal_Document"
]

def add_features(data):
    x = data.copy()
    x["TotalArea_Est"] = x["Area"] * x["Floors"]
    x["CenterProximity"] = 1 / (x["Distance_Center_km"] + 1)
    x["Area_x_Road"] = x["Area"] * x["Road_Width_m"]
    return x[FEATURES]

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    X = add_features(df[RAW_FEATURES])
    y = df["Price_Billion"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.001, max_iter=10000),
        "Random Forest": RandomForestRegressor(
            n_estimators=180, max_depth=14, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.05, max_depth=3,
            random_state=42
        )
    }

    trained, metrics = {}, {}
    for name, estimator in models.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator)
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        metrics[name] = {
            "MAE": float(mean_absolute_error(y_test, pred)),
            "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y_test, pred))
        }
        trained[name] = pipe
        print(f"{name}: RMSE={np.sqrt(mse):.3f}, R2={r2_score(y_test, pred):.3f}")

    artifacts = {
        "models": trained,
        "metrics": metrics,
        "features": FEATURES,
        "raw_features": RAW_FEATURES,
        "target": "Price_Billion"
    }
    dump(artifacts, MODEL_PATH)
    print(f"\nĐã lưu mô hình: {MODEL_PATH}")

if __name__ == "__main__":
    main()
