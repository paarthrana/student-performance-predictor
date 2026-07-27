from src import preprocess
from src import train
import joblib

def main():
    data_path = "data/student_performance.csv"

    df = preprocess.load_data(data_path)

    df = preprocess.handle_missing_values(df)

    df = preprocess.encode_features(df)

    X, y = preprocess.split_features_target(df)

    X_train, X_test, y_train, y_test = train.split_data(X, y)

    model = train.train_model(X_train, y_train)
    joblib.dump(model,"models/linear_regression.pkl")
    mae, mse, r2 = train.evaluate_model(model, X_test, y_test)

    print("========== Student Performance Predictor ==========")
    print(f"MAE      : {mae:.2f}")
    print(f"MSE      : {mse:.2f}")
    print(f"R² Score : {r2:.2f}")
    print()
    print("Model saved successfully!")

if __name__ == "__main__":
    main()