import pandas as pd


metrics = {
    "ARIMA": {
        "MAPE": 23.51,
        "RMSE": 390259883.70
    },
    "Prophet": {
        "MAPE": 19.39,
        "RMSE": 179685006.61
    },
    "XGBoost": {
        "MAPE": 7.49,
        "RMSE": 77894446.79
    },
    "LSTM": {
        "MAPE": 5.30,
        "RMSE": 48944260.56
    }
}


def compute_score(mape, rmse):
    stability_penalty = 1 if rmse < 100_000_000 else 1.3
    return ((0.6 * mape) + (0.4 * (rmse / 1e8))) * stability_penalty

scores = {}

for model, values in metrics.items():
    score = compute_score(values["MAPE"], values["RMSE"])
    scores[model] = score


best_model = min(scores, key=scores.get)


print("\nMODEL SELECTION")

for model in metrics:
    print(
        f"{model} -> "
        f"MAPE: {metrics[model]['MAPE']:.2f}, "
        f"RMSE: {metrics[model]['RMSE']:.2f}, "
        f"Score: {scores[model]:.4f}"
    )

print("\nBEST MODEL:", best_model)


with open("models/best_model.txt", "w") as f:
    f.write(best_model)

print("\nBest model saved successfully!")