import joblib
import pandas as pd
import matplotlib.pyplot as plt
from preprocess import load_and_preprocess
import os

def forecast():
    df = load_and_preprocess("../data/sales.csv")
    model = joblib.load("model.pkl")

    # Create future time index
    future_index = pd.DataFrame({
        "time_index": range(len(df) + 1, len(df) + 7)
    })

    predictions = model.predict(future_index)

    # Create forecast dataframe
    forecast_df = future_index.copy()
    forecast_df['sales'] = predictions
    forecast_df['type'] = "Forecast"

    # Add type column to actual data
    df['type'] = "Actual"

    # Combine both
    final_df = pd.concat([df[['time_index', 'sales', 'type']], forecast_df])

    # Create outputs folder
    os.makedirs("../outputs", exist_ok=True)

    # Save combined CSV
    final_df.to_csv("../outputs/final_sales_forecast.csv", index=False)

    # Plot
    plt.figure()
    plt.plot(df['time_index'], df['sales'], label="Actual Sales")
    plt.plot(future_index['time_index'], predictions, linestyle="--", label="Forecast")

    plt.xlabel("Time")
    plt.ylabel("Sales")
    plt.title("Sales Forecast")
    plt.legend()

    plt.savefig("../outputs/sales_forecast.png")
    print("Forecast CSV and graph saved in outputs folder!")

    plt.show()

if __name__ == "__main__":
    forecast()
