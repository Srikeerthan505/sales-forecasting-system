from sklearn.linear_model import LinearRegression
from preprocess import load_and_preprocess
import joblib

def train_model():
    df = load_and_preprocess("../data/sales.csv")

    X = df[['time_index']]
    y = df['sales']

    model = LinearRegression()
    model.fit(X, y)

    joblib.dump(model, "model.pkl")
    print("Model trained and saved!")

if __name__ == "__main__":
    train_model()
