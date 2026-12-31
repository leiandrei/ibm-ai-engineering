import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from keras.layers import Dense, Input, GlobalAveragePooling1D
from keras.models import Model
from sklearn.preprocessing import MinMaxScaler

from utils.transformer_encoder import TransformerEncoder

DATA_SIZE = 2000
TIME_STEP = 100
EMBEDDING_DIM = 128
NUM_HEADS = 8
FF_DIMENSION = 512
N_LAYERS = 4
TRAIN_SPLIT = 0.8

def create_dataset(data: np.ndarray, time_step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    X, Y = [], []
    for i in range(len(data) - time_step):
        X.append(data[i : (i + time_step), 0])
        Y.append(data[i + time_step, 0])
    return np.array(X), np.array(Y)


def main() -> None:
    # Initialize synthetic dataset
    np.random.seed(42)
    trend = np.linspace(100, 200, DATA_SIZE)
    noise = np.random.normal(0, 2, DATA_SIZE)
    synthetic_data = trend + noise

    df = pd.DataFrame(synthetic_data, columns=["Close"])
    df.to_csv("stocks_data.csv", index=False)
    print("stocks_data.csv created and loaded")

    stocks = df[["Close"]].values

    # Chronological train/test split before scaling to avoid data leakage
    train_size = int(len(stocks) * TRAIN_SPLIT)
    train_raw = stocks[:train_size]
    test_raw = stocks[train_size - TIME_STEP :]  # Include TIME_STEP context for first test target

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    X_train, Y_train = create_dataset(train_scaled, TIME_STEP)
    X_test, Y_test = create_dataset(test_scaled, TIME_STEP)

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    print("Shape of X_train:", X_train.shape, "Y_train:", Y_train.shape)
    print("Shape of X_test:", X_test.shape, "Y_test:", Y_test.shape)

    transformer_enc = TransformerEncoder(
        N_LAYERS, EMBEDDING_DIM, NUM_HEADS, FF_DIMENSION
    )

    inputs = Input(shape=(TIME_STEP, 1))
    x = Dense(EMBEDDING_DIM)(inputs)
    enc_outputs = transformer_enc(x)  # Keras propagates training=True/False automatically
    pooled = GlobalAveragePooling1D()(enc_outputs)
    outputs = Dense(1)(pooled)

    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    model.summary()

    model.fit(
        X_train,
        Y_train,
        validation_data=(X_test, Y_test),
        epochs=20,
        batch_size=32,
    )

    train_preds = scaler.inverse_transform(model.predict(X_train))
    test_preds = scaler.inverse_transform(model.predict(X_test))

    plt.figure(figsize=(12, 5))
    plt.plot(stocks, label="True Data", alpha=0.7)
    plt.plot(
        np.arange(TIME_STEP, train_size),
        train_preds,
        label="Train Predictions",
    )
    plt.plot(
        np.arange(train_size, len(stocks)),
        test_preds,
        label="Test Predictions",
    )
    plt.axvline(train_size, color="gray", linestyle="--", label="Train/Test Split")
    plt.xlabel("Time")
    plt.ylabel("Stock Price")
    plt.legend()
    plt.title("Predictions vs True Data")
    plt.show()


if __name__ == "__main__":
    main()