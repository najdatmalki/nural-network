import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Bidirectional, GRU, Dense, Input
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Downloading Gold Price Data (2016-2021)...")

df = yf.download("GC=F", start="2016-01-01", end="2021-06-30")

if len(df) == 0:
    raise ValueError("No data downloaded. Check your internet connection.")

print(f"Successfully downloaded {len(df)} days of data.")

values = df['Open'].values.reshape(-1, 1)

scaler = MinMaxScaler(feature_range=(0, 1))
data_normalized = scaler.fit_transform(values)

def create_dataset(dataset, window_size=10):
    X, Y = [], []
    for i in range(len(dataset) - window_size):
        X.append(dataset[i:(i + window_size), 0])
        Y.append(dataset[i + window_size, 0])
    return np.array(X), np.array(Y)

WINDOW_SIZE = 10
X, y = create_dataset(data_normalized, WINDOW_SIZE)

X = X.reshape(X.shape[0], X.shape[1], 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model = Sequential()
model.add(Input(shape=(WINDOW_SIZE, 1)))
model.add(Conv1D(filters=32, kernel_size=5, activation='relu', padding='same'))
model.add(Bidirectional(GRU(units=32, return_sequences=True, activation='tanh')))
model.add(GRU(units=32, return_sequences=False, activation='tanh'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1)) # Final Prediction Output


optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='mean_absolute_error')

print("Starting training (50 Epochs)...")
history = model.fit(X_train, y_train, epochs=50, batch_size=64, validation_split=0.1, verbose=1)


predictions = model.predict(X_test)

y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
pred_inv = scaler.inverse_transform(predictions)

mae = mean_absolute_error(y_test_inv, pred_inv)
mse = mean_squared_error(y_test_inv, pred_inv)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_inv, pred_inv)

print("\n" + "="*40)
print("FINAL RESULTS (Copy these to your Word Doc)")
print("="*40)
print(f"MAE      : {mae:.4f}")
print(f"RMSE     : {rmse:.4f}")
print(f"MSE      : {mse:.4f}")
print(f"R2 Score : {r2:.4f}") 
print("="*40)

plt.figure(figsize=(12, 6))
plt.plot(y_test_inv, label='Actual Price', color='blue')
plt.plot(pred_inv, label='Predicted Price', color='orange')
plt.title('Gold Price Prediction: Replication of Billah & Das (2021)')
plt.xlabel('Time (Test Set)')
plt.ylabel('Gold Price (USD)')
plt.legend()

plt.show()
