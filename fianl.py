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

# ==========================================
# 1. LOAD REAL DATASET
# ==========================================
print("Downloading Gold Price Data (2016-2021)...")

# Download Gold Futures (GC=F) to match the paper's timeframe
# [cite_start]Paper Data: Jan 1, 2016 to June 30, 2021 [cite: 61]
df = yf.download("GC=F", start="2016-01-01", end="2021-06-30")

if len(df) == 0:
    raise ValueError("No data downloaded. Check your internet connection.")

print(f"Successfully downloaded {len(df)} days of data.")

# [cite_start]Use the 'Open' price as specified in the paper [cite: 61]
values = df['Open'].values.reshape(-1, 1)

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================
# [cite_start]Normalize data to range [0, 1] [cite: 63]
scaler = MinMaxScaler(feature_range=(0, 1))
data_normalized = scaler.fit_transform(values)

# [cite_start]Create Sliding Windows (Window Size = 10) [cite: 132]
def create_dataset(dataset, window_size=10):
    X, Y = [], []
    for i in range(len(dataset) - window_size):
        X.append(dataset[i:(i + window_size), 0])
        Y.append(dataset[i + window_size, 0])
    return np.array(X), np.array(Y)

WINDOW_SIZE = 10
X, y = create_dataset(data_normalized, WINDOW_SIZE)

# Reshape input for CNN [samples, time steps, features]
X = X.reshape(X.shape[0], X.shape[1], 1)

# Split Data into Train and Test (80% Train, 20% Test)
# Note: The paper used Train/Validation/Test, but for a simple replication 
# a Train/Test split is sufficient for the "My Results" section.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# ==========================================
# 3. MODEL ARCHITECTURE (Fig. 2 in Paper)
# ==========================================
model = Sequential()

# Input Layer
model.add(Input(shape=(WINDOW_SIZE, 1)))

# [cite_start]1D CNN Layer: 32 filters, kernel size 5, ReLU [cite: 132]
model.add(Conv1D(filters=32, kernel_size=5, activation='relu', padding='same'))

# [cite_start]Bi-GRU Layer: 32 units, return sequences for next layer [cite: 106]
model.add(Bidirectional(GRU(units=32, return_sequences=True, activation='tanh')))

# [cite_start]GRU Layer: 32 units [cite: 106]
model.add(GRU(units=32, return_sequences=False, activation='tanh'))

# [cite_start]Dense Layers [cite: 106]
model.add(Dense(32, activation='relu'))
model.add(Dense(1)) # Final Prediction Output

# ==========================================
# 4. TRAIN THE MODEL
# ==========================================
# [cite_start]Optimizer: Adam, Learning Rate: 0.001 [cite: 132]
optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='mean_absolute_error')

print("Starting training (50 Epochs)...")
history = model.fit(X_train, y_train, epochs=50, batch_size=64, validation_split=0.1, verbose=1)

# ==========================================
# 5. EVALUATION & RESULTS
# ==========================================
# Predict on Test Data
predictions = model.predict(X_test)

# Inverse Transform to get actual Dollar prices
y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
pred_inv = scaler.inverse_transform(predictions)

# Calculate Metrics
mae = mean_absolute_error(y_test_inv, pred_inv)
mse = mean_squared_error(y_test_inv, pred_inv)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_inv, pred_inv)

# Print Results for your Word Document Table
print("\n" + "="*40)
print("FINAL RESULTS (Copy these to your Word Doc)")
print("="*40)
print(f"MAE      : {mae:.4f}")
print(f"RMSE     : {rmse:.4f}")
print(f"MSE      : {mse:.4f}")
print(f"R2 Score : {r2:.4f}") # Multiply by 100 for percentage
print("="*40)

# ==========================================
# 6. PLOTTING
# ==========================================
plt.figure(figsize=(12, 6))
plt.plot(y_test_inv, label='Actual Price', color='blue')
plt.plot(pred_inv, label='Predicted Price', color='orange')
plt.title('Gold Price Prediction: Replication of Billah & Das (2021)')
plt.xlabel('Time (Test Set)')
plt.ylabel('Gold Price (USD)')
plt.legend()
plt.show()