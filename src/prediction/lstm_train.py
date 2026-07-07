import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import joblib


# -----------------------
# Load Dataset
# -----------------------

df = pd.read_csv("dataset/crowd_dataset.csv")

print("Dataset Loaded Successfully")
print(df.head())

# -----------------------
# Select Features
# -----------------------

features = [
    "People",
    "Density",
    "Average Speed",
    "Direction Chaos",
    "Occupancy",
    "ADCRI"
]

data = df[features]

# -----------------------
# Normalize Data
# -----------------------

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(data)
joblib.dump(scaler, "models/scaler.pkl")
print("Scaler Saved Successfully!")

print("\nScaled Data Shape:")
print(scaled_data.shape)

print("\nFirst 5 Rows:")

print(scaled_data[:5])
# -----------------------
# Create Time Sequences
# -----------------------

sequence_length = 10

X = []
y = []

for i in range(len(scaled_data) - sequence_length):

    X.append(
        scaled_data[i:i + sequence_length]
    )

    # ADCRI is the last feature (index 5)
    y.append(
        scaled_data[i + sequence_length][5]
    )

import numpy as np

X = np.array(X)
y = np.array(y)

print("\nSequence Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)
# -----------------------
# Train Test Split
# -----------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=False
)

print("\nTraining Samples:", X_train.shape)
print("Testing Samples:", X_test.shape)
# -----------------------
# Build LSTM Model
# -----------------------

model = Sequential()

model.add(
    LSTM(
        64,
        input_shape=(sequence_length, X.shape[2]),
        return_sequences=True
    )
)

model.add(Dropout(0.2))

model.add(
    LSTM(32)
)

model.add(Dropout(0.2))

model.add(
    Dense(16, activation="relu")
)

model.add(
    Dense(1)
)

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()


# -----------------------
# Train Model
# -----------------------

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=16,
    validation_data=(X_test, y_test),
    verbose=1
)

# -----------------------
# Evaluate Model
# -----------------------

loss, mae = model.evaluate(X_test, y_test)

print("\nTest Loss:", loss)
print("Test MAE:", mae)

# -----------------------
# Save Model
# -----------------------

model.save("models/lstm_model.keras")

print("\nLSTM Model Saved Successfully!")