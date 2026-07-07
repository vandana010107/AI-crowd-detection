import numpy as np
from tensorflow.keras.models import load_model
import joblib

# -----------------------
# Load Model and Scaler
# -----------------------

model = load_model("models/lstm_model.keras")
scaler = joblib.load("models/scaler.pkl")

sequence_length = 10
sequence_buffer = []

# -----------------------
# Predict Risk
# -----------------------

def predict_risk(features):

    global sequence_buffer

    sequence_buffer.append(features)

    if len(sequence_buffer) < sequence_length:
        return None

    if len(sequence_buffer) > sequence_length:
        sequence_buffer.pop(0)

    sequence = np.array(sequence_buffer)

    sequence = scaler.transform(sequence)

    sequence = sequence.reshape(
        1,
        sequence_length,
        sequence.shape[1]
    )

    prediction = model.predict(sequence, verbose=0)

    return float(prediction[0][0])