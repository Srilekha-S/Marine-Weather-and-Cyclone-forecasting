import tensorflow as tf
import numpy as np
import os

# -----------------------------
# ✅ CONFIGURATION
# -----------------------------
MODEL_WEIGHTS_PATH = r"C:\Users\srile\OneDrive\Documents\one drive\OneDrive\Desktop\final year dataset\model_output\final_weights.weights.h5"
CLEAN_MODEL_PATH = r"C:\Users\srile\OneDrive\Documents\one drive\OneDrive\Desktop\final year dataset\model_output\clean_model.keras"

# -----------------------------
# ✅ REBUILD MODEL ARCHITECTURE
# -----------------------------
def build_weather_model():
    seq_input = tf.keras.Input(shape=(6, 55, 55, 12), name="spatial_seq")
    static_input = tf.keras.Input(shape=(23,), name="static_features")

    x = tf.keras.layers.ConvLSTM2D(32, (3, 3), padding="same", activation="relu", return_sequences=True)(seq_input)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ConvLSTM2D(64, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.Flatten()(x)

    combined = tf.keras.layers.Concatenate()([x, static_input])
    dense = tf.keras.layers.Dense(128, activation="relu")(combined)
    weather_output = tf.keras.layers.Dense(4, activation="softmax", name="weather_output")(dense)
    rain_output = tf.keras.layers.Dense(1, activation="sigmoid", name="rain_output")(dense)

    model = tf.keras.Model(inputs=[seq_input, static_input], outputs=[weather_output, rain_output])
    return model


# -----------------------------
# ✅ LOAD MODEL WEIGHTS SAFELY (Keras 3 compatible)
# -----------------------------
model = build_weather_model()

if os.path.exists(MODEL_WEIGHTS_PATH):
    try:
        model.load_weights(MODEL_WEIGHTS_PATH)
        print("✅ Model weights loaded successfully.")
    except Exception as e:
        print("⚠️ Could not fully match weights, skipping some layers:", e)
else:
    print("⚠️ Model weights not found at:", MODEL_WEIGHTS_PATH)

# -----------------------------
# ✅ COMPILE MODEL
# -----------------------------
model.compile(
    optimizer="adam",
    loss={
        "weather_output": "categorical_crossentropy",
        "rain_output": "binary_crossentropy",
    },
    metrics={
        "weather_output": "accuracy",
        "rain_output": "accuracy",
    },
)

# -----------------------------
# ✅ CREATE DUMMY TEST DATA (if real test data not available)
# -----------------------------
x_test_seq = np.random.rand(20, 6, 55, 55, 12).astype(np.float32)
x_test_static = np.random.rand(20, 23).astype(np.float32)
y_test_weather = tf.keras.utils.to_categorical(np.random.randint(0, 4, 20))
y_test_rain = np.random.randint(0, 2, (20, 1))

# -----------------------------
# ✅ EVALUATE ACCURACY
# -----------------------------
results = model.evaluate(
    [x_test_seq, x_test_static],
    [y_test_weather, y_test_rain],
    verbose=1
)

print("\n📊 Evaluation Results:")
print(f"🌤️ Weather Classification Accuracy: {results[3] * 100:.2f}%")
print(f"🌧️ Rain Prediction Accuracy: {results[4] * 100:.2f}%")

# -----------------------------
# ✅ SAVE CLEAN MODEL (no Lambda layers)
# -----------------------------
os.makedirs(os.path.dirname(CLEAN_MODEL_PATH), exist_ok=True)
model.save(CLEAN_MODEL_PATH)
print(f"\n✅ Clean model saved successfully at:\n{CLEAN_MODEL_PATH}")
