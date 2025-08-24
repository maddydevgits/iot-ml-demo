import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import pickle

# Load and preprocess data
dataset = pd.read_csv('data-kits-cse.csv')

# X: temperature values; y: class ids (0=off, 1=on)
X = dataset['Temp'].values.astype(np.float32)
y = dataset['Result'].values

# Remove any rows with NaN values
valid_mask = ~(np.isnan(X) | pd.isna(y))
X = X[valid_mask]
y = y[valid_mask]

# Convert string labels to numeric class IDs
y = np.array([1 if label == 'on' else 0 for label in y], dtype=np.int32)

# Reshape X to (n_samples, 1) for single feature
X = X.reshape(-1, 1)

print(f"Data shape: X={X.shape}, y={y.shape}")
print(f"Temperature range: {X.min():.1f}°C to {X.max():.1f}°C")
print(f"Class distribution: {np.bincount(y)}")

# Scale the features (important for KNN)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train KNN classifier
knn = KNeighborsClassifier(n_neighbors=5, weights='uniform')
knn.fit(X_scaled, y)

# Test the model
train_accuracy = knn.score(X_scaled, y)
print(f"\nKNN Training Accuracy: {train_accuracy:.3f}")

# Test with some sample temperatures
test_temps = np.array([[10], [20], [30], [40]])
test_temps_scaled = scaler.transform(test_temps)
predictions = knn.predict(test_temps_scaled)
probabilities = knn.predict_proba(test_temps_scaled)

print(f"\nSample Predictions:")
for i, temp in enumerate(test_temps):
    pred = "ON" if predictions[i] == 1 else "OFF"
    prob_on = probabilities[i][1]
    prob_off = probabilities[i][0]
    print(f"{temp[0]:2.0f}°C → {pred:3} | P(ON): {prob_on:.3f} | P(OFF): {prob_off:.3f}")

# Save the model and scaler for ESP32 deployment
model_data = {
    'knn': knn,
    'scaler': scaler,
    'X_train': X_scaled,
    'y_train': y,
    'feature_names': ['temperature'],
    'class_names': ['OFF', 'ON']
}

# Save as pickle (for Python deployment)
with open('knn_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

# Save model parameters for ESP32 C++ implementation
print(f"\n📊 Model Parameters for ESP32:")
print(f"Number of neighbors (k): {knn.n_neighbors}")
print(f"Training samples: {len(X_scaled)}")
print(f"Feature dimension: {X_scaled.shape[1]}")

# Save training data for ESP32
np.save('X_train.npy', X_scaled)
np.save('y_train.npy', y)

# Save scaler parameters
scaler_params = {
    'mean': scaler.mean_,
    'scale': scaler.scale_
}
np.save('scaler_params.npy', scaler_params)

print(f"\n💾 Files saved:")
print(f"- knn_model.pkl (Python model)")
print(f"- X_train.npy (Training features)")
print(f"- y_train.npy (Training labels)")
print(f"- scaler_params.npy (Scaler parameters)")

# Create a simple C++ header file for ESP32
cpp_header = f"""
#ifndef KNN_MODEL_H
#define KNN_MODEL_H

#include <Arduino.h>

// KNN Model Parameters
#define KNN_K {knn.n_neighbors}
#define TRAIN_SAMPLES {len(X_scaled)}
#define FEATURE_DIM {X_scaled.shape[1]}

// Scaler parameters
const float SCALER_MEAN[] = {{{', '.join(map(str, scaler.mean_))}}};
const float SCALER_SCALE[] = {{{', '.join(map(str, scaler.scale_))}}};

// Training data (you can load this from SPIFFS or PROGMEM)
// X_train and y_train arrays would go here

class KNNClassifier {{
public:
    int predict(float temperature);
    float predict_proba(float temperature, int class_id);
    
private:
    float euclidean_distance(float x1, float x2);
    void find_k_nearest(float* distances, int* indices, float query);
}};

#endif
"""

with open('knn_model.h', 'w') as f:
    f.write(cpp_header)

print(f"- knn_model.h (ESP32 C++ header)")

print(f"\n🚀 KNN Model ready for ESP32 deployment!")
print(f"Model size: {len(X_scaled) * X_scaled.shape[1] * 4} bytes (float32)")
print(f"Memory efficient: No neural network weights, just training data")
