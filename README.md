# KNN Temperature Classifier for ESP32

This project demonstrates how to train a K-Nearest Neighbors (KNN) classifier for temperature-based ON/OFF classification and deploy it on ESP32. KNN is perfect for embedded systems due to its simplicity, interpretability, and memory efficiency.

## 🎯 **Why KNN Instead of Neural Networks?**

- **Memory Efficient**: No weights to store, just training data
- **ESP32 Friendly**: Simple calculations, no complex operations
- **Interpretable**: Easy to understand how predictions are made
- **Fast Inference**: Direct distance calculations
- **Small Model Size**: Only ~2.5 KB for 320 training samples

## 📁 Project Structure

```
tf-lite-demo/
├── data-kits-cse.csv              # Training dataset with temperature and ON/OFF labels
├── demo.py                        # KNN training script
├── test_knn.py                    # Python testing script with detailed analysis
├── generate_esp32_data.py         # Generates ESP32-compatible code
├── esp32_knn.ino                  # Complete ESP32 Arduino sketch
├── esp32_X_train.txt              # Generated training features for ESP32
├── esp32_y_train.txt              # Generated training labels for ESP32
├── esp32_constants.txt            # Generated model constants for ESP32
└── README.md                      # This file
```

## 📊 Dataset

The `data-kits-cse.csv` file contains:
- **Temperature values**: Ranging from 10.0°C to 40.0°C
- **Labels**: "on" or "off" indicating system state
- **Format**: 321 samples with temperature and corresponding ON/OFF states
- **Class Distribution**: 265 ON samples, 55 OFF samples

## 🚀 Files Description

### 1. `demo.py` - KNN Training Script
- Trains a KNN classifier with k=5 neighbors
- Applies standard scaling for feature normalization
- Saves model as pickle file and generates ESP32 data
- **Output**: `knn_model.pkl`, training data arrays, ESP32 constants

### 2. `test_knn.py` - Python Testing Script
- Loads and tests the trained KNN model
- Tests various temperature ranges and edge cases
- Interactive mode for custom temperature inputs
- Shows nearest neighbors and decision boundaries
- **Features**: Probability estimation, confidence scores, neighbor analysis

### 3. `generate_esp32_data.py` - ESP32 Code Generator
- Generates C++ arrays from trained model
- Creates ready-to-copy code for ESP32 sketch
- Saves arrays to text files for easy integration
- **Output**: Training arrays, constants, complete initialization function

### 4. `esp32_knn.ino` - ESP32 Arduino Sketch
- Complete KNN implementation for ESP32
- Memory-efficient design
- Serial communication for testing
- **Features**: Prediction, probability estimation, nearest neighbor analysis

## 🎯 Usage

### Training the KNN Model
```bash
python demo.py
```

### Testing the Model
```bash
python test_knn.py
```

### Generating ESP32 Code
```bash
python generate_esp32_data.py
```

### ESP32 Deployment
1. Copy the generated constants to `esp32_knn.ino`
2. Copy the training arrays to the `initialize_training_data()` function
3. Upload to ESP32 via Arduino IDE
4. Use Serial Monitor to test with temperature values

## 🧠 KNN Model Details

### Architecture
- **Algorithm**: K-Nearest Neighbors
- **k value**: 5 neighbors
- **Distance Metric**: Euclidean distance
- **Voting**: Majority vote for classification
- **Probability**: Fraction of k neighbors in each class

### Performance
- **Training Accuracy**: 100% (perfect fit to training data)
- **Decision Boundary**: Around 12.5°C
  - Below 12.5°C: OFF
  - Above 12.5°C: ON
- **Model Size**: 2.5 KB (very memory efficient)

### Feature Scaling
- **Method**: Standard scaling (Z-score normalization)
- **Mean**: 24.96°C
- **Scale**: 9.36°C
- **Formula**: `(temp - mean) / scale`

## 💾 Memory Usage

- **Training Features**: 1,280 bytes (320 × 1 × 4 bytes)
- **Training Labels**: 1,280 bytes (320 × 4 bytes)
- **Total**: 2,560 bytes (2.5 KB)
- **ESP32 RAM**: Uses only ~2.5 KB of available memory

## 🔍 Model Behavior

### Temperature Classification
- **Very Cold** (-10°C to 10°C): OFF with high confidence
- **Cold** (10°C to 15°C): Mixed predictions based on nearest neighbors
- **Warm** (15°C to 40°C): ON with high confidence
- **Hot** (40°C+): ON with high confidence

### Decision Making
- Finds 5 nearest training examples
- Counts votes for each class
- Returns majority class
- Provides probability based on vote distribution

## 🛠️ ESP32 Implementation

### Key Features
- **Efficient Distance Calculation**: Optimized Euclidean distance
- **Memory Management**: Minimal memory footprint
- **Real-time Inference**: Fast prediction for temperature inputs
- **Serial Interface**: Easy testing and debugging

### Code Structure
```cpp
class KNNClassifier {
    int predict(float temperature);
    float predict_proba(float temperature, int class_id);
    void get_nearest_neighbors(float temperature, float* distances, int* indices);
};
```

## 📱 Testing on ESP32

### Serial Commands
- Send temperature values via Serial Monitor
- Get instant predictions and confidence scores
- View nearest training examples
- Analyze decision-making process

### Example Output
```
🌡️  Temperature: 25.0°C
📊 Prediction: ON
📈 Probabilities: ON=1.000, OFF=0.000
🎯 Confidence: 100.0%
🔍 Nearest neighbors:
  25.0°C (ON) - Distance: 0.000
  25.0°C (ON) - Distance: 0.000
  25.0°C (ON) - Distance: 0.000
```

## 🔧 Customization

### Adjusting k Value
- **Lower k** (3-5): More sensitive to noise, faster inference
- **Higher k** (7-11): More robust, slower inference
- **Current**: k=5 (good balance)

### Adding Features
- **Multiple sensors**: Temperature + humidity + pressure
- **Time features**: Hour of day, season
- **Historical data**: Previous temperature readings

### Modifying Classes
- **Binary**: ON/OFF (current)
- **Multi-class**: LOW/MEDIUM/HIGH
- **Regression**: Continuous temperature values

## 🚀 Advantages for ESP32

1. **Memory Efficient**: No neural network weights
2. **Fast Inference**: Simple distance calculations
3. **Interpretable**: Easy to debug and understand
4. **Flexible**: Easy to retrain with new data
5. **Robust**: Handles outliers gracefully
6. **Scalable**: Can add more training data easily

## 📋 Requirements

- **Python**: 3.8+
- **Libraries**: scikit-learn, numpy, pandas
- **ESP32**: Arduino IDE with ESP32 board support
- **Memory**: Minimum 4KB RAM (model uses 2.5KB)

## 🔮 Future Improvements

- **Dynamic k selection**: Adaptive k based on data density
- **Feature engineering**: Add time-based features
- **Online learning**: Update model with new data
- **Multiple sensors**: Integrate humidity, pressure sensors
- **Web interface**: Remote monitoring and control
- **Data logging**: Store predictions and sensor data

## 📚 References

- [KNN Algorithm](https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm)
- [ESP32 Arduino Core](https://github.com/espressif/arduino-esp32)
- [Scikit-learn KNN](https://scikit-learn.org/stable/modules/neighbors.html)
- [ESP32 Memory Management](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/api-guides/memory-types.html)
