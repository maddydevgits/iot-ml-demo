/*
 * ESP32 KNN Temperature Classifier
 * 
 * This sketch implements a K-Nearest Neighbors classifier for
 * temperature-based ON/OFF classification. It's designed to be
 * memory-efficient and suitable for ESP32 deployment.
 * 
 * Features:
 * - KNN classification with configurable k value
 * - Standard scaling for input normalization
 * - Probability estimation
 * - Memory-efficient implementation
 * - Easy to modify for different datasets
 */

#include <Arduino.h>

// ============================================================================
// MODEL CONFIGURATION - Update these values after running demo.py
// ============================================================================

#define KNN_K 5                    // Number of neighbors
#define TRAIN_SAMPLES 320          // Number of training samples
#define FEATURE_DIM 1              // Number of features (temperature only)

// Scaler parameters (from demo.py output)
const float SCALER_MEAN[] = {24.9625};  // Update this value
const float SCALER_SCALE[] = {9.3734};  // Update this value

// Training data arrays (you can load these from SPIFFS or PROGMEM)
// These will be populated with actual values from your training data
float X_train[TRAIN_SAMPLES][FEATURE_DIM];  // Training features
int y_train[TRAIN_SAMPLES];                 // Training labels

// ============================================================================
// KNN CLASSIFIER IMPLEMENTATION
// ============================================================================

class KNNClassifier {
private:
    int k;
    int n_samples;
    int n_features;
    
    // Calculate Euclidean distance between two feature vectors
    float euclidean_distance(float* x1, float* x2) {
        float sum = 0.0;
        for (int i = 0; i < n_features; i++) {
            float diff = x1[i] - x2[i];
            sum += diff * diff;
        }
        return sqrt(sum);
    }
    
    // Find k nearest neighbors using insertion sort
    void find_k_nearest(float* distances, int* indices, float query_dist, int query_idx) {
        // Insert the new distance into the sorted array
        int insert_pos = k - 1;
        while (insert_pos >= 0 && distances[insert_pos] > query_dist) {
            if (insert_pos < k - 1) {
                distances[insert_pos + 1] = distances[insert_pos];
                indices[insert_pos + 1] = indices[insert_pos];
            }
            insert_pos--;
        }
        
        if (insert_pos < k - 1) {
            distances[insert_pos + 1] = query_dist;
            indices[insert_pos + 1] = query_idx;
        }
    }

public:
    KNNClassifier(int k_value, int samples, int features) {
        k = k_value;
        n_samples = samples;
        n_features = features;
    }
    
    // Standard scaling function
    float scale_feature(float value, int feature_idx) {
        return (value - SCALER_MEAN[feature_idx]) / SCALER_SCALE[feature_idx];
    }
    
    // Predict class for a given temperature
    int predict(float temperature) {
        // Scale the input temperature
        float scaled_temp = scale_feature(temperature, 0);
        
        // Initialize arrays for k nearest neighbors
        float distances[KNN_K];
        int indices[KNN_K];
        
        // Initialize with first k samples
        for (int i = 0; i < k; i++) {
            distances[i] = euclidean_distance(&scaled_temp, X_train[i]);
            indices[i] = i;
        }
        
        // Sort first k elements
        for (int i = 0; i < k - 1; i++) {
            for (int j = i + 1; j < k; j++) {
                if (distances[i] > distances[j]) {
                    float temp_dist = distances[i];
                    int temp_idx = indices[i];
                    distances[i] = distances[j];
                    indices[i] = indices[j];
                    distances[j] = temp_dist;
                    indices[j] = temp_idx;
                }
            }
        }
        
        // Check remaining samples
        for (int i = k; i < n_samples; i++) {
            float dist = euclidean_distance(&scaled_temp, X_train[i]);
            if (dist < distances[k - 1]) {
                find_k_nearest(distances, indices, dist, i);
            }
        }
        
        // Count votes for each class
        int votes[2] = {0, 0};  // [OFF, ON]
        for (int i = 0; i < k; i++) {
            votes[y_train[indices[i]]]++;
        }
        
        // Return majority class
        return (votes[1] > votes[0]) ? 1 : 0;
    }
    
    // Predict probability for a given class
    float predict_proba(float temperature, int class_id) {
        // Scale the input temperature
        float scaled_temp = scale_feature(temperature, 0);
        
        // Initialize arrays for k nearest neighbors
        float distances[KNN_K];
        int indices[KNN_K];
        
        // Initialize with first k samples
        for (int i = 0; i < k; i++) {
            distances[i] = euclidean_distance(&scaled_temp, X_train[i]);
            indices[i] = i;
        }
        
        // Sort first k elements
        for (int i = 0; i < k - 1; i++) {
            for (int j = i + 1; j < k; j++) {
                if (distances[i] > distances[j]) {
                    float temp_dist = distances[i];
                    int temp_idx = indices[i];
                    distances[i] = distances[j];
                    indices[i] = indices[j];
                    distances[j] = temp_dist;
                    indices[j] = temp_idx;
                }
            }
        }
        
        // Check remaining samples
        for (int i = k; i < n_samples; i++) {
            float dist = euclidean_distance(&scaled_temp, X_train[i]);
            if (dist < distances[k - 1]) {
                find_k_nearest(distances, indices, dist, i);
            }
        }
        
        // Count votes for the specified class
        int class_votes = 0;
        for (int i = 0; i < k; i++) {
            if (y_train[indices[i]] == class_id) {
                class_votes++;
            }
        }
        
        return (float)class_votes / k;
    }
    
    // Get k nearest neighbors with distances
    void get_nearest_neighbors(float temperature, float* distances, int* indices) {
        float scaled_temp = scale_feature(temperature, 0);
        
        // Initialize with first k samples
        for (int i = 0; i < k; i++) {
            distances[i] = euclidean_distance(&scaled_temp, X_train[i]);
            indices[i] = i;
        }
        
        // Sort first k elements
        for (int i = 0; i < k - 1; i++) {
            for (int j = i + 1; j < k; j++) {
                if (distances[i] > distances[j]) {
                    float temp_dist = distances[i];
                    int temp_idx = indices[i];
                    distances[i] = distances[j];
                    indices[i] = indices[j];
                    distances[j] = temp_dist;
                    indices[j] = temp_idx;
                }
            }
        }
        
        // Check remaining samples
        for (int i = k; i < n_samples; i++) {
            float dist = euclidean_distance(&scaled_temp, X_train[i]);
            if (dist < distances[k - 1]) {
                find_k_nearest(distances, indices, dist, i);
            }
        }
    }
};

// ============================================================================
// GLOBAL VARIABLES
// ============================================================================

KNNClassifier classifier(KNN_K, TRAIN_SAMPLES, FEATURE_DIM);

// ============================================================================
// SETUP FUNCTION
// ============================================================================

void setup() {
    Serial.begin(115200);
    delay(1000);
    
    Serial.println("🚀 ESP32 KNN Temperature Classifier");
    Serial.println("=====================================");
    
    // Initialize training data (you need to populate this with your actual data)
    initialize_training_data();
    
    Serial.println("✅ KNN Classifier initialized successfully!");
    Serial.printf("📊 Model: k=%d, samples=%d, features=%d\n", KNN_K, TRAIN_SAMPLES, FEATURE_DIM);
    Serial.printf("💾 Memory usage: ~%.1f KB\n", (TRAIN_SAMPLES * FEATURE_DIM * 4 + TRAIN_SAMPLES * 4) / 1024.0);
    
    Serial.println("\n🧪 Running test predictions...");
    run_test_predictions();
    
    Serial.println("\n🎯 Ready for interactive testing!");
    Serial.println("Send temperature values via Serial Monitor");
}

// ============================================================================
// LOOP FUNCTION
// ============================================================================

void loop() {
    if (Serial.available()) {
        String input = Serial.readStringUntil('\n');
        input.trim();
        
        if (input.length() > 0) {
            float temperature = input.toFloat();
            
            if (temperature != 0.0 || input == "0") {
                // Make prediction
                int prediction = classifier.predict(temperature);
                float prob_on = classifier.predict_proba(temperature, 1);
                float prob_off = classifier.predict_proba(temperature, 0);
                
                // Get nearest neighbors
                float distances[KNN_K];
                int indices[KNN_K];
                classifier.get_nearest_neighbors(temperature, distances, indices);
                
                // Display results
                Serial.printf("\n🌡️  Temperature: %.1f°C\n", temperature);
                Serial.printf("📊 Prediction: %s\n", prediction == 1 ? "ON" : "OFF");
                Serial.printf("📈 Probabilities: ON=%.3f, OFF=%.3f\n", prob_on, prob_off);
                Serial.printf("🎯 Confidence: %.1f%%\n", max(prob_on, prob_off) * 100);
                
                Serial.println("🔍 Nearest neighbors:");
                for (int i = 0; i < KNN_K; i++) {
                    float neighbor_temp = X_train[indices[i]][0] * SCALER_SCALE[0] + SCALER_MEAN[0];
                    String neighbor_label = y_train[indices[i]] == 1 ? "ON" : "OFF";
                    Serial.printf("  %.1f°C (%s) - Distance: %.3f\n", 
                                neighbor_temp, neighbor_label.c_str(), distances[i]);
                }
                Serial.println();
            } else {
                Serial.println("❌ Invalid input. Please enter a valid temperature.");
            }
        }
    }
    
    delay(100);
}

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

void initialize_training_data() {
    // TODO: Populate X_train and y_train with your actual training data
    // You can either:
    // 1. Hardcode the values here
    // 2. Load from SPIFFS
    // 3. Load from PROGMEM
    
    Serial.println("⚠️  Training data not populated!");
    Serial.println("Please update initialize_training_data() function with your data.");
    
    // Example of how to populate (replace with your actual data):
    /*
    // Load training features
    for (int i = 0; i < TRAIN_SAMPLES; i++) {
        X_train[i][0] = your_scaled_temperature_values[i];
    }
    
    // Load training labels
    for (int i = 0; i < TRAIN_SAMPLES; i++) {
        y_train[i] = your_labels[i];  // 0 for OFF, 1 for ON
    }
    */
}

void run_test_predictions() {
    // Test with some sample temperatures
    float test_temps[] = {10, 20, 30, 40};
    
    for (float temp : test_temps) {
        int prediction = classifier.predict(temp);
        float prob_on = classifier.predict_proba(temp, 1);
        float prob_off = classifier.predict_proba(temp, 0);
        
        Serial.printf("%.0f°C → %s | P(ON): %.3f | P(OFF): %.3f\n", 
                     temp, prediction == 1 ? "ON " : "OFF", prob_on, prob_off);
    }
}

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

float max(float a, float b) {
    return (a > b) ? a : b;
}
