
#ifndef KNN_MODEL_H
#define KNN_MODEL_H

#include <Arduino.h>

// KNN Model Parameters
#define KNN_K 5
#define TRAIN_SAMPLES 320
#define FEATURE_DIM 1

// Scaler parameters
const float SCALER_MEAN[] = {24.9625};
const float SCALER_SCALE[] = {9.358744240014255};

// Training data (you can load this from SPIFFS or PROGMEM)
// X_train and y_train arrays would go here

class KNNClassifier {
public:
    int predict(float temperature);
    float predict_proba(float temperature, int class_id);
    
private:
    float euclidean_distance(float x1, float x2);
    void find_k_nearest(float* distances, int* indices, float query);
};

#endif
