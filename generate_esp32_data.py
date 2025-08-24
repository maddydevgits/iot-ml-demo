import numpy as np
import pandas as pd
import pickle

def generate_esp32_data():
    """Generate training data arrays for ESP32 Arduino sketch"""
    
    try:
        # Load the trained model
        with open('knn_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        X_train = model_data['X_train']
        y_train = model_data['y_train']
        scaler = model_data['scaler']
        
        print("✅ KNN Model loaded successfully!")
        
    except FileNotFoundError:
        print("❌ Model file not found. Please run demo.py first to train the model.")
        return
    
    print(f"\n📊 Model Information:")
    print(f"Training samples: {len(X_train)}")
    print(f"Feature dimension: {X_train.shape[1]}")
    print(f"Scaler mean: {scaler.mean_}")
    print(f"Scaler scale: {scaler.scale_}")
    
    # Generate C++ array declarations
    print(f"\n💻 ESP32 Arduino Code Generation:")
    print("=" * 60)
    
    # Generate scaler parameters
    print("// Update these values in esp32_knn.ino:")
    print(f"const float SCALER_MEAN[] = {{{', '.join(map(str, scaler.mean_))}}};")
    print(f"const float SCALER_SCALE[] = {{{', '.join(map(str, scaler.scale_))}}};")
    
    # Generate training features array
    print(f"\n// Training features array (X_train):")
    print("// Copy this into the initialize_training_data() function:")
    print("// Load training features")
    print("for (int i = 0; i < TRAIN_SAMPLES; i++) {")
    print("    X_train[i][0] = your_scaled_temperature_values[i];")
    print("}")
    
    print(f"\n// Scaled temperature values (replace 'your_scaled_temperature_values'):")
    print("float your_scaled_temperature_values[] = {")
    
    # Format the array in chunks for readability
    chunk_size = 10
    for i in range(0, len(X_train), chunk_size):
        chunk = X_train[i:i+chunk_size]
        if i + chunk_size < len(X_train):
            print(f"    {', '.join(f'{x[0]:.6f}' for x in chunk)},")
        else:
            print(f"    {', '.join(f'{x[0]:.6f}' for x in chunk)}")
    print("};")
    
    # Generate training labels array
    print(f"\n// Training labels array (y_train):")
    print("// Copy this into the initialize_training_data() function:")
    print("// Load training labels")
    print("for (int i = 0; i < TRAIN_SAMPLES; i++) {")
    print("    y_train[i] = your_labels[i];  // 0 for OFF, 1 for ON")
    print("}")
    
    print(f"\n// Labels (replace 'your_labels'):")
    print("int your_labels[] = {")
    
    # Format the labels array in chunks
    for i in range(0, len(y_train), chunk_size):
        chunk = y_train[i:i+chunk_size]
        if i + chunk_size < len(y_train):
            print(f"    {', '.join(map(str, chunk))},")
        else:
            print(f"    {', '.join(map(str, chunk))}")
    print("};")
    
    # Generate complete initialization function
    print(f"\n// Complete initialize_training_data() function:")
    print("void initialize_training_data() {")
    print("    // Load training features")
    print("    float your_scaled_temperature_values[] = {")
    
    for i in range(0, len(X_train), chunk_size):
        chunk = X_train[i:i+chunk_size]
        if i + chunk_size < len(X_train):
            print(f"        {', '.join(f'{x[0]:.6f}' for x in chunk)},")
        else:
            print(f"        {', '.join(f'{x[0]:.6f}' for x in chunk)}")
    print("    };")
    
    print("    for (int i = 0; i < TRAIN_SAMPLES; i++) {")
    print("        X_train[i][0] = your_scaled_temperature_values[i];")
    print("    }")
    
    print("    // Load training labels")
    print("    int your_labels[] = {")
    
    for i in range(0, len(y_train), chunk_size):
        chunk = y_train[i:i+chunk_size]
        if i + chunk_size < len(y_train):
            print(f"        {', '.join(map(str, chunk))},")
        else:
            print(f"        {', '.join(map(str, chunk))}")
    print("    };")
    
    print("    for (int i = 0; i < TRAIN_SAMPLES; i++) {")
    print("        y_train[i] = your_labels[i];")
    print("    }")
    print("}")
    
    # Generate header file with constants
    print(f"\n// ESP32 header file constants:")
    print("// Copy these to the top of esp32_knn.ino:")
    print(f"#define KNN_K {model_data['knn'].n_neighbors}")
    print(f"#define TRAIN_SAMPLES {len(X_train)}")
    print(f"#define FEATURE_DIM {X_train.shape[1]}")
    
    # Memory usage calculation
    memory_bytes = len(X_train) * X_train.shape[1] * 4 + len(y_train) * 4
    memory_kb = memory_bytes / 1024.0
    
    print(f"\n💾 Memory Usage:")
    print(f"Training features: {len(X_train) * X_train.shape[1] * 4} bytes")
    print(f"Training labels: {len(y_train) * 4} bytes")
    print(f"Total: {memory_bytes} bytes ({memory_kb:.1f} KB)")
    
    # Save the arrays to files for easy copying
    print(f"\n💾 Saving arrays to files...")
    
    # Save as text files for easy copying
    with open('esp32_X_train.txt', 'w') as f:
        f.write("// Copy this array into your ESP32 sketch\n")
        f.write("float your_scaled_temperature_values[] = {\n")
        for i in range(0, len(X_train), chunk_size):
            chunk = X_train[i:i+chunk_size]
            if i + chunk_size < len(X_train):
                f.write(f"    {', '.join(f'{x[0]:.6f}' for x in chunk)},\n")
            else:
                f.write(f"    {', '.join(f'{x[0]:.6f}' for x in chunk)}\n")
        f.write("};\n")
    
    with open('esp32_y_train.txt', 'w') as f:
        f.write("// Copy this array into your ESP32 sketch\n")
        f.write("int your_labels[] = {\n")
        for i in range(0, len(y_train), chunk_size):
            chunk = y_train[i:i+chunk_size]
            if i + chunk_size < len(y_train):
                f.write(f"    {', '.join(map(str, chunk))},\n")
            else:
                f.write(f"    {', '.join(map(str, chunk))}\n")
        f.write("};\n")
    
    with open('esp32_constants.txt', 'w') as f:
        f.write("// Copy these constants to the top of esp32_knn.ino\n")
        f.write(f"#define KNN_K {model_data['knn'].n_neighbors}\n")
        f.write(f"#define TRAIN_SAMPLES {len(X_train)}\n")
        f.write(f"#define FEATURE_DIM {X_train.shape[1]}\n")
        f.write(f"const float SCALER_MEAN[] = {{{', '.join(map(str, scaler.mean_))}}};\n")
        f.write(f"const float SCALER_SCALE[] = {{{', '.join(map(str, scaler.scale_))}}};\n")
    
    print("✅ Files saved:")
    print("  - esp32_X_train.txt (training features)")
    print("  - esp32_y_train.txt (training labels)")
    print("  - esp32_constants.txt (model constants)")
    
    print(f"\n🚀 ESP32 code generation completed!")
    print("Copy the generated code into your esp32_knn.ino sketch")

if __name__ == "__main__":
    print("🚀 ESP32 Training Data Generator")
    print("=" * 60)
    generate_esp32_data()
