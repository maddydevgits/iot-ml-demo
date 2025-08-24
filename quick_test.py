import numpy as np
import tensorflow as tf
import pandas as pd

def quick_test():
    """Quick test of the TFLite model with predefined temperatures"""
    
    # Load the model
    interpreter = tf.lite.Interpreter(model_path="model_int8.tflite")
    interpreter.allocate_tensors()
    
    # Get model details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Get quantization parameters
    input_scale = input_details[0]['quantization_parameters']['scales'][0]
    input_zero_point = input_details[0]['quantization_parameters']['zero_points'][0]
    output_scale = output_details[0]['quantization_parameters']['scales'][0]
    output_zero_point = output_details[0]['quantization_parameters']['zero_points'][0]
    
    # Load data for normalization
    dataset = pd.read_csv('data-kits-cse.csv')
    X_original = dataset['Temp'].values.astype(np.float32)
    X_original = X_original[~np.isnan(X_original)]
    X_min, X_max = X_original.min(), X_original.max()
    
    # Test temperatures
    test_temps = [5, 10, 15, 20, 25, 30, 35, 40, 45]
    
    print("🌡️  Quick Temperature Test Results")
    print("=" * 50)
    print(f"Model: {input_details[0]['shape']} → {output_details[0]['shape']}")
    print(f"Temp Range: {X_min:.1f}°C to {X_max:.1f}°C")
    print("-" * 50)
    
    results = []
    for temp in test_temps:
        # Normalize and quantize
        temp_norm = (temp - X_min) / (X_max - X_min)
        temp_quant = int(round(temp_norm / input_scale + input_zero_point))
        temp_quant = max(-128, min(127, temp_quant))
        
        # Run inference
        input_data = np.array([[temp_quant]], dtype=np.int8)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
        # Get and process output
        output_data = interpreter.get_tensor(output_details[0]['index'])
        probs = (output_data.astype(np.float32) - output_zero_point) * output_scale
        probs = probs.flatten()
        
        # Apply softmax
        exp_probs = np.exp(probs - np.max(probs))
        probs = exp_probs / np.sum(exp_probs)
        
        # Get prediction
        pred_class = np.argmax(probs)
        confidence = probs[pred_class]
        label = "ON" if pred_class == 1 else "OFF"
        
        results.append({
            'temp': temp,
            'prediction': label,
            'confidence': confidence,
            'p_on': probs[1],
            'p_off': probs[0]
        })
        
        print(f"{temp:2.0f}°C → {label:3} | Confidence: {confidence:.3f}")
    
    print("-" * 50)
    
    # Summary statistics
    on_count = sum(1 for r in results if r['prediction'] == 'ON')
    off_count = len(results) - on_count
    avg_confidence = np.mean([r['confidence'] for r in results])
    
    print(f"Summary: {on_count} ON, {off_count} OFF")
    print(f"Average Confidence: {avg_confidence:.3f}")
    
    return results

if __name__ == "__main__":
    quick_test()
