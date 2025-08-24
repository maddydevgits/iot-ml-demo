import numpy as np
import tensorflow as tf
import pandas as pd

def load_and_test_model():
    """Load the trained TFLite model and test it with sample data"""
    
    # Load the trained TFLite model
    try:
        interpreter = tf.lite.Interpreter(model_path="model_int8.tflite")
        interpreter.allocate_tensors()
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"\n📊 Model Details:")
    print(f"Input shape: {input_details[0]['shape']}")
    print(f"Input type: {input_details[0]['dtype']}")
    print(f"Output shape: {output_details[0]['shape']}")
    print(f"Output type: {output_details[0]['dtype']}")
    
    # Get quantization parameters
    input_scale = input_details[0]['quantization_parameters']['scales'][0]
    input_zero_point = input_details[0]['quantization_parameters']['zero_points'][0]
    output_scale = output_details[0]['quantization_parameters']['scales'][0]
    output_zero_point = output_details[0]['quantization_parameters']['zero_points'][0]
    
    print(f"\n🔧 Quantization Parameters:")
    print(f"Input scale: {input_scale}, zero_point: {input_zero_point}")
    print(f"Output scale: {output_scale}, zero_point: {output_zero_point}")
    
    # Load original data to get normalization parameters
    dataset = pd.read_csv('data-kits-cse.csv')
    X_original = dataset['Temp'].values.astype(np.float32)
    X_original = X_original[~np.isnan(X_original)]  # Remove NaN values
    
    # Calculate normalization parameters
    X_min, X_max = X_original.min(), X_original.max()
    print(f"\n📈 Data Statistics:")
    print(f"Temperature range: {X_min:.1f}°C to {X_max:.1f}°C")
    print(f"Normalization: (temp - {X_min:.1f}) / ({X_max:.1f} - {X_min:.1f})")
    
    # Test samples with different temperatures
    test_temperatures = [10, 15, 20, 25, 30, 35, 40, 45, 5]
    print(f"\n🧪 Testing with sample temperatures:")
    print("-" * 50)
    
    for temp in test_temperatures:
        # Normalize the temperature to [0,1]
        temp_normalized = (temp - X_min) / (X_max - X_min)
        
        # Convert to INT8 using quantization parameters
        temp_quantized = int(round(temp_normalized / input_scale + input_zero_point))
        temp_quantized = max(-128, min(127, temp_quantized))  # Clamp to INT8 range
        
        # Prepare input data as INT8
        input_data = np.array([[temp_quantized]], dtype=np.int8)
        
        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], input_data)
        
        # Run inference
        interpreter.invoke()
        
        # Get output
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        # Dequantize output and flatten to 1D
        probabilities = (output_data.astype(np.float32) - output_zero_point) * output_scale
        probabilities = probabilities.flatten()  # Convert from (1,2) to (2,)
        
        # Apply softmax to get proper probabilities
        exp_probs = np.exp(probabilities - np.max(probabilities))  # Numerical stability
        probabilities = exp_probs / np.sum(exp_probs)
        
        # Get prediction
        predicted_class = np.argmax(probabilities)
        confidence = probabilities[predicted_class]
        class_label = "ON" if predicted_class == 1 else "OFF"
        
        # Format output
        temp_str = f"{temp:2.0f}°C"
        prob_on = f"{probabilities[1]:.3f}"
        prob_off = f"{probabilities[0]:.3f}"
        confidence_str = f"{confidence:.3f}"
        
        print(f"{temp_str} → {class_label:3} | P(ON): {prob_on} | P(OFF): {prob_off} | Confidence: {confidence_str}")
    
    print("-" * 50)
    
    # Test with edge cases
    print(f"\n🔍 Edge Case Testing:")
    print("-" * 50)
    
    edge_cases = [
        (X_min, "Minimum temperature"),
        (X_max, "Maximum temperature"),
        ((X_min + X_max) / 2, "Middle temperature"),
        (X_min - 5, "Below minimum"),
        (X_max + 5, "Above maximum")
    ]
    
    for temp, description in edge_cases:
        # Normalize the temperature to [0,1]
        temp_normalized = (temp - X_min) / (X_max - X_min)
        
        # Convert to INT8 using quantization parameters
        temp_quantized = int(round(temp_normalized / input_scale + input_zero_point))
        temp_quantized = max(-128, min(127, temp_quantized))  # Clamp to INT8 range
        
        # Prepare input data as INT8
        input_data = np.array([[temp_quantized]], dtype=np.int8)
        
        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], input_data)
        
        # Run inference
        interpreter.invoke()
        
        # Get output
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        # Dequantize output and flatten to 1D
        probabilities = (output_data.astype(np.float32) - output_zero_point) * output_scale
        probabilities = probabilities.flatten()  # Convert from (1,2) to (2,)
        
        # Apply softmax to get proper probabilities
        exp_probs = np.exp(probabilities - np.max(probabilities))  # Numerical stability
        probabilities = exp_probs / np.sum(exp_probs)
        
        # Get prediction
        predicted_class = np.argmax(probabilities)
        class_label = "ON" if predicted_class == 1 else "OFF"
        
        print(f"{description:20} | {temp:5.1f}°C → {class_label:3} | P(ON): {probabilities[1]:.3f} | P(OFF): {probabilities[0]:.3f}")
    
    print("-" * 50)
    
    # Interactive testing
    print(f"\n🎯 Interactive Testing (type 'quit' to exit):")
    print("-" * 50)
    
    while True:
        try:
            user_input = input("Enter temperature (°C): ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            temp = float(user_input)
            
            # Normalize the temperature to [0,1]
            temp_normalized = (temp - X_min) / (X_max - X_min)
            
            # Convert to INT8 using quantization parameters
            temp_quantized = int(round(temp_normalized / input_scale + input_zero_point))
            temp_quantized = max(-128, min(127, temp_quantized))  # Clamp to INT8 range
            
            # Prepare input data as INT8
            input_data = np.array([[temp_quantized]], dtype=np.int8)
            
            # Set input tensor
            interpreter.set_tensor(input_details[0]['index'], input_data)
            
            # Run inference
            interpreter.invoke()
            
            # Get output
            output_data = interpreter.get_tensor(output_details[0]['index'])
            
            # Dequantize output and flatten to 1D
            probabilities = (output_data.astype(np.float32) - output_zero_point) * output_scale
            probabilities = probabilities.flatten()  # Convert from (1,2) to (2,)
            
            # Apply softmax to get proper probabilities
            exp_probs = np.exp(probabilities - np.max(probabilities))  # Numerical stability
            probabilities = exp_probs / np.sum(exp_probs)
            
            # Get prediction
            predicted_class = np.argmax(probabilities)
            confidence = probabilities[predicted_class]
            class_label = "ON" if predicted_class == 1 else "OFF"
            
            print(f"  {temp}°C → {class_label} (Confidence: {confidence:.3f})")
            print(f"  Probabilities: ON={probabilities[1]:.3f}, OFF={probabilities[0]:.3f}")
            
        except ValueError:
            print("  Please enter a valid number")
        except KeyboardInterrupt:
            break
    
    print("\n👋 Testing completed!")

if __name__ == "__main__":
    print("🚀 TFLite Model Testing Script")
    print("=" * 50)
    load_and_test_model()
