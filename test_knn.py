import numpy as np
import pandas as pd
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

def test_knn_model():
    """Test the trained KNN model with various temperature inputs"""
    
    try:
        # Load the trained model
        with open('knn_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        knn = model_data['knn']
        scaler = model_data['scaler']
        X_train = model_data['X_train']
        y_train = model_data['y_train']
        
        print("✅ KNN Model loaded successfully!")
        
    except FileNotFoundError:
        print("❌ Model file not found. Please run demo.py first to train the model.")
        return
    
    print(f"\n📊 Model Details:")
    print(f"Number of neighbors (k): {knn.n_neighbors}")
    print(f"Training samples: {len(X_train)}")
    print(f"Feature dimension: {X_train.shape[1]}")
    print(f"Training accuracy: {knn.score(X_train, y_train):.3f}")
    
    # Test with various temperatures
    test_temperatures = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    print(f"\n🧪 Testing with various temperatures:")
    print("-" * 60)
    
    results = []
    for temp in test_temperatures:
        # Prepare input
        temp_input = np.array([[temp]])
        
        # Scale the input
        temp_scaled = scaler.transform(temp_input)
        
        # Get prediction
        prediction = knn.predict(temp_scaled)[0]
        probabilities = knn.predict_proba(temp_scaled)[0]
        
        # Get k nearest neighbors
        distances, indices = knn.kneighbors(temp_scaled)
        
        # Find the actual training temperatures that are closest
        nearest_temps = []
        for idx in indices[0]:
            # Transform back from scaled to original scale
            original_temp = scaler.inverse_transform([X_train[idx]])[0][0]
            nearest_temps.append(original_temp)
        
        # Format output
        class_label = "ON" if prediction == 1 else "OFF"
        prob_on = probabilities[1]
        prob_off = probabilities[0]
        confidence = max(prob_on, prob_off)
        
        results.append({
            'temp': temp,
            'prediction': class_label,
            'confidence': confidence,
            'p_on': prob_on,
            'p_off': prob_off,
            'nearest_neighbors': nearest_temps
        })
        
        print(f"{temp:2.0f}°C → {class_label:3} | P(ON): {prob_on:.3f} | P(OFF): {prob_off:.3f} | Confidence: {confidence:.3f}")
        print(f"  Nearest neighbors: {[f'{t:.1f}°C' for t in nearest_temps]}")
    
    print("-" * 60)
    
    # Summary statistics
    on_count = sum(1 for r in results if r['prediction'] == 'ON')
    off_count = len(results) - on_count
    avg_confidence = np.mean([r['confidence'] for r in results])
    
    print(f"\n📈 Summary:")
    print(f"Predictions: {on_count} ON, {off_count} OFF")
    print(f"Average Confidence: {avg_confidence:.3f}")
    
    # Show decision boundary analysis
    print(f"\n🔍 Decision Boundary Analysis:")
    print("-" * 60)
    
    # Find temperatures where prediction changes
    prev_pred = results[0]['prediction']
    for i, result in enumerate(results[1:], 1):
        if result['prediction'] != prev_pred:
            boundary_temp = (results[i-1]['temp'] + result['temp']) / 2
            print(f"Decision boundary around {boundary_temp:.1f}°C")
            print(f"  Below {boundary_temp:.1f}°C: {prev_pred}")
            print(f"  Above {boundary_temp:.1f}°C: {result['prediction']}")
            break
        prev_pred = result['prediction']
    else:
        print("No decision boundary found in test range")
    
    # Test edge cases
    print(f"\n🎯 Edge Case Testing:")
    print("-" * 60)
    
    edge_cases = [
        (-10, "Very cold"),
        (0, "Freezing"),
        (60, "Very hot"),
        (100, "Extreme hot")
    ]
    
    for temp, description in edge_cases:
        temp_input = np.array([[temp]])
        temp_scaled = scaler.transform(temp_input)
        
        prediction = knn.predict(temp_scaled)[0]
        probabilities = knn.predict_proba(temp_scaled)[0]
        
        class_label = "ON" if prediction == 1 else "OFF"
        prob_on = probabilities[1]
        prob_off = probabilities[0]
        
        print(f"{description:12} | {temp:3.0f}°C → {class_label:3} | P(ON): {prob_on:.3f} | P(OFF): {prob_off:.3f}")
    
    print("-" * 60)
    
    return results

def interactive_test():
    """Interactive testing mode"""
    try:
        with open('knn_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        knn = model_data['knn']
        scaler = model_data['scaler']
        
        print(f"\n🎯 Interactive Testing (type 'quit' to exit):")
        print("-" * 60)
        
        while True:
            try:
                user_input = input("Enter temperature (°C): ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    break
                
                temp = float(user_input)
                
                # Get prediction
                temp_input = np.array([[temp]])
                temp_scaled = scaler.transform(temp_input)
                
                prediction = knn.predict(temp_scaled)[0]
                probabilities = knn.predict_proba(temp_scaled)[0]
                
                # Get nearest neighbors
                distances, indices = knn.kneighbors(temp_scaled)
                
                class_label = "ON" if prediction == 1 else "OFF"
                prob_on = probabilities[1]
                prob_off = probabilities[0]
                confidence = max(prob_on, prob_off)
                
                print(f"  {temp}°C → {class_label} (Confidence: {confidence:.3f})")
                print(f"  Probabilities: ON={prob_on:.3f}, OFF={prob_off:.3f}")
                
                # Show nearest training examples
                print(f"  Nearest training examples:")
                for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
                    if i >= 3:  # Show top 3
                        break
                    original_temp = scaler.inverse_transform([model_data['X_train'][idx]])[0][0]
                    original_label = "ON" if model_data['y_train'][idx] == 1 else "OFF"
                    print(f"    {original_temp:.1f}°C ({original_label}) - Distance: {dist:.3f}")
                
            except ValueError:
                print("  Please enter a valid number")
            except KeyboardInterrupt:
                break
        
        print("\n👋 Interactive testing completed!")
        
    except FileNotFoundError:
        print("❌ Model file not found. Please run demo.py first.")

if __name__ == "__main__":
    print("🚀 KNN Model Testing Script")
    print("=" * 60)
    
    # Run automated tests
    results = test_knn_model()
    
    # Run interactive tests
    interactive_test()
