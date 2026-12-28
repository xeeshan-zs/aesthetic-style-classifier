import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# --- CONFIGURATION ---
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'aesthetic_classifier.h5')
IMG_SIZE = (224, 224)

# IMPORTANT: These must be in ALPHABETICAL order because that is how 
# Keras assigns indices during training (0, 1, 2, 3...)
CLASS_NAMES = ['cyberpunk', 'dreamy', 'minimalist', 'vintage']

def predict_image(model, img_path):
    try:
        # 1. Load and Resize Image
        img = image.load_img(img_path, target_size=IMG_SIZE)
        
        # 2. Convert to Array & Normalize
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) # Create a batch of 1
        img_array /= 255.0  # Normalize pixel values to 0-1 (Same as training!)

        # 3. Make Prediction
        predictions = model.predict(img_array)
        
        # 4. Interpret Results
        # Get the index with the highest probability
        predicted_index = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = np.max(predictions[0]) * 100

        # Output
        print(f"\n--- Result ---")
        print(f"Image: {img_path}")
        print(f"Prediction: {predicted_class.upper()}")
        print(f"Confidence: {confidence:.2f}%")
        print(f"----------------")
        
    except Exception as e:
        print(f"Error processing image: {e}")

if __name__ == "__main__":
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Error: '{MODEL_PATH}' not found. Please run train.py first.")
    else:
        print("Loading model... (This may take a few seconds)")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")

        while True:
            user_input = input("\nEnter the path to an image file (or 'q' to quit): ").strip().strip('"')
            
            if user_input.lower() == 'q':
                print("Exiting...")
                break
            
            if os.path.exists(user_input):
                predict_image(model, user_input)
            else:
                print("File not found. Please check the path.")