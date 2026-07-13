import cv2
import numpy as np
import tensorflow as tf

# 1. Load your labels and TFLite model
# Make sure 'labels.txt' contains one food name per line matching your training classes
with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

# Initialize the TFLite Interpreter (highly optimized for Pi 5 CPU)
interpreter = tf.lite.Interpreter(model_path="food_model.tflite")
interpreter.allocate_tensors()

# Get model input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# 2. Access the USB Webcam (0 is usually the default built-in/USB camera)
camera = cv2.VideoCapture(0)

# Check if the camera opened correctly
if not camera.isOpened():
    print("❌ Error: Could not open the webcam.")
    exit()

print("🚀 Starting Live Food Detection! Press 'q' to exit.")

while True:
    # Capture frame-by-frame from webcam
    ret, frame = camera.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    # 3. Preprocess the image for MobileNetV3-Large (224x224 pixels)
    # Resize the live frame
    resized_frame = cv2.resize(frame, (224, 224))
    
    # Convert image format to float32 and add a batch dimension: (224,224,3) -> (1,224,224,3)
    input_data = np.expand_dims(resized_frame, axis=0).astype(np.float32)

    # 4. Run the AI Inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    # Get the raw prediction array (e.g., [0.10, 0.85, 0.05] for 3 classes)
    output_data = interpreter.get_tensor(output_details[0]['index'])
    
    # Find the index with the highest probability value
    predicted_class_idx = np.argmax(output_data[0])
    confidence = output_data[0][predicted_class_idx] * 100
    
    # Get the matching food text label
    food_label = labels[predicted_class_idx]

    # 5. UI Overlay: Display results on the live video stream
    display_text = f"{food_label} ({confidence:.1f}%)"
    
    # Draw a background rectangle for text readability
    cv2.rectangle(frame, (10, 10), (350, 55), (0, 0, 0), -1)
    # Print the food name on the window frame
    cv2.putText(frame, display_text, (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Open an interface window showing the webcam feed
    cv2.imshow("Smart Food Waste Bin - Detection Feed", frame)

    # Break loop immediately if the user presses the 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up resources when turning off
camera.release()
cv2.destroyAllWindows()
print("👋 Camera feed closed.")
