import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras import layers, models

# 1. Image Data Generators (REMOVED rescale=1./255!)
# MobileNetV3Large handles scaling internally. We keep raw [0-255] pixels.
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator() # No scaling here either

train_generator = train_datagen.flow_from_directory(
    'dataset/train', 
    target_size=(224, 224), 
    batch_size=32, 
    class_mode='categorical'
)
val_generator = val_datagen.flow_from_directory(
    'dataset/validation', 
    target_size=(224, 224), 
    batch_size=32, 
    class_mode='categorical'
)

# 2. Build Model using MobileNetV3Large
base_model = MobileNetV3Large(
    input_shape=(224, 224, 3), 
    include_top=False, 
    weights='imagenet',
    include_preprocessing=True # This handles the [0-255] scaling internally
)
base_model.trainable = False  # Freeze pretrained features

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(train_generator.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Optional: Add Early Stopping to prevent overfitting
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=3, 
    restore_best_weights=True
)

# 3. Train
model.fit(
    train_generator, 
    validation_data=val_generator, 
    epochs=15, # Increased epochs since Early Stopping will halt it if it finishes early
    callbacks=[early_stopping]
)

# 4. Save Keras format
model.save('food_classifier.h5')

# 5. Optimized TFLite Conversion for Raspberry Pi 5
converter = tf.lite.TFLiteConverter.from_keras_model(model)
# Enable default optimizations (Quantization to save RAM & increase speed)
converter.optimizations = [tf.lite.Optimize.DEFAULT] 

tflite_model = converter.convert()

with open('food_classifier.tflite', 'wb') as f:
    f.write(tflite_model)

print("Training finished successfully! 'food_classifier.tflite' is ready for your Raspberry Pi 5.")
