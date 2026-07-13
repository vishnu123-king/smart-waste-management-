import os
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Basic Setup Parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DATA_DIR = "south_indian_food" # Change to your actual folder path

# 2. Automatically Split Data into Train (80%) and Validation (20%)
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

# Grab and save class names
class_names = train_ds.class_names
num_classes = len(class_names)
print(f"\n✅ Found {num_classes} food classes: {class_names}")

# 3. Add Data Augmentation (Crucial for messy food waste)
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.1),
])

# Optimize datasets for memory speed
train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y)).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

# 4. Build MobileNetV3-Large Base (Transfer Learning)
base_model = tf.keras.applications.MobileNetV3Large(
    input_shape=(224, 224, 3),
    include_top=False, 
    weights="imagenet",
    pooling="avg",
    include_preprocessing=True # This handles pixel normalization [0-255] internally
)
base_model.trainable = False # Freeze pre-trained ImageNet weights

# Assemble full network
inputs = layers.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x) # Prevents overfitting on custom dataset
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = models.Model(inputs, outputs)

# 5. Compile & Train
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n🚀 Starting Training...")
model.fit(train_ds, validation_data=val_ds, epochs=10)

# 6. Convert straight to an optimized TFLite model for your Raspberry Pi 5
print("\n📦 Converting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT] # Optimizes size and processing speed
tflite_model = converter.convert()

# Save files
with open("food_model.tflite", "wb") as f:
    f.write(tflite_model)

with open("labels.txt", "w") as f:
    f.write("\n".join(class_names))

print("\n🎉 Success! 'food_model.tflite' and 'labels.txt' are ready for deployment!")
