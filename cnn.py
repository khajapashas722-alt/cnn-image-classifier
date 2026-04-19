import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from PIL import Image
import os

# ==============================
# 1️⃣ Load Data
# ==============================

print("Loading data...")
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()

X_train, X_test = X_train / 255.0, X_test / 255.0

class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

# ==============================
# 2️⃣ Data Augmentation (IMPORTANT)
# ==============================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# ==============================
# 3️⃣ Build Model
# ==============================

model = models.Sequential([
    data_augmentation,

    layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),

    layers.Dense(10, activation='softmax')
])

# ==============================
# 4️⃣ Compile
# ==============================

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ==============================
# 5️⃣ Callbacks (VERY IMPORTANT)
# ==============================

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# ==============================
# 6️⃣ Train
# ==============================

print("Training model...")

history = model.fit(
    X_train, y_train,
    epochs=15,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# ==============================
# 7️⃣ Evaluate
# ==============================

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nModel Accuracy: {test_acc:.4f}")

# ==============================
# 8️⃣ Save Model (IMPORTANT)
# ==============================

model.save("cnn_model.h5")

# ==============================
# 9️⃣ Prediction Function
# ==============================

def predict_image(path):
    try:
        img = Image.open(path).convert('RGB').resize((32,32))
        img_array = np.array(img) / 255.0
        img_batch = img_array.reshape(1,32,32,3)

        prediction = model.predict(img_batch, verbose=0)
        index = np.argmax(prediction)
        confidence = np.max(prediction)

        return class_names[index], confidence

    except Exception as e:
        return None, str(e)

# ==============================
# 🔟 User Input Loop
# ==============================

print("\n--- Image Classifier Ready ---")
print("Type 'exit' to stop.")

while True:
    user_path = input("\nEnter image path: ").strip()

    if user_path.lower() == 'exit':
        break

    if not os.path.exists(user_path):
        print("File not found.")
        continue

    label, score = predict_image(user_path)

    if label:
        print(f"Prediction: {label.upper()} ({score*100:.2f}%)")
    else:
        print(f"Error: {score}")