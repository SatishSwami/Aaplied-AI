import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

from preprocessing import train_data, val_data, data_augmentation, class_names

print("Classes:", class_names)

# =========================
# 1. LOAD MODEL
# =========================
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

# Freeze all layers
for layer in base_model.layers:
    layer.trainable = False

# =========================
# 2. BUILD MODEL
# =========================
x = data_augmentation(base_model.input)
x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)

output = layers.Dense(len(class_names), activation='softmax')(x)

model = models.Model(inputs=base_model.input, outputs=output)

# =========================
# 3. COMPILE
# =========================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# =========================
# 4. TRAIN
# =========================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15
)

# =========================
# 5. SAVE
# =========================
model.save("../models/waste_classifier.keras")

# =========================
# 6. EVALUATION
# =========================
from sklearn.metrics import classification_report
import numpy as np

y_true = []
y_pred = []

for images, labels in val_data:
    preds = model.predict(images)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

print(classification_report(y_true, y_pred))