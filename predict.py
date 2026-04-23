import tensorflow as tf
import numpy as np
import cv2

model = tf.keras.models.load_model("models/waste_classifier.keras")

class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic']

def predict_image(image_path):

    img = cv2.imread(image_path)

    # 🚨 Check if image loaded
    if img is None:
        raise ValueError("Image not loaded. Check file format or path.")

    img = cv2.resize(img, (224,224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    index = np.argmax(prediction)

    return class_names[index]