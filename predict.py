import tensorflow as tf
import numpy as np
import sys
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ✅ Load Trained Model
model = load_model("coral_model.h5")

# ✅ Load Class Names
with open("classes.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

print("✅ Loaded Classes:", class_names)

# ✅ Get Image Path
img_path = sys.argv[1]

# ✅ Load Image with CORRECT SIZE (128 × 128)
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0   # ✅ SAME normalization as training

# ✅ Predict
predictions = model.predict(img_array)[0]

# ✅ Print All Probabilities
print("\n🔍 Raw Prediction Probabilities:")
for i in range(len(class_names)):
    print(f"{class_names[i]} : {predictions[i] * 100:.2f} %")

# ✅ Final Result
predicted_index = np.argmax(predictions)
confidence = predictions[predicted_index] * 100
predicted_class = class_names[predicted_index]

print("\n✅ FINAL RESULT:")

if predicted_class == "healthy_coral":
    print("RESULT: TOTALLY HEALTHY CORAL ✅")
elif predicted_class == "early_bleach":
    print("RESULT: EARLY BLEACHING FOUND – CAN BE RECOVERED ⚠️")
else:
    print("RESULT: FULLY BLEACHED / UNHEALTHY CORAL ❌")

print(f"Confidence: {confidence:.2f} %")
