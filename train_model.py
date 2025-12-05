import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import collections

DATA_DIR = "F:/coral_dataset"
IMG_SIZE = (128, 128)
BATCH_SIZE = 8
EPOCHS = 40   # ✅ Train longer

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=99,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=99,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("✅ Classes Found:", class_names)

with open("classes.txt", "w") as f:
    for c in class_names:
        f.write(c + "\n")

labels = np.concatenate([y.numpy() for x, y in train_ds])
counter = collections.Counter(labels)
total = sum(counter.values())

# ✅ EXTRA BOOST TO UNHEALTHY CLASS
class_weight = {
    0: total / counter[0],        # early_bleach
    1: total / counter[1],        # healthy_coral
    2: (total / counter[2]) * 2   # unhealthy_coral ✅ boosted
}

print("✅ Final Class Weights:", class_weight)

model = models.Sequential([
    layers.Rescaling(1./255, input_shape=IMG_SIZE + (3,)),

    layers.Conv2D(32, 3, activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(256, 3, activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),   # ✅ Reduced dropout

    layers.Dense(3, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0002),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight
)

model.save("coral_model.h5")
print("✅ FINAL MODEL TRAINED & SAVED SUCCESSFULLY")
