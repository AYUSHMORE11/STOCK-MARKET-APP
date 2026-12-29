# STEP 2: python train.py   (makes pattern_cnn.keras)
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import Sequential, layers, callbacks
from patterns import names

tf.keras.utils.set_random_seed(42)

# 1. LOAD THE PICTURES
data = np.load("dataset.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]
print("Learning:", len(X_train), " Checking:", len(X_val), " Exam:", len(X_test))

# 2. BUILD THE CNN
cnn = Sequential([layers.Input(shape=(96, 40, 3)), layers.Rescaling(1 / 255)])
for filters in [32, 64, 128]:
    cnn.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
    cnn.add(layers.BatchNormalization())
    cnn.add(layers.MaxPooling2D(2))
cnn.add(layers.Flatten())
cnn.add(layers.Dense(128, activation="relu"))
cnn.add(layers.Dropout(0.4))
cnn.add(layers.Dense(8, activation="softmax"))
cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# 3. TRAIN 

stop = [callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
        callbacks.EarlyStopping(patience=6, restore_best_weights=True)]
cnn.fit(X_train, y_train, validation_data=(X_val, y_val), 
        epochs=40, batch_size=64, callbacks=stop, verbose=2)

# 4. EXAM ON THE NEWEST DATA (real mix of patterns)
predicted = np.argmax(cnn.predict(X_test, batch_size=256, verbose=0), axis=1)
print("\nAccuracy:", round(float(np.mean(predicted == y_test)) * 100, 1), "%")
print(classification_report(y_test, predicted, labels=list(range(8)),
                            target_names=names, zero_division=0))
print("Confusion matrix (rows = true, columns = CNN):")
print(confusion_matrix(y_test, predicted, labels=list(range(8))))

# 5. SAVE
cnn.save("pattern_cnn.keras")
print("Saved pattern_cnn.keras")