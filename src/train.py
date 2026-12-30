"""Stages 4-6: build and train the custom CNN and MobileNetV2.

    python src/train.py                  # both models
    python src/train.py --model cnn      # only the custom CNN
"""
import argparse
import json
import platform
import time

import keras
import tensorflow as tf
from keras import layers

from data_preprocessing import IMG_SIZE, MODELS_DIR, RESULTS_DIR, SEED, load_split

BATCH_SIZE = 32
CNN_EPOCHS = 30
HEAD_EPOCHS, FINE_TUNE_EPOCHS = 10, 15            # MobileNetV2: at most 25 in total
MODEL_FILES = {"cnn": MODELS_DIR / "smoker_cnn.keras",
               "mobilenetv2": MODELS_DIR / "smoker_mobilenetv2.keras"}


def make_augmenter():
    """Random changes used on TRAINING images only, to reduce overfitting."""
    return keras.Sequential([
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(0.05, seed=SEED),                 # about +/- 18 degrees
        layers.RandomZoom(0.10, seed=SEED),
        layers.RandomTranslation(0.05, 0.05, seed=SEED),
        layers.RandomBrightness(0.15, value_range=(0.0, 1.0), seed=SEED),
    ], name="augmentation")


def make_tf_dataset(images, labels, training=False):
    """Batches of 0-1 images. Augmentation is applied only when training=True."""
    data = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        data = data.shuffle(len(images), seed=SEED, reshuffle_each_iteration=True)
    data = data.batch(BATCH_SIZE)
    data = data.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
    if training:
        augmenter = make_augmenter()
        data = data.map(lambda x, y: (tf.clip_by_value(augmenter(x, training=True), 0.0, 1.0), y))
    return data.prefetch(tf.data.AUTOTUNE)


def build_cnn():
    """A small CNN trained from scratch. Input: 224 x 224 x 3 with values 0-1."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = inputs
    for number, filters in enumerate((32, 64, 128, 128), 1):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{number}")(x)
        x = layers.BatchNormalization()(x)                      # stabilises training
        x = layers.ReLU(name=f"relu{number}")(x)                # non-linearity
        x = layers.MaxPooling2D()(x)                            # halves height and width
    x = layers.GlobalAveragePooling2D()(x)                      # one number per filter
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5, seed=SEED)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x)   # P(Smoking)
    return keras.Model(inputs, outputs, name="custom_cnn")


def build_mobilenetv2():
    """MobileNetV2 pre-trained on ImageNet with a new binary classification head."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    # MobileNetV2 expects -1..1. Doing this inside the model keeps prediction identical.
    scaled = layers.Rescaling(2.0, offset=-1.0)(inputs)
    base = keras.applications.MobileNetV2(
        input_tensor=scaled, include_top=False, weights="imagenet")
    for layer in base.layers:                                 # freeze ImageNet weights
        layer.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3, seed=SEED)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2"), base


def fit(model, train_data, val_data, epochs, lr, path, best_so_far=None):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.BinaryCrossentropy(), metrics=["accuracy"])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True,
                                        initial_value_threshold=best_so_far),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
    ]
    history = model.fit(train_data, validation_data=val_data, epochs=epochs, callbacks=callbacks)
    return history.history


def _update_json(path, key, value):
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=2))


def train_model(name: str):
    """Train one model, keep its best version and record history and time."""
    keras.utils.set_random_seed(SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    x_train, y_train, _ = load_split("train")
    x_val, y_val, _ = load_split("val")
    train_data = make_tf_dataset(x_train, y_train, training=True)
    val_data = make_tf_dataset(x_val, y_val)
    path = MODEL_FILES[name]

    start = time.time()
    if name == "cnn":
        model = build_cnn()
        model.summary()
        history = fit(model, train_data, val_data, CNN_EPOCHS, 1e-3, path)
    else:
        model, base = build_mobilenetv2()
        print("Phase 1: training only the new classification head")
        history = fit(model, train_data, val_data, HEAD_EPOCHS, 1e-3, path)
        print("Phase 2: fine-tuning the last 30 layers with a small learning rate")
        for layer in base.layers[-30:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True
        more = fit(model, train_data, val_data, FINE_TUNE_EPOCHS, 1e-5, path,
                   best_so_far=min(history["val_loss"]))
        history = {k: history[k] + more[k] for k in history}
    seconds = time.time() - start

    best = keras.models.load_model(path)                        # best checkpoint on disk
    val_loss, val_accuracy = best.evaluate(val_data, verbose=0)

    history = {k: [float(v) for v in values] for k, values in history.items()}
    (RESULTS_DIR / f"history_{name}.json").write_text(json.dumps(history, indent=2))
    _update_json(RESULTS_DIR / "training_info.json", name, {
        "seconds": seconds, "epochs_run": len(history["loss"]),
        "val_loss": float(val_loss), "val_accuracy": float(val_accuracy),
        "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU"})
    (RESULTS_DIR / "environment.txt").write_text(
        f"python {platform.python_version()}\ntensorflow {tf.__version__}\nkeras {keras.__version__}\n")
    print(f"Saved {path.name}: validation accuracy {val_accuracy:.4f}, {seconds:.0f} s")
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "mobilenetv2", "both"], default="both")
    choice = parser.parse_args().model
    for model_name in (["cnn", "mobilenetv2"] if choice == "both" else [choice]):
        train_model(model_name)
