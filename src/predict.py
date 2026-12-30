"""Stage 9: predict one image with a saved model (also provides Grad-CAM).

    python src/predict.py path/to/image.jpg
"""
import argparse
import json
from pathlib import Path

import cv2
import keras
import numpy as np
import tensorflow as tf

from data_preprocessing import (MODELS_DIR, RESULTS_DIR, decode_image, normalize,
                                resize_image)

MODEL_FILES = {"cnn": "smoker_cnn.keras", "mobilenetv2": "smoker_mobilenetv2.keras"}
LAST_CONV = {"custom_cnn": "relu4", "mobilenetv2": "out_relu"}
LABELS = {0: "Not Smoking", 1: "Smoking"}


def default_model_path() -> Path:
    """The model with the lowest VALIDATION loss (the test set is not used to choose)."""
    info_file = RESULTS_DIR / "training_info.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
        for name in sorted(info, key=lambda n: info[n]["val_loss"]):
            path = MODELS_DIR / MODEL_FILES[name]
            if path.exists():
                return path
    for filename in MODEL_FILES.values():
        if (MODELS_DIR / filename).exists():
            return MODELS_DIR / filename
    raise FileNotFoundError("No trained model in models/. Run python src/train.py first.")


def load_model(path=None):
    return keras.models.load_model(path or default_model_path())


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """Exactly the training steps: RGB -> 224 x 224 -> 0-1, plus a batch dimension."""
    return normalize(resize_image(rgb))[np.newaxis]


def predict_rgb(model, rgb: np.ndarray) -> dict:
    probability = float(model.predict(preprocess(rgb), verbose=0)[0][0])
    index = int(probability >= 0.5)
    return {"label": LABELS[index], "index": index, "p_smoking": probability,
            "confidence": probability if index == 1 else 1.0 - probability}


def gradcam(model, rgb: np.ndarray):
    """Return (224 x 224 image, overlay) showing what supported the predicted class."""
    image = resize_image(rgb)
    output_layer = model.get_layer("prediction")
    grad_model = keras.Model(
        model.inputs[0],
        [model.get_layer(LAST_CONV[model.name]).output, output_layer.input])

    pixels = tf.convert_to_tensor(preprocess(rgb))
    with tf.GradientTape() as tape:
        tape.watch(pixels)          # needed so gradients exist even when layers are frozen
        conv, features = grad_model(pixels, training=False)
        # Use the value BEFORE the sigmoid: the sigmoid gradient is near 0 when confident.
        logit = tf.matmul(features, output_layer.kernel) + output_layer.bias
        score = logit[:, 0] if logit[0, 0] >= 0 else -logit[:, 0]
    gradients = tape.gradient(score, conv)

    weights = tf.reduce_mean(gradients, axis=(1, 2))            # importance of each filter
    heatmap = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0].numpy()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    heatmap = cv2.resize(heatmap.astype("float32"), image.shape[1::-1])
    colored = cv2.applyColorMap(np.uint8(255 * np.clip(heatmap, 0, 1)), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image, 0.6, colored, 0.4, 0)
    return image, overlay


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", help="path to a .keras file")
    args = parser.parse_args()
    try:
        picture = decode_image(Path(args.image).read_bytes())
        result = predict_rgb(load_model(args.model), picture)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}")
    print(f"Prediction: {result['label']}  (confidence {result['confidence']:.1%})")
