"""
train.py — Waste Classification CNN Training Pipeline
======================================================
Uses EfficientNetB0 (ImageNet pretrained) as backbone with a custom classification head.
Two-phase training:
  Phase 1 — Train head with frozen backbone
  Phase 2 — Fine-tune top 30 backbone layers at lower LR

Dataset expected at: dataset/<class_name>/image.jpg  (ImageFolder format)

Usage:
    python train.py --data_dir dataset --epochs_phase1 20 --epochs_phase2 30 --batch_size 32
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend — no display needed
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ── Constants ──────────────────────────────────────────────────────────────────
IMG_SIZE    = 224          # EfficientNetB0 native input size
MODEL_DIR   = "model"
MODEL_PATH  = os.path.join(MODEL_DIR, "waste_classifier.keras")
LABELS_PATH = os.path.join(MODEL_DIR, "class_names.json")
HISTORY_IMG = os.path.join(MODEL_DIR, "training_history.png")


# ── Argument Parsing ───────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Train Waste Classifier")
    p.add_argument("--data_dir",       default="dataset",  help="Root dataset directory")
    p.add_argument("--epochs_phase1",  type=int, default=20)
    p.add_argument("--epochs_phase2",  type=int, default=30)
    p.add_argument("--batch_size",     type=int, default=32)
    p.add_argument("--val_split",      type=float, default=0.2)
    p.add_argument("--img_size",       type=int, default=IMG_SIZE)
    return p.parse_args()


# ── Dataset Loading ─────────────────────────────────────────────────────────────
def load_datasets(data_dir: str, img_size: int, batch_size: int, val_split: float):
    """Load train/val splits from ImageFolder structure using tf.keras utilities."""
    common_kwargs = dict(
        directory       = data_dir,
        image_size      = (img_size, img_size),
        batch_size      = batch_size,
        seed            = SEED,
        validation_split= val_split,
        color_mode      = "rgb",
        label_mode      = "categorical",
    )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        subset="training", **common_kwargs
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        subset="validation", **common_kwargs
    )

    class_names = train_ds.class_names
    print(f"[INFO] Found {len(class_names)} classes: {class_names}")

    # Performance: prefetch + cache validation set in memory
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds   = val_ds.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names


# ── Augmentation Layer ──────────────────────────────────────────────────────────
def build_augmentation():
    """Keras preprocessing layers — run on GPU, baked into the model graph."""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.10),
        layers.RandomBrightness(0.10),
    ], name="augmentation")


# ── Model Architecture ──────────────────────────────────────────────────────────
def build_model(num_classes: int, img_size: int) -> keras.Model:
    """
    EfficientNetB0 backbone + classification head.
    EfficientNet expects pixel values in [0, 255]; its preprocessing is built-in.
    """
    inputs = keras.Input(shape=(img_size, img_size, 3), name="input_image")

    # Augmentation (only active during training via training=True flag)
    aug    = build_augmentation()(inputs)

    # Backbone — pretrained, frozen initially
    backbone = keras.applications.EfficientNetB0(
        include_top   = False,
        weights       = "imagenet",
        input_tensor  = aug,
        pooling       = None,
    )
    backbone.trainable = False  # Phase 1: frozen

    x = backbone.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu", name="fc1")(x)
    x = layers.Dropout(0.4, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="WasteClassifier")
    return model, backbone


# ── Callbacks ───────────────────────────────────────────────────────────────────
def get_callbacks(phase: int):
    return [
        callbacks.ModelCheckpoint(
            filepath        = MODEL_PATH,
            monitor         = "val_accuracy",
            save_best_only  = True,
            verbose         = 1,
        ),
        callbacks.EarlyStopping(
            monitor   = "val_accuracy",
            patience  = 7,
            restore_best_weights = True,
            verbose   = 1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.4,
            patience = 3,
            min_lr   = 1e-7,
            verbose  = 1,
        ),
        callbacks.TensorBoard(log_dir=f"logs/phase{phase}", histogram_freq=0),
    ]


# ── Plot Training History ───────────────────────────────────────────────────────
def plot_history(h1, h2=None):
    """Save combined training curves from both phases."""
    acc  = h1.history["accuracy"]
    vacc = h1.history["val_accuracy"]
    loss  = h1.history["loss"]
    vloss = h1.history["val_loss"]

    if h2:
        acc   += h2.history["accuracy"]
        vacc  += h2.history["val_accuracy"]
        loss  += h2.history["loss"]
        vloss += h2.history["val_loss"]

    epochs = range(1, len(acc) + 1)
    phase1_end = len(h1.history["accuracy"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Waste Classifier — Training History", fontsize=14)

    for ax, train_vals, val_vals, title in zip(
        axes,
        [acc, loss], [vacc, vloss],
        ["Accuracy", "Loss"]
    ):
        ax.plot(epochs, train_vals, "b-o", markersize=3, label="Train")
        ax.plot(epochs, val_vals,   "r-o", markersize=3, label="Val")
        ax.axvline(phase1_end, color="gray", linestyle="--", label="Fine-tune start")
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend()

    plt.tight_layout()
    plt.savefig(HISTORY_IMG, dpi=150)
    print(f"[INFO] Training curves saved → {HISTORY_IMG}")


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Validate dataset directory
    if not os.path.isdir(args.data_dir):
        print(f"[ERROR] Dataset directory '{args.data_dir}' not found.")
        print("        Download Garbage Classification V2 and extract it there.")
        sys.exit(1)

    # ── Load data ──────────────────────────────────────────────────────────────
    train_ds, val_ds, class_names = load_datasets(
        args.data_dir, args.img_size, args.batch_size, args.val_split
    )

    # Save class names
    with open(LABELS_PATH, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"[INFO] Class names saved → {LABELS_PATH}")

    # ── Build model ────────────────────────────────────────────────────────────
    model, backbone = build_model(len(class_names), args.img_size)
    model.compile(
        optimizer = keras.optimizers.Adam(learning_rate=1e-3),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"],
    )
    model.summary(show_trainable=True)

    # ── Phase 1: Train head only ───────────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 1 — Training classification head (backbone frozen)")
    print("="*60)
    history1 = model.fit(
        train_ds,
        validation_data = val_ds,
        epochs          = args.epochs_phase1,
        callbacks       = get_callbacks(1),
    )

    # ── Phase 2: Fine-tune top 30 backbone layers ──────────────────────────────
    print("\n" + "="*60)
    print("PHASE 2 — Fine-tuning top 30 backbone layers")
    print("="*60)

    backbone.trainable = True
    # Freeze all except the last 30 layers of the backbone
    for layer in backbone.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer = keras.optimizers.Adam(learning_rate=1e-4),  # 10× lower LR
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"],
    )

    history2 = model.fit(
        train_ds,
        validation_data = val_ds,
        epochs          = args.epochs_phase2,
        callbacks       = get_callbacks(2),
    )

    # ── Evaluate & Save ────────────────────────────────────────────────────────
    print("\n[INFO] Final evaluation on validation set:")
    loss, acc = model.evaluate(val_ds, verbose=1)
    print(f"  Val Loss     : {loss:.4f}")
    print(f"  Val Accuracy : {acc:.4f}  ({acc*100:.2f}%)")

    model.save(MODEL_PATH)
    print(f"\n[INFO] Model saved → {MODEL_PATH}")

    plot_history(history1, history2)
    print("\n[DONE] Training complete.")


if __name__ == "__main__":
    main()
