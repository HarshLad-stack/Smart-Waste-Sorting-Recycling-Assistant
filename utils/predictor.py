"""
utils/predictor.py — Inference module for Waste Classifier
===========================================================
Uses a Zero-Shot Image Classification pipeline via Transformers.
Model: openai/clip-vit-base-patch32
Zero-shot classification allows defining our own categories dynamically!
"""

import functools
from typing import Optional

import torch
from PIL import Image
from transformers import pipeline

# Hugging Face model ID for zero-shot image classification
HF_MODEL_ID = "openai/clip-vit-base-patch32"

# Our custom 12 classes spanning all types of waste (including organic)
TARGET_CLASSES = [
    "plastic",
    "paper",
    "metal",
    "glass",
    "cardboard",
    "trash",
    "organic waste",
    "clothes",
    "shoes",
    "batteries",
    "e-waste",
    "medical waste",
]


class WastePredictor:
    """
    Encapsulates model loading and inference for the waste classifier.
    Downloads the model from Hugging Face Hub on first use.

    Usage:
        predictor = WastePredictor()
        results = predictor.predict(pil_image, top_k=5)
        # returns: [{"class": "plastic", "confidence": 0.92}, ...]
    """

    @functools.cached_property
    def _pipeline(self):
        """Load and cache the zero-shot image classification pipeline."""
        print(f"[Predictor] Loading zero-shot pipeline from {HF_MODEL_ID}")
        # Automatically use GPU if available, else CPU
        device = 0 if torch.cuda.is_available() else -1
        return pipeline(
            "zero-shot-image-classification",
            model=HF_MODEL_ID,
            device=device,
        )

    def predict(self, image: Image.Image, top_k: int = 6) -> list:
        """
        Run zero-shot inference on a PIL image.

        Args:
            image: PIL.Image.Image — the uploaded image
            top_k: number of top results to return

        Returns:
            List of dicts sorted by confidence (descending):
            [{"class": "plastic", "confidence": 0.92}, ...]
        """
        image = image.convert("RGB")
        
        # Run pipeline
        preds = self._pipeline(image, candidate_labels=TARGET_CLASSES)
        
        # Pipeline returns list of dicts: [{'score': 0.99, 'label': 'organic waste'}, ...]
        # We remap 'label' -> 'class' and 'score' -> 'confidence' for compatibility with app.py
        results = [
            {
                "class": p["label"].replace(" waste", ""), # "organic waste" -> "organic"
                "confidence": p["score"]
            }
            for p in preds
        ]
        
        return results[:min(top_k, len(results))]

    @property
    def is_ready(self) -> bool:
        """
        Always True — model downloads automatically from Hugging Face Hub.
        """
        return True

