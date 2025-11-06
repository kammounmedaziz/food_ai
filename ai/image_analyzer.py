"""Image analysis utilities for the AI Nutrition Assistant.

This module provides a GPU-aware BLIP-based image captioner and a small
helper that extracts probable food items from the generated caption.

Functions:
- extract_food_items(image) -> list[str]: returns likely food items detected in the image.
- get_caption(image) -> str: returns a descriptive caption for the image.

The implementation caches the processor/model in module-level globals so the
model is loaded only once.
"""
# Optional imports with fallbacks
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False
    print("⚠️ PyTorch not available - image analysis will use fallback methods")

try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    BlipProcessor = None
    BlipForConditionalGeneration = None
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ Transformers not available - image analysis will use fallback methods")

import re
from PIL import Image

processor = None
model = None
device = None

def _load_model():
    global processor, model, device
    if processor is not None and model is not None:
        return

    if not TRANSFORMERS_AVAILABLE or not TORCH_AVAILABLE:
        print("⚠️ BLIP model not available - using fallback caption method")
        processor = None
        model = None
        device = "cpu"
        return

    print("📥 Loading BLIP image captioning model...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"✅ BLIP model loaded on {device.upper()}")

def get_caption(image: Image.Image) -> str:
    """Return a short caption describing the image.

    Args:
        image: PIL Image

    Returns:
        caption (str)
    """
    _load_model()

    if processor is None or model is None:
        # Fallback: return basic description based on image properties
        width, height = image.size
        mode = image.mode
        return f"An image ({width}x{height}, {mode} format) that appears to contain food or a meal"

    # prepare inputs and run generation on the chosen device
    inputs = processor(image, return_tensors="pt")
    for k, v in inputs.items():
        inputs[k] = v.to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_length=64, num_beams=4)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption

def extract_food_items(image: Image.Image) -> list:
    """Extract probable food items from an image.

    The function uses the BLIP caption and then applies simple heuristics to
    pull out likely food item names (split on commas/and/with, remove filler).

    Returns a list of normalized item strings. If no items can be parsed, the
    full caption is returned as a single-item list.
    """
    caption = get_caption(image)
    # split on common separators
    parts = re.split(r",| and | with | containing | includes | on | in ", caption, flags=re.I)
    items = []
    for p in parts:
        p = p.strip()
        # remove leading determiners/quantities
        p = re.sub(r"^a |^an |^the |^[0-9]+\s+", "", p, flags=re.I)
        # skip very short or non-descriptive fragments
        if len(p) < 3:
            continue
        # remove trailing words that are clearly descriptors, keep core noun phrases
        p = re.sub(r"\b(on a plate|served|served with|garnished|topped)\b.*$", "", p, flags=re.I)
        p = p.strip(" .")
        if p:
            # normalize capitalization
            items.append(p.title())
    if not items:
        # fallback to the whole caption
        return [caption]
    # deduplicate while preserving order
    seen = set()
    deduped = []
    for it in items:
        if it.lower() not in seen:
            seen.add(it.lower())
            deduped.append(it)
    return deduped
