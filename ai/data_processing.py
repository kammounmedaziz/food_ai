"""
Data Processing Module for AI Nutrition Assistant
===============================================

This module handles the cleaning, transformation, and preparation of data
before it reaches the AI models. It's designed for mobile app integration
where raw data (text, images, numbers) needs preprocessing for efficiency,
accuracy, and security.

DATA PROCESSING PIPELINE OVERVIEW:
=================================

1. INPUT VALIDATION
   - Check data types and required fields
   - Validate data ranges and formats
   - Handle missing or corrupted data

2. DATA CLEANING
   - Remove noise and irrelevant information
   - Normalize formats (e.g., lowercase text, standardize images)
   - Filter out harmful or invalid content

3. TRANSFORMATION
   - Convert data to model-compatible formats
   - Apply mathematical transformations (normalization, scaling)
   - Extract relevant features

4. PREPARATION FOR AI CONSUMPTION
   - Tokenize text for language models
   - Resize/normalize images for vision models
   - Format data structures for API calls

SUPPORTED DATA TYPES:
- Text: User inputs, descriptions, health conditions
- Images: Meal photos, food items
- Numerical: Age, measurements, quantities
- Categorical: Fitness goals, health conditions

USAGE EXAMPLES:
===============

# Process text input
processor = DataProcessor()
text_data = processor.process_text("I want healthy recipes!")

# Process image
image_data = processor.process_image("meal.jpg")

# Process numerical data
age_data = processor.process_numerical(25)

# Process mobile app data (combined)
mobile_data = processor.prepare_for_mobile({
    "text": "Analyze this meal",
    "image": image_file,
    "numerical": 30
})
"""

import re
from PIL import Image
import numpy as np
from typing import Dict, Any, Union, Optional, Tuple

# Optional imports with fallbacks
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False
    print("⚠️ PyTorch not available - using CPU-only processing")

try:
    from transformers import AutoTokenizer, AutoFeatureExtractor
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    AutoTokenizer = None
    AutoFeatureExtractor = None
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ Transformers not available - using basic processing")


class DataProcessor:
    """
    Centralized data processing class for AI model inputs.

    Handles preprocessing for text, images, and numerical data with
    validation, cleaning, transformation, and preparation steps.
    """

    def __init__(self, text_model: str = "Qwen/Qwen1.5-7B-Instruct",
                 vision_model: str = "Salesforce/blip-image-captioning-base"):
        """
        Initialize the data processor with model-specific tokenizers and processors.

        Args:
            text_model: HuggingFace model name for text processing
            vision_model: HuggingFace model name for image processing
        """
        print("🔧 Initializing Data Processor...")

        self.text_tokenizer = None
        self.image_processor = None

        if TRANSFORMERS_AVAILABLE:
            try:
                # Initialize text tokenizer for LLM
                self.text_tokenizer = AutoTokenizer.from_pretrained(text_model)
                print("✅ Text tokenizer loaded")

                # Initialize image processor for vision models
                self.image_processor = AutoFeatureExtractor.from_pretrained(vision_model)
                print("✅ Image processor loaded")

            except Exception as e:
                print(f"⚠️ Warning: Could not load model processors: {e}")
                print("Using fallback processing methods")
        else:
            print("ℹ️ Transformers library not available - using basic processing")

    def process_text(self, text: str, max_length: int = 512,
                    clean_punctuation: bool = True) -> Dict[str, Any]:
        """
        Process text data for AI model consumption.

        PREPROCESSING STEPS:
        ===================
        1. VALIDATION: Check if text exists and is valid
        2. CLEANING: Remove punctuation, normalize whitespace, lowercase
        3. SAFETY CHECK: Filter harmful content
        4. TOKENIZATION: Convert to model-ready tokens (if tokenizer available)
        5. FORMATTING: Prepare for LLM input

        Args:
            text: Raw text input from user
            max_length: Maximum token length for processing
            clean_punctuation: Whether to remove punctuation

        Returns:
            Dict containing processed text data

        Raises:
            ValueError: If text is invalid or contains harmful content
        """
        print(f"📝 Processing text input: {text[:50]}...")

        # Step 1: Input Validation
        if not text or not isinstance(text, str):
            raise ValueError("Text input is required and must be a string.")

        if len(text.strip()) == 0:
            raise ValueError("Text input cannot be empty.")

        if len(text) > 10000:  # Reasonable limit for mobile inputs
            raise ValueError("Text input too long. Maximum 10,000 characters.")

        # Step 2: Data Cleaning
        cleaned_text = text.strip()

        if clean_punctuation:
            # Remove punctuation but keep basic structure
            cleaned_text = re.sub(r'[^\w\s]', '', cleaned_text)

        # Normalize whitespace
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text)

        # Convert to lowercase for consistency
        cleaned_text = cleaned_text.lower()

        # Step 3: Safety Filtering
        harmful_patterns = [
            r'\b(harm|kill|die|suicide)\b',
            r'\b(drug|illegal|weapon)\b',
            r'\b(hate|racist|offensive)\b'
        ]

        for pattern in harmful_patterns:
            if re.search(pattern, cleaned_text, re.IGNORECASE):
                raise ValueError("Input contains potentially harmful content. Please rephrase.")

        # Step 4: Tokenization (if available)
        tokens = None
        if self.text_tokenizer:
            try:
                tokens = self.text_tokenizer(
                    cleaned_text,
                    max_length=max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                )
            except Exception as e:
                print(f"⚠️ Tokenization failed: {e}")

        # Step 5: Prepare output
        processed_data = {
            "original_text": text,
            "cleaned_text": cleaned_text,
            "length": len(cleaned_text),
            "word_count": len(cleaned_text.split()),
            "tokens": tokens,
            "processing_steps": [
                "validation",
                "cleaning",
                "safety_filter",
                "tokenization"
            ]
        }

        print(f"✅ Text processed: {len(cleaned_text)} chars, {processed_data['word_count']} words")
        return processed_data

    def process_image(self, image_input: Union[str, Image.Image],
                     target_size: Tuple[int, int] = (224, 224),
                     normalize: bool = True) -> Dict[str, Any]:
        """
        Process image data for vision model consumption.

        PREPROCESSING STEPS:
        ===================
        1. LOADING: Load image from file path or PIL object
        2. VALIDATION: Check image format, size, and quality
        3. RESIZING: Standardize to target dimensions
        4. NORMALIZATION: Apply model-specific normalization
        5. FEATURE EXTRACTION: Convert to tensor format
        6. FORMATTING: Prepare for vision model input

        Args:
            image_input: File path (str) or PIL Image object
            target_size: Target dimensions (width, height)
            normalize: Whether to apply normalization

        Returns:
            Dict containing processed image data

        Raises:
            ValueError: If image is invalid or cannot be processed
        """
        print(f"🖼️ Processing image input...")

        # Step 1: Load Image
        try:
            if isinstance(image_input, str):
                # Load from file path
                image = Image.open(image_input)
                print(f"✅ Loaded image from file: {image_input}")
            elif isinstance(image_input, Image.Image):
                # Already a PIL image
                image = image_input
                print("✅ Using provided PIL image")
            else:
                raise ValueError("Image input must be a file path (str) or PIL Image object.")
        except Exception as e:
            raise ValueError(f"Could not load image: {e}")

        # Step 2: Validation
        if image.mode not in ['RGB', 'RGBA', 'L']:
            # Convert to RGB if needed
            image = image.convert('RGB')
            print("🔄 Converted image to RGB format")

        width, height = image.size
        if width < 32 or height < 32:
            raise ValueError(f"Image too small: {width}x{height}. Minimum 32x32 pixels.")

        if width > 4096 or height > 4096:
            raise ValueError(f"Image too large: {width}x{height}. Maximum 4096x4096 pixels.")

        # Step 3: Resizing
        if (width, height) != target_size:
            original_size = (width, height)
            image = image.resize(target_size, Image.Resampling.LANCZOS)
            print(f"📏 Resized from {original_size} to {target_size}")

        # Step 4: Normalization & Feature Extraction
        processed_tensor = None
        if self.image_processor and normalize:
            try:
                inputs = self.image_processor(images=image, return_tensors="pt")
                processed_tensor = inputs["pixel_values"]
                print("🔢 Applied model-specific normalization")
            except Exception as e:
                print(f"⚠️ Feature extraction failed: {e}")

        # Step 5: Prepare output
        processed_data = {
            "original_image": image,
            "processed_tensor": processed_tensor,
            "metadata": {
                "original_size": (width, height),
                "target_size": target_size,
                "format": image.mode,
                "normalized": normalize
            },
            "processing_steps": [
                "loading",
                "validation",
                "resizing",
                "normalization",
                "feature_extraction"
            ]
        }

        print(f"✅ Image processed: {target_size}, format: {image.mode}")
        return processed_data

    def process_numerical(self, value: Union[int, float],
                         min_val: float = 0, max_val: float = 120,
                         normalize: bool = True) -> Dict[str, Any]:
        """
        Process numerical data (e.g., age, measurements).

        PREPROCESSING STEPS:
        ===================
        1. TYPE VALIDATION: Ensure numeric input
        2. RANGE CHECKING: Validate against min/max bounds
        3. OUTLIER DETECTION: Flag unusual values
        4. NORMALIZATION: Scale to 0-1 range if enabled
        5. FORMATTING: Prepare for model input

        Args:
            value: Numerical input (age, weight, etc.)
            min_val: Minimum allowed value
            max_val: Maximum allowed value
            normalize: Whether to normalize to 0-1 range

        Returns:
            Dict containing processed numerical data

        Raises:
            ValueError: If value is out of range or invalid
        """
        print(f"🔢 Processing numerical input: {value}")

        # Step 1: Type Validation
        if not isinstance(value, (int, float)):
            raise ValueError(f"Input must be numeric. Got: {type(value)}")

        if np.isnan(value) or np.isinf(value):
            raise ValueError("Input cannot be NaN or infinite.")

        # Step 2: Range Checking
        if value < min_val or value > max_val:
            raise ValueError(f"Value {value} out of range [{min_val}, {max_val}]")

        # Step 3: Outlier Detection (simple statistical check)
        # For age/health data, flag extreme values
        if min_val == 0 and max_val == 120:  # Assuming age range
            if value < 10 or value > 100:
                print(f"⚠️ Warning: Age {value} is unusual. Please verify.")

        # Step 4: Normalization
        normalized_value = value
        if normalize and (max_val > min_val):
            normalized_value = (value - min_val) / (max_val - min_val)
            print(".3f")

        # Step 5: Prepare output
        processed_data = {
            "original": value,
            "normalized": normalized_value,
            "range": (min_val, max_val),
            "normalized_flag": normalize,
            "processing_steps": [
                "type_validation",
                "range_checking",
                "outlier_detection",
                "normalization"
            ]
        }

        print(f"✅ Numerical value processed: {value} -> {normalized_value:.3f}")
        return processed_data

    def prepare_for_mobile(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Unified processing method for mobile app data payloads.

        MOBILE DATA FLOW:
        ================
        1. RECEIVE: Raw data from mobile app (JSON/text + image + numbers)
        2. PROCESS: Apply appropriate preprocessing per data type
        3. VALIDATE: Ensure all required fields are processed
        4. FORMAT: Structure for AI model consumption
        5. RETURN: Processed data ready for AI modules

        Expected input format:
        {
            "text": "User description",
            "image": "base64_string_or_file_path",
            "numerical": 25,  # e.g., age
            "categorical": "beginner"  # optional
        }

        Args:
            data: Dictionary containing mobile app data

        Returns:
            Dictionary with processed data for each type
        """
        print("📱 Processing mobile app data payload...")

        processed = {}
        errors = []

        # Process text data
        if "text" in data:
            try:
                processed["text"] = self.process_text(data["text"])
                print("✅ Text data processed")
            except Exception as e:
                errors.append(f"Text processing failed: {e}")

        # Process image data
        if "image" in data:
            try:
                processed["image"] = self.process_image(data["image"])
                print("✅ Image data processed")
            except Exception as e:
                errors.append(f"Image processing failed: {e}")

        # Process numerical data
        if "numerical" in data:
            try:
                processed["numerical"] = self.process_numerical(data["numerical"])
                print("✅ Numerical data processed")
            except Exception as e:
                errors.append(f"Numerical processing failed: {e}")

        # Handle categorical data (future extension)
        if "categorical" in data:
            processed["categorical"] = {
                "original": data["categorical"],
                "processed": data["categorical"].lower().strip()
            }

        # Summary
        processed["summary"] = {
            "total_fields": len(data),
            "processed_fields": len(processed) - 1,  # Exclude summary
            "errors": errors,
            "success_rate": (len(processed) - 1) / len(data) if data else 0
        }

        if errors:
            print(f"⚠️ Processing completed with {len(errors)} errors")
        else:
            print("✅ All data processed successfully")

        return processed

    def get_processing_stats(self) -> Dict[str, Any]:
        """
        Get statistics about data processing operations.

        Returns:
            Dictionary with processing statistics
        """
        return {
            "models_loaded": {
                "text_tokenizer": self.text_tokenizer is not None,
                "image_processor": self.image_processor is not None
            },
            "supported_operations": [
                "text_processing",
                "image_processing",
                "numerical_processing",
                "mobile_data_preparation"
            ],
            "data_types": ["text", "image", "numerical", "categorical"],
            "safety_features": ["harmful_content_filter", "input_validation", "range_checking"]
        }


# Example usage and testing functions
if __name__ == "__main__":
    # Initialize processor
    processor = DataProcessor()

    # Test text processing
    print("\n=== TEXT PROCESSING TEST ===")
    test_text = "I want to eat healthy meals with lots of vegetables!!!"
    result = processor.process_text(test_text)
    print(f"Original: {result['original_text']}")
    print(f"Cleaned: {result['cleaned_text']}")

    # Test numerical processing
    print("\n=== NUMERICAL PROCESSING TEST ===")
    test_age = 25
    result = processor.process_numerical(test_age)
    print(f"Original: {result['original']}")
    print(f"Normalized: {result['normalized']}")

    # Test mobile data processing
    print("\n=== MOBILE DATA PROCESSING TEST ===")
    mobile_data = {
        "text": "Analyze my breakfast",
        "numerical": 30
    }
    result = processor.prepare_for_mobile(mobile_data)
    print(f"Processed fields: {result['summary']['processed_fields']}")

    # Show processing stats
    print("\n=== PROCESSING STATISTICS ===")
    stats = processor.get_processing_stats()
    print(f"Models loaded: {stats['models_loaded']}")
    print(f"Supported operations: {stats['supported_operations']}")