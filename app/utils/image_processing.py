import numpy as np
from PIL import Image
from typing import Tuple

def preprocess_image(image: Image.Image, target_shape: Tuple[int, ...]) -> np.ndarray:
    """
    Preprocess image to match model input requirements
    
    Args:
        image: PIL Image object
        target_shape: Expected input shape from model (batch, height, width, channels)
        
    Returns:
        Preprocessed numpy array ready for model inference
    """
    # Extract target dimensions
    expected_height = target_shape[1]
    expected_width = target_shape[2]
    
    print(f"🔄 Redimensionando a: {expected_width}x{expected_height}")
    
    # Resize to expected dimensions
    image = image.resize((expected_width, expected_height))
    image_array = np.array(image, dtype=np.float32)
    
    # Convert RGBA to RGB if necessary
    if len(image_array.shape) == 3 and image_array.shape[-1] == 4:
        image_array = image_array[:, :, :3]
    
    # Ensure RGB (3 channels)
    if len(image_array.shape) == 2:  # Grayscale
        image_array = np.stack([image_array] * 3, axis=-1)
    elif len(image_array.shape) == 3 and image_array.shape[-1] == 1:  # Single channel
        image_array = np.concatenate([image_array] * 3, axis=-1)
    
    # Normalize to [0, 1]
    image_array = image_array / 255.0
    
    # Add batch dimension [1, height, width, 3]
    image_array = np.expand_dims(image_array, axis=0)
    
    print(f"✅ Imagen preprocesada: {image_array.shape}")
    return image_array

def validate_image_format(image: Image.Image) -> bool:
    """
    Validate that image is in acceptable format
    
    Args:
        image: PIL Image object
        
    Returns:
        bool: True if format is acceptable
    """
    try:
        # Check if image can be converted to RGB
        rgb_image = image.convert('RGB')
        return True
    except Exception:
        return False

def get_image_info(image: Image.Image) -> dict:
    """
    Get basic information about the image
    
    Args:
        image: PIL Image object
        
    Returns:
        Dictionary with image information
    """
    return {
        "size": image.size,
        "mode": image.mode,
        "format": image.format
    }
