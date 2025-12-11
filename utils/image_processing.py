"""
Image processing utilities for conversion and annotation
"""
import io
import base64
import logging
from typing import List, Dict
import numpy as np
import cv2
from PIL import Image
from fastapi import HTTPException

from config import settings

logger = logging.getLogger(__name__)


def base64_to_image(base64_str: str) -> np.ndarray:
    """
    Convert base64 string to numpy array
    
    Args:
        base64_str: Base64 encoded image string
        
    Returns:
        np.ndarray: Image as numpy array in BGR format
        
    Raises:
        HTTPException: If image decoding fails
    """
    try:
        image_data = base64.b64decode(base64_str)
        image = Image.open(io.BytesIO(image_data))
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    except Exception as e:
        logger.error(f"Error decoding image: {str(e)}")
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid image format: {str(e)}"
        )


def image_to_base64(image_array: np.ndarray) -> str:
    """
    Convert numpy array to base64 string
    
    Args:
        image_array: Image as numpy array in BGR format
        
    Returns:
        str: Base64 encoded image string
    """
    try:
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        
        # Encode to base64
        buffered = io.BytesIO()
        pil_image.save(buffered, format="JPEG", quality=settings.IMAGE_QUALITY)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return img_str
    except Exception as e:
        logger.error(f"Error encoding image: {str(e)}")
        return ""


def draw_boxes_on_image(
    image_array: np.ndarray, 
    detections: List[Dict]
) -> np.ndarray:
    """
    Draw bounding boxes and labels on image
    
    Args:
        image_array: Original image as numpy array
        detections: List of detection dictionaries with bounding_box, text, and confidence
        
    Returns:
        np.ndarray: Annotated image with bounding boxes
    """
    annotated = image_array.copy()
    
    for detection in detections:
        bbox = detection["bounding_box"]
        coords = np.array(bbox["coordinates"], dtype=np.int32)
        
        # Draw rectangle
        cv2.polylines(annotated, [coords], True, (0, 255, 0), 2)
        
        # Add text label
        text = detection["text"]
        conf = detection["confidence"]
        label = f"{text} ({conf:.2f})"
        
        # Put text at top-left corner
        cv2.putText(
            annotated, 
            label,
            tuple(coords[0]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, 
            (0, 255, 0), 
            1
        )
    
    return annotated

