"""
OCR processing utilities for text detection and extraction
"""
import logging
from typing import List, Dict, Any
import numpy as np

logger = logging.getLogger(__name__)


def extract_bounding_boxes(ocr_result: List) -> List[Dict[str, Any]]:
    """
    Extract bounding boxes and text from PaddleOCR result
    
    PaddleOCR output format:
    [
        [[[x1,y1], [x2,y2], [x3,y3], [x4,y4]], ('text', confidence)],
        ...
    ]
    
    Coordinate order: upper-left, upper-right, lower-right, lower-left
    
    Args:
        ocr_result: Raw output from PaddleOCR
        
    Returns:
        List[Dict]: List of detections with text, confidence, and bounding boxes
    """
    detections = []
    
    if not ocr_result or not ocr_result[0]:
        return detections
    
    for detection in ocr_result[0]:
        # Extract coordinates (4 corner points)
        coords = detection[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        
        # Extract text and confidence
        text_info = detection[1]
        text = text_info[0]
        confidence = float(text_info[1])
        
        # Calculate bounding box from coordinates
        coords_array = np.array(coords, dtype=np.float32)
        x_coords = coords_array[:, 0]
        y_coords = coords_array[:, 1]
        
        x_min = float(np.min(x_coords))
        x_max = float(np.max(x_coords))
        y_min = float(np.min(y_coords))
        y_max = float(np.max(y_coords))
        
        detection_dict = {
            "text": text,
            "confidence": confidence,
            "bounding_box": {
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
                "coordinates": coords
            }
        }
        
        detections.append(detection_dict)
    
    return detections


def process_ocr(
    ocr_model,
    image_array: np.ndarray, 
    language: str, 
    det: bool, 
    rec: bool, 
    cls: bool
) -> Dict[str, Any]:
    """
    Process image with PaddleOCR
    
    Args:
        ocr_model: Initialized PaddleOCR model
        image_array: Image as numpy array
        language: Language code for recognition
        det: Enable text detection
        rec: Enable text recognition
        cls: Enable text classification (angle detection)
        
    Returns:
        Dict containing success status, extracted text, detections, and image dimensions
    """
    try:
        # Run OCR inference
        result = ocr_model.ocr(
            image_array,
            det=det,
            rec=rec,
            cls=cls
        )
        
        # Extract text and bounding boxes
        detections = extract_bounding_boxes(result)
        
        # Combine all text
        full_text = "\n".join([d["text"] for d in detections])
        
        return {
            "success": True,
            "text": full_text,
            "detections": detections,
            "image_height": image_array.shape[0],
            "image_width": image_array.shape[1]
        }
    
    except Exception as e:
        logger.error(f"OCR processing error: {str(e)}")
        return {
            "success": False,
            "text": "",
            "detections": [],
            "error": str(e),
            "image_height": image_array.shape[0],
            "image_width": image_array.shape[1]
        }

