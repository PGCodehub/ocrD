"""
Pydantic models for API request/response schemas
"""
from typing import List, Optional, Dict
from pydantic import BaseModel


class OCRRequest(BaseModel):
    """Request model for OCR processing"""
    image: Optional[str] = None  # Base64 encoded image
    image_url: Optional[str] = None  # URL to image
    language: str = "en"  # Language for recognition
    use_gpu: bool = True
    det: bool = True  # Enable text detection
    rec: bool = True  # Enable text recognition
    cls: bool = False  # Enable text classification (angle detection)
    return_image_with_boxes: bool = False  # Return annotated image


class BoundingBox(BaseModel):
    """Bounding box coordinates"""
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    coordinates: List[List[float]]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]


class TextDetection(BaseModel):
    """Individual text detection result"""
    text: str
    confidence: float
    bounding_box: BoundingBox


class OCRResponse(BaseModel):
    """Response model for OCR results"""
    success: bool
    text: str  # Full extracted text
    detections: List[TextDetection]
    processing_time: float
    image_dimensions: Dict[str, int]
    annotated_image: Optional[str] = None  # Base64 encoded

