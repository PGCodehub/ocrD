"""
Utility modules for image and OCR processing
"""
from .image_processing import base64_to_image, image_to_base64, draw_boxes_on_image
from .ocr_processing import extract_bounding_boxes, process_ocr

__all__ = [
    "base64_to_image",
    "image_to_base64",
    "draw_boxes_on_image",
    "extract_bounding_boxes",
    "process_ocr",
]

