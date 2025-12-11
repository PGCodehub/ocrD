"""
API route handlers for OCR endpoints
"""
import io
import time
import logging
import asyncio
import numpy as np
from typing import Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from PIL import Image
import cv2

from models import OCRRequest, OCRResponse, TextDetection, BoundingBox
from utils import (
    base64_to_image, 
    image_to_base64, 
    draw_boxes_on_image,
    process_ocr
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Global variables (will be set from main app)
ocr_model = None
executor = None


def set_model(model):
    """Set the OCR model instance"""
    global ocr_model
    ocr_model = model


def set_executor(exec_instance):
    """Set the thread pool executor"""
    global executor
    executor = exec_instance


@router.get("/ping")
async def ping():
    """
    Health check endpoint
    
    Returns:
        Dict with status, model name, and version
    """
    return {
        "status": "OK",
        "model": "PaddleOCR-VL",
        "version": "1.0.0"
    }


@router.post("/ocr", response_model=OCRResponse)
async def ocr_endpoint(request: OCRRequest):
    """
    Process image with PaddleOCR-VL
    
    Args:
        request: OCRRequest containing base64 image and processing options
    
    Returns:
        OCRResponse with extracted text, detections, and optional annotated image
        
    Raises:
        HTTPException: If model not initialized or processing fails
    """
    try:
        if not ocr_model:
            raise HTTPException(
                status_code=503, 
                detail="Model not initialized"
            )
        
        # Decode image
        image_array = base64_to_image(request.image)
        
        start_time = time.time()
        
        # Process with OCR (run in thread pool to avoid blocking)
        result = await asyncio.get_event_loop().run_in_executor(
            executor,
            process_ocr,
            ocr_model,
            image_array,
            request.language,
            request.det,
            request.rec,
            request.cls
        )
        
        processing_time = time.time() - start_time
        
        if not result["success"]:
            raise HTTPException(
                status_code=500, 
                detail=result.get("error", "OCR processing failed")
            )
        
        # Convert detections to response format
        detections = [
            TextDetection(
                text=d["text"],
                confidence=d["confidence"],
                bounding_box=BoundingBox(**d["bounding_box"])
            )
            for d in result["detections"]
        ]
        
        # Optional: Generate annotated image
        annotated_image = None
        if request.return_image_with_boxes:
            annotated = draw_boxes_on_image(image_array, result["detections"])
            annotated_image = image_to_base64(annotated)
        
        return OCRResponse(
            success=True,
            text=result["text"],
            detections=detections,
            processing_time=processing_time,
            image_dimensions={
                "width": result["image_width"],
                "height": result["image_height"]
            },
            annotated_image=annotated_image
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Endpoint error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ocr/file")
async def ocr_file_endpoint(
    file: UploadFile = File(...),
    language: str = Form("en"),
    return_image_with_boxes: bool = Form(False)
):
    """
    Process image file with PaddleOCR-VL
    
    Args:
        file: Uploaded image file (JPEG, PNG)
        language: Language code for recognition (default: "en")
        return_image_with_boxes: Whether to return annotated image with boxes
        
    Returns:
        Dict with OCR results, detections, and optional annotated image
        
    Raises:
        HTTPException: If model not initialized or processing fails
    """
    try:
        if not ocr_model:
            raise HTTPException(
                status_code=503, 
                detail="Model not initialized"
            )
        
        # Read file
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image_array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        start_time = time.time()
        
        # Process with OCR
        result = await asyncio.get_event_loop().run_in_executor(
            executor,
            process_ocr,
            ocr_model,
            image_array,
            language,
            True,
            True,
            False
        )
        
        processing_time = time.time() - start_time
        
        if not result["success"]:
            raise HTTPException(
                status_code=500, 
                detail=result.get("error", "OCR processing failed")
            )
        
        # Build response
        response_data = {
            "success": True,
            "text": result["text"],
            "detections": result["detections"],
            "processing_time": processing_time,
            "image_dimensions": {
                "width": result["image_width"],
                "height": result["image_height"]
            }
        }
        
        # Optional: Add annotated image
        if return_image_with_boxes:
            annotated = draw_boxes_on_image(image_array, result["detections"])
            response_data["annotated_image"] = image_to_base64(annotated)
        
        return response_data
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File endpoint error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

