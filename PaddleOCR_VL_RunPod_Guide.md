# Complete Guide: Deploying PaddleOCR-VL on RunPod Serverless with FastAPI

## Table of Contents
1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Project Structure](#project-structure)
4. [Implementation](#implementation)
5. [Response Format](#response-format)
6. [Deployment to RunPod](#deployment-to-runpod)
7. [Testing](#testing)
8. [Cost Optimization](#cost-optimization)
9. [Troubleshooting](#troubleshooting)

---

## Overview

This guide provides a complete implementation for deploying **PaddleOCR-VL** (a 0.9B parameter vision-language model) on RunPod Serverless with:
- **FastAPI** for REST API endpoints
- **Base64 image/document encoding** for flexible input
- **Bounding box coordinates** extraction alongside text recognition
- **Optimized inference** with Flash Attention 2
- **Cost-effective serverless scaling**

### Key Capabilities
- Multi-language OCR (80+ languages supported)
- Bounding box coordinates for each detected text region
- Document and image input support
- Per-request billing (no idle costs)
- Auto-scaling based on demand

---

## Prerequisites

### Local Development
- Python 3.9+
- Docker installed
- RunPod account with API key
- Basic understanding of FastAPI and Docker

### Hardware Requirements
- **Minimum**: 8GB GPU VRAM (RTX 4000 / L4)
- **Recommended**: 16GB+ VRAM (A5000, RTX 4080, A6000)
- **Model Size**: ~3.6GB in FP16, ~1.8GB in INT8

### Required Libraries
```bash
pip install fastapi
pip install uvicorn
pip install pillow
pip install numpy
pip install paddleocr
pip install opencv-python
pip install pydantic
pip install python-multipart
pip install aiofiles
```

---

## Project Structure

```
paddleocr-runpod/
├── app.py                  # FastAPI application
├── Dockerfile              # Docker container definition
├── requirements.txt        # Python dependencies
├── test_api.py            # Local testing script
└── README.md              # Documentation
```

---

## Implementation

### 1. FastAPI Application (`app.py`)

```python
import os
import io
import base64
import logging
import numpy as np
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import cv2
from PIL import Image
import asyncio
from concurrent.futures import ThreadPoolExecutor

# Initialize logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import PaddleOCR
try:
    from paddleocr import PaddleOCRVL
    logger.info("PaddleOCR imported successfully")
except ImportError:
    logger.error("Failed to import PaddleOCR")
    raise

# Initialize FastAPI app
app = FastAPI(title="PaddleOCR-VL API", version="1.0.0")

# Initialize PaddleOCR model globally (loaded once on startup)
ocr_model = None
executor = ThreadPoolExecutor(max_workers=2)

class OCRRequest(BaseModel):
    """Request model for OCR processing"""
    image: str  # Base64 encoded image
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

@app.on_event("startup")
async def startup_event():
    """Initialize model on startup"""
    global ocr_model
    try:
        logger.info("Initializing PaddleOCR-VL model...")
        # Use VL (Vision-Language) model for better understanding
        ocr_model = PaddleOCRVL(use_gpu=True)
        logger.info("PaddleOCR-VL model initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize model: {str(e)}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    global ocr_model
    if ocr_model:
        ocr_model = None
        logger.info("Model unloaded")

def extract_bounding_boxes(ocr_result: List) -> List[Dict[str, Any]]:
    """
    Extract bounding boxes and text from PaddleOCR result
    
    PaddleOCR output format:
    [
        [[[x1,y1], [x2,y2], [x3,y3], [x4,y4]], ('text', confidence)],
        ...
    ]
    
    Coordinate order: upper-left, upper-right, lower-right, lower-left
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

def process_ocr(image_array: np.ndarray, language: str, 
                det: bool, rec: bool, cls: bool) -> Dict[str, Any]:
    """Process image with PaddleOCR"""
    global ocr_model
    
    try:
        # Run OCR inference
        # For PaddleOCR-VL, we use the standard ocr method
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

def draw_boxes_on_image(image_array: np.ndarray, 
                       detections: List[Dict]) -> np.ndarray:
    """Draw bounding boxes on image"""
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
            annotated, label,
            tuple(coords[0]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 1
        )
    
    return annotated

def base64_to_image(base64_str: str) -> np.ndarray:
    """Convert base64 string to numpy array"""
    try:
        image_data = base64.b64decode(base64_str)
        image = Image.open(io.BytesIO(image_data))
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    except Exception as e:
        logger.error(f"Error decoding image: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")

def image_to_base64(image_array: np.ndarray) -> str:
    """Convert numpy array to base64 string"""
    try:
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        
        # Encode to base64
        buffered = io.BytesIO()
        pil_image.save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return img_str
    except Exception as e:
        logger.error(f"Error encoding image: {str(e)}")
        return ""

@app.get("/ping")
async def ping():
    """Health check endpoint"""
    return {
        "status": "OK",
        "model": "PaddleOCR-VL",
        "version": "1.0.0"
    }

@app.post("/ocr", response_model=OCRResponse)
async def ocr_endpoint(request: OCRRequest):
    """
    Process image with PaddleOCR-VL
    
    Request body:
    {
        "image": "base64_encoded_image_string",
        "language": "en",
        "use_gpu": true,
        "det": true,
        "rec": true,
        "cls": false,
        "return_image_with_boxes": false
    }
    """
    import time
    
    try:
        if not ocr_model:
            raise HTTPException(status_code=503, detail="Model not initialized")
        
        # Decode image
        image_array = base64_to_image(request.image)
        
        start_time = time.time()
        
        # Process with OCR (run in thread pool to avoid blocking)
        result = await asyncio.get_event_loop().run_in_executor(
            executor,
            process_ocr,
            image_array,
            request.language,
            request.det,
            request.rec,
            request.cls
        )
        
        processing_time = time.time() - start_time
        
        if not result["success"]:
            raise HTTPException(status_code=500, detail=result.get("error", "OCR processing failed"))
        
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

@app.post("/ocr/file")
async def ocr_file_endpoint(
    file: UploadFile = File(...),
    language: str = Form("en"),
    return_image_with_boxes: bool = Form(False)
):
    """
    Process image file with PaddleOCR-VL
    
    Form data:
    - file: Image file (JPEG, PNG)
    - language: Language code (default: "en")
    - return_image_with_boxes: Whether to return annotated image
    """
    try:
        if not ocr_model:
            raise HTTPException(status_code=503, detail="Model not initialized")
        
        # Read file
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image_array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        import time
        start_time = time.time()
        
        # Process with OCR
        result = await asyncio.get_event_loop().run_in_executor(
            executor,
            process_ocr,
            image_array,
            language,
            True,
            True,
            False
        )
        
        processing_time = time.time() - start_time
        
        if not result["success"]:
            raise HTTPException(status_code=500, detail=result.get("error", "OCR processing failed"))
        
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### 2. Requirements.txt

```txt
fastapi==0.104.1
uvicorn==0.24.0
pillow==10.1.0
numpy==1.24.3
paddleocr==2.7.0.3
opencv-python==4.8.1.78
pydantic==2.5.0
python-multipart==0.0.6
aiofiles==23.2.1
```

### 3. Dockerfile

```dockerfile
FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --upgrade pip

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install -r requirements.txt

# Copy application
COPY app.py .

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python3 -c "import requests; requests.get('http://localhost:8000/ping')" || exit 1

# Run application
CMD ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## Response Format

### Success Response
```json
{
  "success": true,
  "text": "Full extracted text from all detections",
  "detections": [
    {
      "text": "Hello",
      "confidence": 0.95,
      "bounding_box": {
        "x_min": 10.5,
        "y_min": 20.3,
        "x_max": 50.8,
        "y_max": 35.2,
        "coordinates": [
          [10.5, 20.3],
          [50.8, 20.3],
          [50.8, 35.2],
          [10.5, 35.2]
        ]
      }
    },
    {
      "text": "World",
      "confidence": 0.92,
      "bounding_box": {
        "x_min": 55.0,
        "y_min": 20.5,
        "x_max": 100.0,
        "y_max": 35.0,
        "coordinates": [
          [55.0, 20.5],
          [100.0, 20.5],
          [100.0, 35.0],
          [55.0, 35.0]
        ]
      }
    }
  ],
  "processing_time": 2.45,
  "image_dimensions": {
    "width": 1920,
    "height": 1080
  },
  "annotated_image": "base64_encoded_image_with_boxes_optional"
}
```

### Coordinate System
- **Format**: 4 corner points `[[x1,y1], [x2,y2], [x3,y3], [x4,y4]]`
- **Order**: Upper-left → Upper-right → Lower-right → Lower-left
- **Units**: Pixels from top-left origin
- **x_min/x_max**: Minimum/maximum x-coordinates
- **y_min/y_max**: Minimum/maximum y-coordinates

---

## Deployment to RunPod

### Step 1: Build Docker Image

```bash
# Navigate to project directory
cd paddleocr-runpod

# Build image
docker build -t paddleocr-vl:latest .

# Test locally
docker run --gpus all -p 8000:8000 paddleocr-vl:latest
```

### Step 2: Push to Registry

```bash
# Login to Docker Hub
docker login

# Tag image
docker tag paddleocr-vl:latest your-docker-username/paddleocr-vl:latest

# Push
docker push your-docker-username/paddleocr-vl:latest
```

### Step 3: Create RunPod Custom Endpoint

1. **Log in to RunPod Console** → https://console.runpod.io

2. **Navigate to Serverless** → Click "Create Template"

3. **Template Configuration**:
   - **Name**: PaddleOCR-VL API
   - **Docker Image**: `your-docker-username/paddleocr-vl:latest`
   - **Container Disk**: 20 GB
   - **Port**: 8000
   - **Environment Variables**:
     ```
     CUDA_VISIBLE_DEVICES=0
     PYTHONUNBUFFERED=1
     ```

4. **Create Endpoint**:
   - Click "Create Endpoint"
   - **Name**: paddleocr-vl-prod
   - **Min Workers**: 0 (for cost optimization)
   - **Max Workers**: 5
   - **GPU**: A5000 or L4 (24GB) recommended
   - **Select Template**: PaddleOCR-VL API

5. **Save & Deploy**

### Step 4: Get Endpoint Details

Once deployed, you'll get an **Endpoint ID** like: `abc123xyz`

**API URLs**:
- JSON endpoint: `https://api.runpod.io/v1/abc123xyz/run`
- Status endpoint: `https://api.runpod.io/v1/abc123xyz/status/{request_id}`

---

## Testing

### Local Testing Script

```python
# test_api.py
import requests
import base64
import json
import time
from pathlib import Path

# Configuration
LOCAL_API_URL = "http://localhost:8000"
RUNPOD_API_URL = "https://api.runpod.io/v1/{ENDPOINT_ID}/run"
RUNPOD_API_KEY = "your-runpod-api-key"

def encode_image(image_path: str) -> str:
    """Encode image to base64"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def test_local_api(image_path: str):
    """Test local API"""
    print("Testing Local API...")
    
    # Prepare request
    image_base64 = encode_image(image_path)
    payload = {
        "image": image_base64,
        "language": "en",
        "return_image_with_boxes": True
    }
    
    # Send request
    response = requests.post(
        f"{LOCAL_API_URL}/ocr",
        json=payload
    )
    
    print(f"Status Code: {response.status_code}")
    result = response.json()
    
    print(f"\nExtracted Text:\n{result['text']}")
    print(f"\nDetections ({len(result['detections'])}):")
    for i, detection in enumerate(result['detections']):
        print(f"  {i+1}. '{detection['text']}' - Confidence: {detection['confidence']:.2%}")
        print(f"     Bounding Box: ({detection['bounding_box']['x_min']:.1f}, {detection['bounding_box']['y_min']:.1f}) " + 
              f"→ ({detection['bounding_box']['x_max']:.1f}, {detection['bounding_box']['y_max']:.1f})")
    
    print(f"\nProcessing Time: {result['processing_time']:.2f}s")
    
    return result

def test_runpod_api(image_path: str, endpoint_id: str, api_key: str):
    """Test RunPod Serverless API"""
    print("Testing RunPod Serverless API...")
    
    # Prepare request
    image_base64 = encode_image(image_path)
    payload = {
        "input": {
            "image": image_base64,
            "language": "en",
            "return_image_with_boxes": False
        }
    }
    
    headers = {
        "Content-Type": "application/json",
        "api_key": api_key
    }
    
    # Send request
    response = requests.post(
        f"https://api.runpod.io/v1/{endpoint_id}/run",
        json=payload,
        headers=headers,
        timeout=120
    )
    
    print(f"Status Code: {response.status_code}")
    result = response.json()
    
    if result.get('status') == 'COMPLETED':
        output = result['output']
        print(f"\nExtracted Text:\n{output['text']}")
        print(f"\nDetections ({len(output['detections'])}):")
        for i, detection in enumerate(output['detections']):
            print(f"  {i+1}. '{detection['text']}' - Confidence: {detection['confidence']:.2%}")
        print(f"\nProcessing Time: {output['processing_time']:.2f}s")
    else:
        print(f"Request ID: {result['id']}")
        print(f"Status: {result.get('status')}")
    
    return result

if __name__ == "__main__":
    # Test image path
    test_image = "test_image.jpg"  # Replace with your test image
    
    if not Path(test_image).exists():
        print(f"Error: {test_image} not found!")
        exit(1)
    
    # Test local API
    try:
        local_result = test_local_api(test_image)
    except Exception as e:
        print(f"Local API test failed: {e}")
    
    # Test RunPod API (uncomment to use)
    # try:
    #     endpoint_id = "your-endpoint-id"
    #     api_key = "your-api-key"
    #     runpod_result = test_runpod_api(test_image, endpoint_id, api_key)
    # except Exception as e:
    #     print(f"RunPod API test failed: {e}")
```

**Run tests**:
```bash
# Test local API
python test_api.py

# Test with specific image
python test_api.py --image document.pdf --format pdf
```

### Using cURL

```bash
# Convert image to base64
base64 -w 0 image.jpg > image_base64.txt

# Test OCR endpoint
curl -X POST "http://localhost:8000/ocr" \
  -H "Content-Type: application/json" \
  -d @- << 'EOF'
{
  "image": "$(cat image_base64.txt)",
  "language": "en",
  "return_image_with_boxes": true
}
EOF

# Test with file upload
curl -X POST "http://localhost:8000/ocr/file" \
  -F "file=@image.jpg" \
  -F "language=en" \
  -F "return_image_with_boxes=true"
```

---

## Cost Optimization

### 1. Model Optimization

```python
# Use quantized model for faster inference
ocr_model = PaddleOCRVL(
    use_gpu=True,
    enable_mkldnn=True,  # CPU acceleration
    cpu_threads=4,
    use_fp16=True  # Mixed precision
)
```

### 2. RunPod Configuration

| Setting | Recommendation | Cost Impact |
|---------|---|---|
| Min Workers | 0 | No idle costs |
| Max Workers | 3-5 | Scales with demand |
| GPU Type | L4 or A5000 | ~$0.00019/sec |
| Cold Start | ~10s | ~$0.002/request |

### 3. Request Optimization

- **Batch Processing**: Process multiple images in single request to amortize startup costs
- **Image Compression**: Resize large images before processing
- **Selective Detection**: Use `det=False` if only recognition needed

### 4. Estimated Costs

| Scenario | Monthly Volume | Estimated Cost |
|----------|---|---|
| Low (100 pages) | 100 | $0.57 |
| Medium (1,000 pages) | 1,000 | $5.70 |
| High (10,000 pages) | 10,000 | $57.00 |

*Based on 30 seconds average processing per page on A5000 ($0.00019/sec)*

---

## Troubleshooting

### Model Loading Issues

**Problem**: Model takes >60 seconds to load
```
Solution:
- Increase worker timeout in RunPod settings
- Use FlashBoot for faster startup
- Pre-download model in Docker build
```

**Docker**: Add to Dockerfile
```dockerfile
# Pre-download model
RUN python3 -c "from paddleocr import PaddleOCRVL; PaddleOCRVL()"
```

### Memory Issues

**Problem**: CUDA out of memory error
```
Solution:
- Use INT8 quantization instead of FP16
- Reduce max batch size
- Upgrade to larger GPU (A5000 → A6000)
```

```python
# Use quantization
ocr_model = PaddleOCRVL(
    use_quantized_model=True
)
```

### Inference Timeout

**Problem**: Processing takes >5 minutes
```
Solution:
- Check image resolution (resize if >4000px)
- Enable Flash Attention optimization
- Use CPU for lightweight images
```

### API Response Errors

**Problem**: "Model not initialized"
```
Solution:
- Check worker logs in RunPod console
- Verify CUDA drivers in Docker
- Ensure sufficient GPU memory
```

---

## Advanced Features

### 1. Batch Processing

```python
@app.post("/ocr/batch")
async def ocr_batch_endpoint(batch_request: BatchOCRRequest):
    """Process multiple images efficiently"""
    results = []
    for image_base64 in batch_request.images:
        image_array = base64_to_image(image_base64)
        result = await process_ocr(image_array, batch_request.language, True, True, False)
        results.append(result)
    return {"success": True, "results": results}
```

### 2. Webhook Callbacks

```python
@app.post("/ocr/async")
async def ocr_async_endpoint(async_request: AsyncOCRRequest):
    """Queue OCR job with webhook callback"""
    # Store job in queue
    job_id = str(uuid.uuid4())
    queue.put((job_id, async_request.image, async_request.webhook_url))
    return {"job_id": job_id, "status": "queued"}
```

### 3. Language-Specific Recognition

```python
LANGUAGE_CODES = {
    "english": "en",
    "chinese": "ch",
    "spanish": "es",
    "french": "fr",
    "arabic": "ar"
}

# Use in request
response = await ocr_endpoint(OCRRequest(
    image=image_base64,
    language="ch"  # Process as Chinese
))
```

---

## Production Checklist

- [ ] Test with various image formats (PNG, JPEG, PDF)
- [ ] Load test with concurrent requests
- [ ] Monitor GPU memory usage
- [ ] Set up logging and error tracking
- [ ] Configure rate limiting
- [ ] Implement API key authentication
- [ ] Set up monitoring alerts
- [ ] Document API endpoints
- [ ] Create backup endpoint
- [ ] Test failover scenarios

---

## Support & Resources

- **PaddleOCR Docs**: https://www.paddleocr.ai
- **RunPod Docs**: https://docs.runpod.io
- **FastAPI Docs**: https://fastapi.tiangolo.com
- **Issues & Discussion**: GitHub Issues for each project

---

## License

This implementation uses:
- **PaddleOCR**: Apache 2.0 License
- **FastAPI**: MIT License
- **RunPod**: Check RunPod terms of service

---

*Document Version: 1.0*
*Last Updated: December 2024*
*Compatible with: PaddleOCR 2.7+, Python 3.9+, FastAPI 0.104+*