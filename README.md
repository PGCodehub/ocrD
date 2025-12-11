# PaddleOCR-VL RunPod Deployment

A complete FastAPI implementation for deploying PaddleOCR-VL on RunPod Serverless with bounding box extraction.

## Project Structure

```
ocrD/
├── app.py                     # Main FastAPI application
├── config.py                  # Configuration settings
├── models.py                  # Pydantic data models
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Docker configuration
├── test_api.py               # Testing script
├── api/
│   ├── __init__.py
│   └── routes.py             # API route handlers
└── utils/
    ├── __init__.py
    ├── image_processing.py   # Image conversion utilities
    └── ocr_processing.py     # OCR processing logic
```

## Quick Start

### Local Testing (Without Docker)

1. **Install dependencies**:

```bash
pip install -r requirements.txt
```

2. **Run the API**:

```bash
python app.py
```

3. **Test the API**:

```bash
python test_api.py
```

### Docker Deployment

1. **Build the Docker image**:

```bash
docker build -t paddleocr-vl:latest .
```

2. **Run locally with GPU**:

```bash
docker run --gpus all -p 8000:8000 paddleocr-vl:latest
```

3. **Push to Docker Hub** (for RunPod):

```bash
docker login
docker tag paddleocr-vl:latest your-docker-username/paddleocr-vl:latest
docker push your-docker-username/paddleocr-vl:latest
```

## Configuration

Edit `config.py` to customize settings:

- `USE_GPU`: Enable/disable GPU usage
- `MAX_WORKERS`: Thread pool size for async processing
- `IMAGE_QUALITY`: JPEG quality for annotated images
- `LOG_LEVEL`: Logging verbosity

Environment variables:

```bash
export USE_GPU=true
export MAX_WORKERS=2
export LOG_LEVEL=INFO
```

## RunPod Deployment

1. Go to [RunPod Console](https://console.runpod.io)
2. Navigate to **Serverless** → **Create Template**
3. Configure:
   - Docker Image: `your-docker-username/paddleocr-vl:latest`
   - Container Disk: 20 GB
   - Port: 8000
4. Create Endpoint with min workers = 0 for cost optimization

## API Endpoints

### Health Check

```bash
curl http://localhost:8000/ping
```

### OCR (Base64)

```bash
curl -X POST "http://localhost:8000/ocr" \
  -H "Content-Type: application/json" \
  -d '{
    "image": "base64_encoded_image",
    "language": "en",
    "return_image_with_boxes": true
  }'
```

### OCR (Image URL)

```bash
curl -X POST "http://localhost:8000/ocr" \
  -H "Content-Type: application/json" \
  -d '{
    "image_url": "https://example.com/image.jpg",
    "language": "en",
    "return_image_with_boxes": true
  }'
```

### OCR (File Upload)

```bash
curl -X POST "http://localhost:8000/ocr/file" \
  -F "file=@image.jpg" \
  -F "language=en"
```

## Module Overview

### `app.py`

Main application entry point. Handles:

- FastAPI initialization
- Model loading on startup
- Route registration
- Cleanup on shutdown

### `config.py`

Centralized configuration management with environment variable support.

### `models.py`

Pydantic models for:

- Request validation (`OCRRequest`)
- Response formatting (`OCRResponse`, `TextDetection`, `BoundingBox`)

### `api/routes.py`

API endpoint handlers:

- `/ping` - Health check
- `/ocr` - Base64 or URL image processing
- `/ocr/file` - File upload processing

### `utils/image_processing.py`

Image utilities:

- Base64 ↔ numpy array conversion
- URL image download and conversion
- Bounding box visualization
- Image annotation

### `utils/ocr_processing.py`

OCR processing:

- Bounding box extraction
- Text detection and recognition
- Result formatting

## Requirements

- Python 3.9+
- Docker (for deployment)
- GPU with 8GB+ VRAM (recommended)
- RunPod account (for serverless deployment)

## Features

- ✅ Multi-language OCR (80+ languages)
- ✅ Bounding box coordinates extraction
- ✅ Multiple input methods: Base64, URL, and file upload
- ✅ Confidence scores
- ✅ Optional annotated image output
- ✅ FastAPI with async support
- ✅ Docker-ready for serverless deployment
- ✅ Modular architecture
- ✅ Configuration management
- ✅ Type hints and documentation

## Support

For detailed documentation, see `PaddleOCR_VL_RunPod_Guide.md`
