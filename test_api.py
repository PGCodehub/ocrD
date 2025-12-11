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

