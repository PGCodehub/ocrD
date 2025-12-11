"""
Configuration settings for the application
"""
import os


class Settings:
    """Application settings"""
    
    # API Configuration
    API_TITLE = "PaddleOCR-VL API"
    API_VERSION = "1.0.0"
    HOST = "0.0.0.0"
    PORT = 8000
    
    # Model Configuration
    USE_GPU = os.getenv("USE_GPU", "true").lower() == "true"
    MODEL_NAME = "PaddleOCR-VL"
    
    # Thread Pool Configuration
    MAX_WORKERS = int(os.getenv("MAX_WORKERS", "2"))
    
    # Image Processing
    DEFAULT_LANGUAGE = "en"
    IMAGE_QUALITY = 85  # JPEG quality for annotated images
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()

