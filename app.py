"""
Main FastAPI application for PaddleOCR-VL API
"""
import logging
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI

from config import settings
from api.routes import router, set_model, set_executor

# Initialize logging
logging.basicConfig(level=settings.LOG_LEVEL)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title=settings.API_TITLE, 
    version=settings.API_VERSION
)

# Initialize PaddleOCR model globally (loaded once on startup)
ocr_model = None
executor = ThreadPoolExecutor(max_workers=settings.MAX_WORKERS)


@app.on_event("startup")
async def startup_event():
    """Initialize model on startup"""
    global ocr_model
    try:
        logger.info("Initializing PaddleOCR-VL model...")
        
        # Import PaddleOCR
        try:
            from paddleocr import PaddleOCRVL
            logger.info("PaddleOCR imported successfully")
        except ImportError:
            logger.error("Failed to import PaddleOCR")
            raise
        
        # Initialize model
        ocr_model = PaddleOCRVL(use_gpu=settings.USE_GPU)
        
        # Set model and executor in routes module
        set_model(ocr_model)
        set_executor(executor)
        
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
    
    if executor:
        executor.shutdown(wait=True)
        logger.info("Executor shutdown")


# Include API routes
app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host=settings.HOST, 
        port=settings.PORT
    )
