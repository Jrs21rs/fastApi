import time
from fastapi import APIRouter

from ..services.model_service import model_service
from ..models.schemas import HealthResponse, RootResponse

router = APIRouter(tags=["health"])

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint to verify API and model status
    """
    model_info = model_service.get_model_info()
    
    return {
        "status": "healthy" if model_info["is_loaded"] else "error",
        "model_loaded": model_info["is_loaded"],
        "model_input_shape": list(model_info["input_shape"]) if model_info["input_shape"] else None,
        "timestamp": time.time()
    }

@router.get("/", response_model=RootResponse)
async def root():
    """
    Root endpoint with API information
    """
    model_info = model_service.get_model_info()
    
    return {
        "message": "Strabismus Detection API",
        "status": "running",
        "model_loaded": model_info["is_loaded"],
        "model_input_shape": list(model_info["input_shape"]) if model_info["input_shape"] else None,
        "version": "1.0.0"
    }
