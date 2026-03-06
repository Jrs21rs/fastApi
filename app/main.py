from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from .config import settings
from .services.model_service import model_service
from .routes import prediction, health

# Create FastAPI app
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
    allow_methods=settings.CORS_ALLOW_METHODS,
    allow_headers=settings.CORS_ALLOW_HEADERS,
)

# Include routers
app.include_router(prediction.router)
app.include_router(health.router)

@app.on_event("startup")
async def startup_event():
    """Initialize the application"""
    print(" Iniciando Strabismus Detection API...")
    
    # Load the model
    success = model_service.load_model()
    
    if success:
        print(" API lista para recibir peticiones")
    else:
        print(" API iniciada pero modelo no cargado")

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.HOST,
        port=settings.PORT
    )