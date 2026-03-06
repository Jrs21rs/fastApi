import os
from typing import List

class Settings:
    # API Configuration
    API_TITLE: str = "Strabismus Model API"
    API_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 5000
    
    # CORS Configuration
    CORS_ORIGINS: List[str] = ["*"]
    CORS_ALLOW_CREDENTIALS: bool = True
    CORS_ALLOW_METHODS: List[str] = ["*"]
    CORS_ALLOW_HEADERS: List[str] = ["*"]
    
    # Model Configuration
    MODEL_SEARCH_PATHS: List[str] = [
        "modelos/strabismus_model.tflite",
        "../modelos/strabismus_model.tflite",
        "../../modelos/strabismus_model.tflite",
        "./strabismus_model.tflite",
        "modelos/estrabismo_model.tflite",
        "../modelos/estrabismo_model.tflite",
        "estrabismo_model.tflite"
    ]
    
    # Spring Boot Configuration
    SPRING_BOOT_URL: str = "https://reconocimiento-estrabismo.onrender.com/api/evaluaciones"
    SPRING_BOOT_TIMEOUT: int = 10
    
    # Model Prediction Configuration
    CONFIDENCE_THRESHOLD: float = 0.6
    
    # Logging
    LOG_LEVEL: str = "INFO"

settings = Settings()
