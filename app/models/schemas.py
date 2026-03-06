from pydantic import BaseModel
from typing import Optional

class PredictionRequest(BaseModel):
    """Request model for prediction endpoint"""
    save_result: bool = True

class PredictionResponse(BaseModel):
    """Response model for prediction endpoint"""
    tieneEstrabismo: bool
    confianza: float
    tiempoProcesamiento: str
    mensaje: str

class HealthResponse(BaseModel):
    """Response model for health check endpoint"""
    status: str
    model_loaded: bool
    model_input_shape: Optional[list]
    timestamp: float

class RootResponse(BaseModel):
    """Response model for root endpoint"""
    message: str
    status: str
    model_loaded: bool
    model_input_shape: Optional[list]
    version: str

class SpringBootEvaluation(BaseModel):
    """Model for Spring Boot evaluation payload"""
    documentoIdentidad: int
    resultado: bool
    confianzaPrediccion: float
    fechaEvaluacion: str
