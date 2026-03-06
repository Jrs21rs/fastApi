import time
import io
from fastapi import APIRouter, File, UploadFile, HTTPException
from PIL import Image

from ..services.model_service import model_service
from ..services.external_service import external_service
from ..utils.image_processing import preprocess_image, validate_image_format
from ..models.schemas import PredictionResponse

router = APIRouter(prefix="/predict", tags=["prediction"])

@router.post("/{documento_identidad}", response_model=PredictionResponse)
async def predict_strabismus(
    documento_identidad: int,
    file: UploadFile = File(...),
    save_result: bool = True
):
    """
    Predict strabismus from uploaded image
    
    Args:
        documento_identidad: Patient identification number
        file: Image file for prediction
        save_result: Whether to save result to Spring Boot
        
    Returns:
        PredictionResponse: Prediction results
    """
    if not model_service.is_loaded:
        raise HTTPException(status_code=500, detail="Modelo no cargado")
    
    try:
        start_time = time.time()
        
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
        
        print(f"🖼️ Procesando: {file.filename} ({file.content_type})")
        
        # Read and convert image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        print(f"📐 Dimensiones originales: {image.size}")
        
        # Validate image format
        if not validate_image_format(image):
            raise HTTPException(status_code=400, detail="Formato de imagen no válido")
        
        # Get target shape from model
        target_shape = model_service.get_input_shape()
        if not target_shape:
            raise HTTPException(status_code=500, detail="No se pudo obtener la forma de entrada del modelo")
        
        # Preprocess image
        input_data = preprocess_image(image, target_shape)
        
        # Make prediction
        prediction_result = model_service.predict(input_data)
        
        # Calculate processing time
        processing_time = round((time.time() - start_time) * 1000, 2)
        
        # Create response
        result = {
            "tieneEstrabismo": prediction_result["tieneEstrabismo"],
            "confianza": prediction_result["confianza"],
            "tiempoProcesamiento": f"{processing_time}ms",
            "mensaje": "Estrabismo detectado" if prediction_result["tieneEstrabismo"] else "No se detectó estrabismo"
        }
        
        # Save to Spring Boot if requested
        if save_result:
            external_service.save_evaluation_to_springboot(documento_identidad, result)
        
        print(f"📊 Predicción completada: {result}")
        return result
        
    except HTTPException:
        # Re-raise HTTPException without modification
        raise
    except Exception as e:
        print(f"❌ Error en predicción: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error procesando imagen: {str(e)}")
