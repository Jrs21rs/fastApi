import os
import tensorflow as tf
import numpy as np
from typing import Optional, Tuple, Dict, Any
from ..config import settings

class ModelService:
    def __init__(self):
        self.interpreter: Optional[tf.lite.Interpreter] = None
        self.input_details: Optional[list] = None
        self.output_details: Optional[list] = None
        self.is_loaded: bool = False
    
    def load_model(self) -> bool:
        """Load the TensorFlow Lite model"""
        try:
            print("🔍 Buscando modelo...")
            
            model_path = self._find_model_path()
            if not model_path:
                self._log_model_search_results()
                return False
            
            print(f"📦 Cargando modelo: {model_path}")
            
            # Load model
            self.interpreter = tf.lite.Interpreter(model_path=model_path)
            self.interpreter.allocate_tensors()
            
            # Get input and output details
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            self.is_loaded = True
            self._log_model_info()
            
            return True
            
        except Exception as e:
            print(f"💥 Error cargando modelo: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _find_model_path(self) -> Optional[str]:
        """Find the model file in search paths"""
        for path in settings.MODEL_SEARCH_PATHS:
            if os.path.exists(path):
                print(f"✅ Modelo encontrado: {path}")
                return path
        return None
    
    def _log_model_search_results(self) -> None:
        """Log the search results for debugging"""
        print("❌ No se encontró el modelo. Rutas verificadas:")
        for path in settings.MODEL_SEARCH_PATHS:
            exists = "✅" if os.path.exists(path) else "❌"
            print(f"   {exists} {path}")
    
    def _log_model_info(self) -> None:
        """Log model information after successful loading"""
        print("🎉 Modelo cargado exitosamente!")
        print(f"📊 Input shape: {self.input_details[0]['shape']}")
        print(f"📊 Input dtype: {self.input_details[0]['dtype']}")
        print(f"📊 Output shape: {self.output_details[0]['shape']}")
        print(f"🔧 TensorFlow version: {tf.__version__}")
    
    def predict(self, input_data: np.ndarray) -> Dict[str, Any]:
        """Make prediction using the loaded model"""
        if not self.is_loaded:
            raise ValueError("Model not loaded")
        
        # Verify input dimensions
        expected_shape = self.input_details[0]['shape']
        if input_data.shape != tuple(expected_shape):
            raise ValueError(f"Input shape mismatch. Expected: {expected_shape}, Got: {input_data.shape}")
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        # Process result
        prediction = float(output_data[0][0])
        has_strabismus = prediction > settings.CONFIDENCE_THRESHOLD
        
        return {
            "tieneEstrabismo": has_strabismus,
            "confianza": round(prediction, 4),
            "raw_prediction": prediction
        }
    
    def get_input_shape(self) -> Optional[Tuple[int, ...]]:
        """Get the expected input shape for the model"""
        if self.is_loaded and self.input_details:
            return tuple(self.input_details[0]['shape'])
        return None
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            "is_loaded": self.is_loaded,
            "input_shape": self.get_input_shape(),
            "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
            "tensorflow_version": tf.__version__
        }

# Global model service instance
model_service = ModelService()
