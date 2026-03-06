import requests
from datetime import datetime
from typing import Dict, Any, Optional
from ..config import settings

class ExternalService:
    """Service for communicating with external APIs like Spring Boot"""
    
    @staticmethod
    def save_evaluation_to_springboot(documento_identidad: int, resultado: Dict[str, Any]) -> bool:
        """
        Send evaluation result to Spring Boot backend
        
        Args:
            documento_identidad: Patient ID
            resultado: Prediction result dictionary
            
        Returns:
            bool: True if successfully saved, False otherwise
        """
        try:
            payload = {
                "documentoIdentidad": documento_identidad,
                "resultado": resultado["tieneEstrabismo"],
                "confianzaPrediccion": float(resultado["confianza"]),
                "fechaEvaluacion": datetime.now().strftime("%Y-%m-%d")
            }
            
            headers = {
                "Content-Type": "application/json"
            }
            
            print(f"📤 Enviando evaluación a Spring Boot: {payload}")
            
            response = requests.post(
                settings.SPRING_BOOT_URL,
                json=payload,
                headers=headers,
                timeout=settings.SPRING_BOOT_TIMEOUT
            )
            
            if response.status_code in [200, 201]:
                print(f"✅ Evaluación guardada en Spring Boot - documentoIdentidad: {documento_identidad}")
                return True
            else:
                print(f"⚠️ Error guardando en Spring Boot: {response.status_code} - {response.text}")
                return False
                
        except requests.exceptions.RequestException as e:
            print(f"❌ Error de conexión con Spring Boot: {e}")
            return False
    
    @staticmethod
    def test_springboot_connection() -> bool:
        """Test connection to Spring Boot API"""
        try:
            response = requests.get(
                settings.SPRING_BOOT_URL.replace("/api/evaluaciones", "/actuator/health"),
                timeout=5
            )
            return response.status_code == 200
        except:
            return False

# Global external service instance
external_service = ExternalService()
