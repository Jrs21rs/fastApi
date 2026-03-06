# 🤖 Strabismus Detection API - FastAPI

API de detección de estrabismo usando TensorFlow Lite y FastAPI.

## 📋 Descripción

Esta API proporciona un endpoint para detectar estrabismo en imágenes de ojos usando un modelo de machine learning entrenado con TensorFlow Lite.

## 🏋️ Entrenamiento del Modelo

El modelo de detección de estrabismo se entrena usando transfer learning con MobileNetV2 y TensorFlow/Keras.

### 📁 Estructura de Datos para Entrenamiento

```
Datasets/
├── train/
│   ├── normal/           # Imágenes de ojos normales
│   └── estrabismo/       # Imágenes con estrabismo
└── validation/
    ├── normal/           # Imágenes de validación normales
    └── estrabismo/       # Imágenes de validación con estrabismo
```

### 🛠️ Script de Entrenamiento

El script `training/train_strabismus_update.py` contiene el pipeline completo de entrenamiento:

**Características principales:**
- **Transfer Learning** con MobileNetV2 pre-entrenado
- **Data Augmentation** para mejorar generalización
- **Fine-tuning** de capas superiores
- **Callbacks** para Early Stopping y optimización
- **Conversión automática** a TensorFlow Lite

### 🚀 Ejecutar Entrenamiento

```bash
# 1. Instalar dependencias de entrenamiento
pip install -r training/requirements.txt

# 2. Actualizar rutas de datos en el script (líneas 24-25)
train_dir = 'C:/ruta/a/tu/Datasets/train'
valid_dir = 'C:/ruta/a/tu/Datasets/validation'

# 3. Ejecutar entrenamiento
python training/train_strabismus_update.py
```

### 📊 Parámetros de Entrenamiento

- **Tamaño de imagen**: 224x224 píxeles
- **Batch size**: 32
- **Épocas iniciales**: 20
- **Fine-tuning**: 10 épocas adicionales
- **Optimizador**: Adam con learning rate adaptativo
- **Data augmentation**: Rotación, zoom, flip horizontal

### 📈 Salidas del Entrenamiento

El script genera automáticamente:

1. **Modelo guardado**: `models/best_model.h5`
2. **Modelo TFLite**: `modelos/strabismus_model.tflite`
3. **Gráficos de entrenamiento**: Curvas de accuracy y loss
4. **Métricas de evaluación**: Classification report y matriz de confusión

### 🎯 Mejores Prácticas

- **Dataset balanceado**: Mismo número de imágenes por clase
- **Validación cruzada**: 20% para validación
- **Early stopping**: Detiene el entrenamiento si no hay mejora
- **Learning rate schedule**: Reduce LR automáticamente

## 🚀 Despliegue en Render

### Opción 1: Despliegue automático

1. Haz push de este código a GitHub
2. Ve a [Render Dashboard](https://dashboard.render.com/)
3. Click en **"New +"** → **"Web Service"**
4. Conecta tu repositorio
5. Render detectará automáticamente el `Dockerfile`
6. Configura las variables de entorno:
   - `PORT=5000`
   - `PYTHONUNBUFFERED=1`
7. Click en **"Create Web Service"**

### Opción 2: Usando render.yaml

El archivo `render.yaml` está configurado para despliegue automático.

## 📦 Estructura del Proyecto

```
fastApi/
├── app/                          # Aplicación principal
│   ├── __init__.py
│   ├── main.py                   # Configuración y startup de FastAPI
│   ├── config.py                 # Configuración centralizada
│   ├── models/                   # Modelos de datos (Pydantic)
│   │   ├── __init__.py
│   │   └── schemas.py            # Esquemas de request/response
│   ├── routes/                   # Rutas de la API
│   │   ├── __init__.py
│   │   ├── prediction.py          # Rutas de predicción
│   │   └── health.py             # Rutas de salud
│   ├── services/                 # Lógica de negocio
│   │   ├── __init__.py
│   │   ├── model_service.py      # Servicio del modelo ML
│   │   └── external_service.py   # Comunicación con APIs externas
│   └── utils/                    # Utilidades
│       ├── __init__.py
│       └── image_processing.py   # Procesamiento de imágenes
├── training/                     # Scripts de entrenamiento
│   ├── train_strabismus_update.py # Script principal de entrenamiento
│   └── requirements.txt          # Dependencias de entrenamiento
├── modelos/                      # Modelos entrenados
│   └── strabismus_model.tflite   # Modelo TensorFlow Lite
├── models/                       # Modelos Keras (salida de entrenamiento)
├── tests/                        # Pruebas
├── reports/                      # Reportes generados
├── requirements.txt              # Dependencias del proyecto
├── Dockerfile                    # Configuración Docker
├── render.yaml                   # Configuración Render
├── run_integration_tests.py     # Script de pruebas de integración
├── run_tests.py                  # Script de pruebas generales
└── README.md                     # Este archivo
```

## 🔧 Instalación Local

### Requisitos
- Python 3.10+
- pip

### Pasos

```bash
# 1. Navegar a la carpeta
cd fastApi

# 2. Crear entorno virtual
python -m venv venv

# 3. Activar entorno virtual
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 4. Instalar dependencias
pip install -r requirements.txt

# 5. Ejecutar la aplicación
python -m app.main
# O con uvicorn directamente:
uvicorn app.main:app --host 0.0.0.0 --port 5000 --reload
```

La API estará disponible en: `http://localhost:5000`

## 📡 Endpoints

### 1. **GET /** - Información de la API
```bash
curl http://localhost:5000/
```

**Respuesta:**
```json
{
  "message": "Strabismus Detection API",
  "status": "running",
  "model_loaded": true,
  "model_input_shape": [1, 224, 224, 3],
  "version": "1.0.0"
}
```

### 2. **GET /health** - Health Check
```bash
curl http://localhost:5000/health
```

**Respuesta:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_input_shape": [1, 224, 224, 3],
  "timestamp": 1729812345.67
}
```

### 3. **POST /predict/{documento_identidad}** - Predicción de Estrabismo
```bash
curl -X POST http://localhost:5000/predict/12345 \
  -F "file=@imagen_ojo.jpg" \
  -F "save_result=true"
```

**Respuesta:**
```json
{
  "tieneEstrabismo": true,
  "confianza": 0.8542,
  "tiempoProcesamiento": "245.67ms",
  "mensaje": "Estrabismo detectado"
}
```

## 🧪 Pruebas con Postman

1. Importa la colección `Postman_Collection.json` (en la raíz del proyecto)
2. Configura la variable `FASTAPI_URL` con tu URL de Render
3. Prueba los endpoints

## 🐳 Docker

### Construir imagen
```bash
docker build -t strabismus-api .
```

### Ejecutar contenedor
```bash
docker run -p 5000:5000 strabismus-api
```

## 📊 Modelo

- **Tipo**: TensorFlow Lite
- **Input**: Imagen RGB de 224x224 píxeles
- **Output**: Probabilidad de estrabismo (0-1)
- **Threshold**: 0.6 (valores > 0.6 indican estrabismo)

## ⚙️ Variables de Entorno

| Variable | Descripción | Default |
|----------|-------------|---------|
| `PORT` | Puerto de la aplicación | `5000` |
| `PYTHONUNBUFFERED` | Logs sin buffer | `1` |

## 🔒 CORS

La API tiene CORS habilitado para todos los orígenes (`*`). En producción, considera restringir a dominios específicos.

## 📝 Logs

Los logs incluyen:
- ✅ Modelo cargado correctamente
- 🖼️ Procesamiento de imágenes
- 📊 Resultados de predicción
- ❌ Errores y excepciones

## 🐛 Troubleshooting

### El modelo no se carga
- Verifica que `modelos/strabismus_model.tflite` exista
- Revisa los logs para ver la ruta buscada
- Asegúrate de que el archivo no esté corrupto

### Error de dimensiones
- El modelo espera imágenes de 224x224x3
- La API redimensiona automáticamente, pero verifica el formato

### Error 500 en /predict
- Verifica que la imagen sea válida (JPG, PNG, etc.)
- Revisa los logs para más detalles

## 📚 Dependencias

- **FastAPI**: Framework web moderno y rápido
- **Uvicorn**: Servidor ASGI
- **TensorFlow**: Para ejecutar el modelo TFLite
- **Pillow**: Procesamiento de imágenes
- **NumPy**: Operaciones numéricas
- **Pydantic**: Validación de datos y modelos
- **Requests**: Comunicación con APIs externas

## 🏗️ Arquitectura Modular

El proyecto sigue una arquitectura modular con separación clara de responsabilidades:

- **Configuración centralizada** en `app/config.py`
- **Modelos de datos** en `app/models/schemas.py`
- **Rutas API** separadas en `app/routes/`
- **Lógica de negocio** en `app/services/`
- **Utilidades reutilizables** en `app/utils/`

Esto facilita el mantenimiento, testing y escalabilidad del proyecto.

## 🚀 Mejoras Futuras

- [ ] Agregar autenticación con API Keys
- [ ] Implementar rate limiting
- [ ] Cachear resultados
- [ ] Agregar más endpoints (batch prediction)
- [ ] Métricas con Prometheus
- [ ] Documentación interactiva con Swagger UI

## 📄 Licencia

Este proyecto es parte del sistema de Detección de Estrabismo.

## 👥 Contacto

Para soporte o preguntas, contacta al equipo de desarrollo.
