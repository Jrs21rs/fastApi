import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import numpy as np
import os
from pathlib import Path
from sklearn.utils import class_weight
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Desactivar warnings
tf.get_logger().setLevel('ERROR')

# Fijar semilla para reproducibilidad
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

# Configuración de paths
train_dir = 'C:/Users/robin/Documents/Jesus/Datasets/train'
valid_dir = 'C:/Users/robin/Documents/Jesus/Datasets/validation'

print("🔍 Verificando directorios...")
print(f"Train directory exists: {os.path.exists(train_dir)}")
print(f"Validation directory exists: {os.path.exists(valid_dir)}")

# Parámetros
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
FINE_TUNE_EPOCHS = 10

# Generadores con aumentación para train y preprocesado específico para MobileNetV2
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

validation_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True,
    seed=SEED
)

validation_generator = validation_datagen.flow_from_directory(
    valid_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False,
    seed=SEED
)

print(f"✅ Clases: {train_generator.class_indices}")
print(f"📊 Imágenes entrenamiento: {train_generator.samples}")
print(f"📊 Imágenes validación: {validation_generator.samples}")

# Calcular class weights para balancear clases si hay desbalance
y_train = train_generator.classes
classes_unique = np.unique(y_train)
cw = class_weight.compute_class_weight(class_weight='balanced', classes=classes_unique, y=y_train)
class_weights = {int(cls): float(weight) for cls, weight in zip(classes_unique, cw)}
print(f"⚖️ Class weights: {class_weights}")

# Transfer learning con MobileNetV2
base_model = MobileNetV2(include_top=False, weights='imagenet', input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
base_model.trainable = False  # congelar inicialmente

inputs = Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
outputs = Dense(1, activation='sigmoid')(x)
model = Model(inputs, outputs)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("📋 Resumen del modelo (transfer learning):")
model.summary()

# Callbacks: usar la misma métrica (val_loss) para EarlyStopping y Checkpoint
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=6,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "best_estrabismo_model.keras",
    monitor='val_loss',
    save_best_only=True,
    mode='min',
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    verbose=1,
    min_lr=1e-7
)

# Entrenamiento fase 1: entrenar cabeza
print("\n🚀 Fase 1: entrenando cabeza del modelo...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator,
    callbacks=[early_stop, checkpoint, reduce_lr],
    class_weight=class_weights,
    verbose=1
)

# Fase 2: fine-tuning (descongelar algunas capas)
print("\n🔧 Fase 2: fine-tuning - descongelando últimas capas de la base...")
base_model.trainable = True
# descongelar sólo las últimas N capas
fine_tune_at = int(len(base_model.layers) * 0.6)
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False
for layer in base_model.layers[fine_tune_at:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_generator,
    epochs=EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=history.epoch[-1] if len(history.epoch) > 0 else 0,
    validation_data=validation_generator,
    callbacks=[early_stop, checkpoint, reduce_lr],
    class_weight=class_weights,
    verbose=1
)

# Guardar modelo final
model.save('estrabismo_model_final.keras')
print("💾 Modelo final guardado: estrabismo_model_final.keras")

# Evaluación simple con el mejor modelo guardado
print("\n" + "="*50)
print("📊 EVALUACIÓN FINAL")
print("="*50)

best_model = tf.keras.models.load_model("best_estrabismo_model.keras")
test_loss, test_accuracy = best_model.evaluate(validation_generator, verbose=1)
print(f"✅ Precisión final: {test_accuracy:.4f}")
print(f"✅ Pérdida final: {test_loss:.4f}")

# Conversión a TFLite con optimización float16 (tamaño reducido, buen trade-off)
print("\n🔄 Convirtiendo a TensorFlow Lite (float16)...")
converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
# Habilitar cuantización float16 (más segura que int8 sin calibración)
converter.target_spec.supported_types = [tf.float16]

try:
    tflite_model = converter.convert()
    with open("estrabismo_model.tflite", "wb") as f:
        f.write(tflite_model)
    file_size = os.path.getsize("estrabismo_model.tflite") / (1024 * 1024)
    print(f"✅ Modelo TFLite guardado: estrabismo_model.tflite ({file_size:.2f} MB)")
except Exception as e:
    print(f"❌ Error en conversión a TFLite: {e}")

print("\n" + "="*50)
print("🎉 ENTRENAMIENTO COMPLETADO")
print("="*50)
print("📁 Archivos generados:")
print("   - best_estrabismo_model.keras (Mejor modelo por val_loss)")
print("   - estrabismo_model_final.keras (Modelo final)")
print("   - estrabismo_model.tflite (Para móviles, float16)")

# Resumen compacto de entrenamiento
acc = history_fine.history.get('accuracy', history.history.get('accuracy', []))
val_acc = history_fine.history.get('val_accuracy', history.history.get('val_accuracy', []))
final_epoch = len(acc)
if final_epoch > 0:
    print(f"\n📈 Resumen de entrenamiento:")
    print(f"   - Épocas completadas: {final_epoch}")
    print(f"   - Precisión entrenamiento (última): {acc[-1]:.4f}")
    print(f"   - Precisión validación (última): {val_acc[-1]:.4f}")
    print(f"   - Mejor precisión validación: {max(val_acc):.4f}")