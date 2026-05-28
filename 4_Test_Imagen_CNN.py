import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model


# ============================================================
# CONFIGURACIÓN
# ============================================================

rutaModelo = "models/modelo_vgg16_imagenet_frozen.h5"

rutaImagen = "dataset/test/0/0_1.jpg"

ancho = 32
alto = 32

numeroCanales = 3


# ============================================================
# CARGAR MODELO
# ============================================================

model = load_model(rutaModelo)

print("Modelo cargado correctamente")


# ============================================================
# CARGAR IMAGEN
# ============================================================

imagen_bgr = cv2.imread(rutaImagen)

if imagen_bgr is None:
    raise ValueError(f"No se pudo cargar: {rutaImagen}")

# BGR -> RGB
imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)

# Resize
imagen_resize = cv2.resize(
    imagen_rgb,
    (ancho, alto)
)

# float32
imagen = imagen_resize.astype("float32")

# Batch dimension
imagen = np.expand_dims(imagen, axis=0)


# ============================================================
# PREDICCIÓN
# ============================================================

predicciones = model.predict(imagen)

clasePredicha = np.argmax(predicciones)

confianza = np.max(predicciones)


# ============================================================
# MOSTRAR RESULTADO
# ============================================================

plt.imshow(imagen_rgb)

plt.title(
    f"Predicción: {clasePredicha}\n"
    f"Confianza: {confianza:.4f}"
)

plt.axis("off")

plt.show()


print("Clase predicha:", clasePredicha)

print("Confianza:", confianza)