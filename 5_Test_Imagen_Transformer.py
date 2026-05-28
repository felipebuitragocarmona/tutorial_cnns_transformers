import cv2
import torch
import timm
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from timm.data import resolve_model_data_config, create_transform

from ModeloTransformerTimmFactory import ModeloTransformerTimmFactory


# ============================================================
# CONFIGURACIÓN
# ============================================================

nombreModelo = "vit_tiny"

numeroCategorias = 10

pesos = "imagenet"

congelar_base = True

rutaModelo = "models/modelo_vit_tiny_imagenet_frozen.pth"

rutaImagen = "dataset/test/0/0_1.jpg"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# CREAR MODELO
# ============================================================

model, nombre_timm = ModeloTransformerTimmFactory.crear(
    nombreModelo=nombreModelo,
    numeroCategorias=numeroCategorias,
    pesos=pesos,
    congelar_base=congelar_base
)

model.load_state_dict(
    torch.load(rutaModelo, map_location=device)
)

model = model.to(device)

model.eval()


# ============================================================
# TRANSFORM OFICIAL TIMM
# ============================================================

data_config = resolve_model_data_config(model)

transform = create_transform(
    **data_config,
    is_training=False
)


# ============================================================
# CARGAR IMAGEN
# ============================================================

imagen_bgr = cv2.imread(rutaImagen)

imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)

imagen_pil = Image.fromarray(imagen_rgb)

tensor = transform(imagen_pil)

tensor = tensor.unsqueeze(0)

tensor = tensor.to(device)


# ============================================================
# PREDICCIÓN
# ============================================================

with torch.no_grad():
    salida = model(tensor)

probabilidades = torch.softmax(salida, dim=1)

prediccion = torch.argmax(probabilidades, dim=1).item()

confianza = probabilidades[0][prediccion].item()


# ============================================================
# MOSTRAR RESULTADO
# ============================================================

plt.imshow(imagen_rgb)

plt.title(
    f"Predicción: {prediccion}\n"
    f"Confianza: {confianza:.4f}"
)

plt.axis("off")

plt.show()


print("Clase predicha:", prediccion)

print("Confianza:", confianza)