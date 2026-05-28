# Clasificación de Imágenes con CNN y Transformers

Repositorio con varios experimentos para clasificación de imágenes en 10 clases usando:

- una CNN construida desde cero en Keras/TensorFlow
- transfer learning y fine tuning con modelos preentrenados de Keras
- transfer learning y fine tuning con modelos de `timm` en PyTorch
- scripts de prueba para inferencia sobre una imagen individual

## Estructura

- `1_CNN_ArquitecturaPropia.py`: CNN personalizada entrenada desde cero
- `2_CNN_TransferLearning_FineTunning.py`: modelos oficiales de Keras con transfer learning o fine tuning
- `3_Transformer_TIMM_TransferLearning_FineTuning.py`: modelos de `timm` en PyTorch
- `4_Test_Imagen_CNN.py`: prueba de inferencia con un modelo Keras guardado
- `5_Test_Imagen_Transformer.py`: prueba de inferencia con un modelo `timm` guardado
- `ModeloCNNPreentrenadoFactory.py`: factory para crear modelos preentrenados de Keras
- `ModeloTransformerTimmFactory.py`: factory para crear modelos de `timm`
- `dataset/`: imágenes organizadas por clase para entrenamiento y prueba
- `models/`: modelos guardados y checkpoints

## Organización del dataset

El proyecto espera una estructura como esta:

```text
dataset/
  train/
    0/
    1/
    ...
    9/
  test/
    0/
    1/
    ...
    9/
```

Los scripts cargan imágenes con nombres del estilo `clase_indice.jpg`, por ejemplo:

- `dataset/train/0/0_1.jpg`
- `dataset/test/0/0_1.jpg`

## Requisitos

### Para los scripts con TensorFlow/Keras

- Python 3.10 o superior
- `tensorflow`
- `numpy`
- `opencv-python`
- `matplotlib`
- `scikit-learn`

### Para los scripts con PyTorch/timm

- `torch`
- `torchvision`
- `timm`
- `numpy`
- `opencv-python`
- `matplotlib`
- `pillow`
- `scikit-learn`

## Instalación sugerida

Si estás usando un entorno virtual, instala las dependencias necesarias con algo similar a esto:

```bash
pip install tensorflow numpy opencv-python matplotlib scikit-learn
pip install torch torchvision timm pillow
```

## Uso

### 1. Entrenar una CNN propia

Ejecuta:

```bash
python 1_CNN_ArquitecturaPropia.py
```

Este script:

- carga las imágenes de `dataset/train/`
- separa entrenamiento y validación
- entrena una CNN simple
- evalúa sobre `dataset/test/`
- muestra la matriz de confusión y el reporte de clasificación

### 2. Transfer learning o fine tuning con Keras

Ejecuta:

```bash
python 2_CNN_TransferLearning_FineTunning.py
```

En este archivo puedes cambiar:

- `nombreModelo`: `vgg16`, `vgg19`, `resnet50`, `mobilenetv2`, `densenet121`
- `pesos`: `imagenet` o `none`
- `congelar_base`: `True` para transfer learning, `False` para fine tuning

### 3. Transfer learning o fine tuning con TIMM

Ejecuta:

```bash
python 3_Transformer_TIMM_TransferLearning_FineTuning.py
```

Modelos soportados por alias:

- `vit_tiny`
- `vit_small`
- `vit_base`
- `deit_tiny`
- `deit_small`
- `swin_tiny`
- `swin_small`
- `coat_tiny`
- `coat_lite_tiny`
- `convnext_tiny`

## Inferencia sobre una imagen

### Keras

```bash
python 4_Test_Imagen_CNN.py
```

### PyTorch / TIMM

```bash
python 5_Test_Imagen_Transformer.py
```

En ambos scripts puedes cambiar:

- la ruta del modelo guardado en `models/`
- la ruta de la imagen de prueba

## Modelos guardados

La carpeta `models/` se usa para almacenar salidas de entrenamiento y checkpoints, por ejemplo:

- `modelo_vgg16_imagenet_frozen.h5`
- `modelo_vit_tiny_imagenet_frozen.pth`

## Notas

- Los scripts usan rutas relativas, así que conviene ejecutarlos desde la raíz del proyecto.
- Si cambias el nombre o la estructura de las carpetas del dataset, también debes ajustar las rutas dentro del código.
- El entrenamiento y la inferencia dependen del tamaño de imagen configurado en cada script, así que conviene mantener consistencia entre entrenamiento y prueba.
