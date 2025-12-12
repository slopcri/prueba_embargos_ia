# Clasificador de Documentos Legales con BERT

Sistema de clasificación automática de documentos legales utilizando modelos de lenguaje transformers (BERT) con fine-tuning para categorizar textos relacionados con procesos judiciales.

Este proyecto implementa un clasificador de texto especializado en documentos legales que utiliza la arquitectura **BERT** (Bidirectional Encoder Representations from Transformers) para categorizar automáticamente documentos en las siguientes categorías:

- **Embargo**: Órdenes de retención o incautación de bienes
- **Desembargo**: Levantamiento de medidas cautelares
- **Requerimiento**: Notificaciones y solicitudes de documentación
- **Traslado**: Remisión de expedientes entre juzgados

El sistema está diseñado para:

- Entrenar modelos personalizados con fine-tuning sobre BERT preentrenado en español
- Clasificar nuevos documentos con alta precisión
- Adaptarse a datos reales o generar datos sintéticos para pruebas
- Aprovechar GPU cuando está disponible para acelerar el entrenamiento

---

## Stack Tecnológico

### Lenguaje y Framework Principal

- **Python 3.12+**
- **PyTorch**: Backend para computación de tensores y redes neuronales
- **Hugging Face Transformers**: Framework para modelos de lenguaje

### Modelo Base

- **dccuchile/bert-base-spanish-wwm-cased**: Modelo BERT optimizado para español

### Bibliotecas Clave

- **transformers**: Modelos preentrenados y arquitecturas transformer
- **datasets**: Gestión eficiente de conjuntos de datos
- **accelerate**: Optimización y aceleración de entrenamiento con GPU
- **pandas**: Manipulación de datos tabulares
- **scikit-learn**: División de datos y métricas de evaluación

### Métricas de Evaluación

- Accuracy (Precisión global)
- Precision (Precisión por clase)
- Recall (Sensibilidad)
- F1-Score (Media armónica de precisión y recall)

### Gestión de Entorno

- **UV**: Gestor rápido de paquetes y entornos virtuales de Python

---

## Instalación

### 1. Clonar el repositorio

```bash
git clone <repository-url>
cd prueba_embargos_ia
```

### 2. Crear entorno virtual

```bash
uv venv
```

### 3. Activar el entorno virtual

```bash
# Windows
.\.venv\Scripts\activate

# Linux/MacOS
source .venv/bin/activate
```

### 4. Instalar dependencias

```bash
uv pip install pandas scikit-learn transformers datasets torch accelerate
```

**Nota**: Si tienes GPU compatible con CUDA, asegúrate de tener instalado CUDA Toolkit para aprovechar la aceleración por GPU.

---

## Orden de Ejecución

### **Paso 1: Preparación de Datos**

```bash
python data_preparation.py
```

** Entrada:**

- Archivo opcional: `data/real_dataset.csv` (si existe, con columnas `text` y `label`)
- Si no existe, el sistema genera datos sintéticos automáticamente

** Proceso:**

1. Detecta si existe un dataset real en `data/real_dataset.csv`
2. Si existe, lo carga y valida las columnas
3. Si no existe o hay error, genera 200 muestras sintéticas usando plantillas predefinidas
4. Divide los datos en 80% entrenamiento y 20% evaluación (división estratificada)
5. Guarda las etiquetas únicas en formato JSON

** Salida:**

- `data/train_data.csv`: Conjunto de entrenamiento (80% de los datos)
- `data/eval_data.csv`: Conjunto de evaluación (20% de los datos)
- `data/labels.json`: Lista de etiquetas únicas del dataset
- `data/synthetic_dataset.csv`: Copia del dataset procesado

---

### **Paso 2: Entrenamiento del Modelo**

```bash
python document_classifier.py
```

** Entrada:**

- `data/train_data.csv`: Datos de entrenamiento
- `data/eval_data.csv`: Datos de evaluación
- Modelo base preentrenado: `dccuchile/bert-base-spanish-wwm-cased` (descarga automática desde Hugging Face)

** Proceso:**

1. **Detección de Hardware**: Identifica si hay GPU disponible (CUDA)
2. **Carga del Modelo**: Descarga y prepara el modelo BERT base para español
3. **Tokenización**: Convierte los textos en tokens numéricos
4. **Configuración de Entrenamiento**:
   - GPU: batch_size=16, fp16=True (precisión mixta), 3 épocas
   - CPU: batch_size=4, fp16=False, 3 épocas
5. **Fine-tuning**: Ajusta el modelo con los datos de entrenamiento
6. **Evaluación**: Calcula métricas (accuracy, precision, recall, F1) en el conjunto de evaluación
7. **Guardado del Modelo**: Exporta el modelo entrenado

** Salida:**

- `model_output/`: Directorio con el modelo entrenado completo
  - `pytorch_model.bin`: Pesos del modelo
  - `config.json`: Configuración del modelo
  - `tokenizer_config.json`: Configuración del tokenizador
  - Archivos de vocabulario
- `inference_results.json`: Resultados de inferencia en textos de ejemplo
- Métricas de evaluación en consola

---

### **Paso 3: Inferencia con Modelo Entrenado** (Opcional)

```bash
python run_inference.py
```

** Entrada:**

- `model_output/`: Modelo previamente entrenado
- Lista de textos a clasificar (definidos en el script o modificables)

** Proceso:**

1. Carga el modelo entrenado desde `model_output/`
2. Tokeniza los textos de entrada
3. Ejecuta la predicción en GPU/CPU según disponibilidad
4. Calcula probabilidades para cada categoría
5. Selecciona la categoría con mayor probabilidad

** Salida:**

- `inference_results.json`: Resultados detallados con:
  - Texto original
  - Categoría predicha
  - Probabilidad de confianza
  - Probabilidades para todas las categorías
- Resumen en consola con predicciones

---

## Estructura del Proyecto

```
prueba_embargos_ia/
├── data/                           # Datos de entrenamiento y evaluación
│   ├── train_data.csv             # Conjunto de entrenamiento (generado)
│   ├── eval_data.csv              # Conjunto de evaluación (generado)
│   ├── labels.json                # Etiquetas del dataset (generado)
│   ├── real_dataset.csv           # Dataset real (opcional)
│   └── synthetic_dataset.csv      # Dataset sintético (generado)
│
├── model_output/                   # Modelo entrenado (generado)
│   ├── pytorch_model.bin          # Pesos del modelo
│   ├── config.json                # Configuración
│   └── ...
│
├── data_preparation.py            # Script de preparación de datos
├── document_classifier.py         # Script de entrenamiento y clasificación
├── run_inference.py               # Script de inferencia standalone
├── inference_results.json         # Resultados de clasificación (generado)
├── README.md                      # Este archivo
└── .gitignore                     # Archivos ignorados por Git
```

---

## Métricas de Evaluación

El modelo genera las siguientes métricas durante la evaluación:

- **eval_loss**: Pérdida en el conjunto de evaluación
- **eval_accuracy**: Porcentaje de predicciones correctas
- **eval_f1**: F1-Score (balance entre precisión y recall)
- **eval_precision**: Precisión promedio
- **eval_recall**: Recall promedio
- **eval_runtime**: Tiempo de ejecución de la evaluación

---

## Uso del Modelo Entrenado

Una vez entrenado el modelo, puedes clasificar nuevos documentos modificando la lista `new_texts_for_inference` en `run_inference.py` o integrando el clasificador en tu aplicación:

```python
from document_classifier import DocumentClassifier

# Cargar modelo entrenado
classifier = DocumentClassifier(model_path="model_output")

# Clasificar nuevos textos
textos = [
    "El Juez ordena el embargo de los bienes del demandado",
    "Se requiere presentar la documentación faltante ante el juzgado"
]

resultados = classifier.infer(textos)
```

---

## Optimización con GPU

El sistema detecta automáticamente si hay una GPU disponible y ajusta la configuración:

- **Con GPU**: Entrenamiento ~10-20x más rápido, usa precisión mixta (fp16)
- **Sin GPU**: Configuración conservadora para CPU

Para verificar la detección de GPU, revisa los mensajes al iniciar el entrenamiento.

---

## Aprendizaje Continuo

Para reentrenar el modelo con nuevos datos:

1. Agrega tus datos reales en `data/real_dataset.csv` (formato: `text,label`)
2. Ejecuta nuevamente `python data_preparation.py`
3. Ejecuta `python document_classifier.py` para reentrenar

---

## 📝 Notas Importantes

- El modelo base se descarga automáticamente desde Hugging Face (~400MB)
- El entrenamiento puede tardar varios minutos dependiendo del hardware
- Los datos sintéticos son solo para pruebas; para producción, usa datos reales
- El modelo entrenado se guarda en `model_output/` y puede reutilizarse sin reentrenar
