# prueba_embargos_ia

Este proyecto implementa un clasificador de texto para documentos legales breves (e.g., Embargo, Desembargo, Requerimiento, Traslado) utilizando la arquitectura **BERT** con fine-tuning a través del _framework_ Hugging Face Transformers.

El sistema está configurado para priorizar un dataset real (`data/real_dataset.csv`) si existe, y usar datos sintéticos de respaldo si no se encuentra, facilitando la implementación de un flujo de aprendizaje continuo.

---

## 🚀 Stack Tecnológico

- **Lenguaje:** Python
- **Framework Principal:** Hugging Face Transformers (PyTorch Backend)
- **Modelo Base:** `distilbert/distilbert-base-uncased`
- **Gestión de Entorno:** `uv`
- **Métricas:** Accuracy, Precision, Recall, F1-Score.

---

## ⚙️ Instrucciones de Instalación y Ejecución

# Crear el entorno

uv venv

# Instalar dependencias

uv pip install pandas scikit-learn transformers datasets torch

# Activar entorno

.\.venv\Scripts\activate

# Preparar entrenamiento

python data_preparation.py

# Ejecutar modelo

python document_classifier.py

# Desactivar entorno

deactivate

```

```
