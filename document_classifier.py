# document_classifier.py
# ============================================================================
# CLASIFICADOR DE DOCUMENTOS LEGALES CON BERT
# ============================================================================
# Este script implementa un clasificador de documentos legales usando BERT
# pre-entrenado en español. Soporta entrenamiento con GPU/CPU automático.
# ============================================================================

import pandas as pd
import numpy as np
import json
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from datasets import Dataset
import os

# ============================================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================================

# Modelo DistilBERT español
MODEL_NAME = "distilbert/distilbert-base-uncased" 

# Directorios y rutas de archivos
OUTPUT_DIR = "./model_output"              # Donde se guardará el modelo entrenado
TRAIN_DATA_PATH = "data/train_data.csv"    # Datos de entrenamiento
EVAL_DATA_PATH = "data/eval_data.csv"      # Datos de evaluación
RESULTS_JSON_PATH = "inference_results.json"  # Resultados de predicciones
LABELS_JSON_PATH = "data/labels.json"      # Etiquetas de clasificación

# ============================================================================
# 2. DETECCIÓN Y CONFIGURACIÓN DE DISPOSITIVO (GPU/CPU)
# ============================================================================

def detect_device():
    # Verificar disponibilidad de CUDA/GPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
        num_gpus = torch.cuda.device_count()
        
        # Limpiar memoria GPU antes de empezar
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
        print(f"⚠️  NO SE DETECTÓ GPU - Usando CPU")
    return device

# Detectar y configurar el dispositivo
device = detect_device()

# ============================================================================
# 3. CARGA DINÁMICA DE ETIQUETAS
# ============================================================================

# Cargar las etiquetas desde el archivo JSON generado por data_preparation.py
try:
    with open(LABELS_JSON_PATH, 'r') as f:
        LABELS = json.load(f)
    print(f"✅ Etiquetas cargadas: {LABELS}")
except FileNotFoundError:
    print(f"❌ ERROR: No se encontró {LABELS_JSON_PATH}. Ejecute data_preparation.py primero.")
    exit()

# Crear mapeos bidireccionales entre etiquetas y IDs numéricos
# Ejemplo: {"Embargo": 0, "Desembargo": 1, ...}
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
# Ejemplo: {0: "Embargo", 1: "Desembargo", ...}
ID_TO_LABEL = {i: label for i, label in enumerate(LABELS)}

# ============================================================================
# 4. CLASE PRINCIPAL DEL CLASIFICADOR
# ============================================================================

class DocumentClassifier:
    """
    Clasificador de documentos legales basado en BERT.
    
    Esta clase maneja:
    - Carga del modelo pre-entrenado
    - Fine-tuning (entrenamiento específico) con datos propios
    - Inferencia (predicción) sobre nuevos textos
    - Uso automático de GPU si está disponible
    """
    
    def __init__(self, model_path=None):
        """
        Inicializa el tokenizador y el modelo.
        
        Args:
            model_path: Ruta a un modelo ya entrenado. Si es None, carga el modelo base.
        """
        # El tokenizador convierte texto en números (tokens) que el modelo entiende
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME if model_path is None else model_path
        )
        
        # Cargar el modelo BERT para clasificación de secuencias
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME if model_path is None else model_path,
            num_labels=len(LABELS),      # Número de categorías a clasificar
            id2label=ID_TO_LABEL,        # Mapeo de ID a etiqueta
            label2id=LABEL_TO_ID         # Mapeo de etiqueta a ID
        )
        
        # 🚀 MOVER EL MODELO A GPU SI ESTÁ DISPONIBLE
        self.model.to(device)
        # Guardar referencia al dispositivo
        self.device = device

    def _tokenize_function(self, examples):
        """
        Función de tokenización para convertir texto en tokens.
        
        Args:
            examples: Diccionario con textos a tokenizar
            
        Returns:
            Diccionario con tokens, máscaras de atención, etc.
        """
        return self.tokenizer(
            examples["text"], 
            padding="max_length",  # Rellenar hasta longitud máxima
            truncation=True        # Truncar si excede longitud máxima
        )

    def _compute_metrics(self, pred):
        """
        Calcula métricas de evaluación del modelo.
        
        Métricas calculadas:
        - Accuracy: % de predicciones correctas
        - Precision: De las predicciones positivas, cuántas son correctas
        - Recall: De los casos positivos reales, cuántos se detectaron
        - F1: Media armónica entre precision y recall
        
        Args:
            pred: Objeto con predicciones y etiquetas reales
            
        Returns:
            Diccionario con las métricas calculadas
        """
        labels = pred.label_ids  # Etiquetas reales
        preds = np.argmax(pred.predictions, axis=1)  # Predicciones (clase con mayor probabilidad)
        
        # Calcular precision, recall y F1 con promedio ponderado
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, 
            average='weighted',  # Promedio ponderado por número de muestras
            zero_division=0      # Evitar división por cero
        )
        
        # Calcular accuracy
        acc = accuracy_score(labels, preds)
        
        return {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }

    def train_model(self, train_df_path, eval_df_path):
        """
        Realiza el fine-tuning del modelo con datos específicos.
        
        Args:
            train_df_path: Ruta al archivo CSV con datos de entrenamiento
            eval_df_path: Ruta al archivo CSV con datos de evaluación
            
        Returns:
            Diccionario con métricas de evaluación final
        """
        # ----------------------------------------------------------------
        # PASO 1: Cargar datos desde archivos CSV
        # ----------------------------------------------------------------
        train_df = pd.read_csv(train_df_path)
        eval_df = pd.read_csv(eval_df_path)
        # ----------------------------------------------------------------
        # PASO 2: Mapear etiquetas de texto a IDs numéricos
        # ----------------------------------------------------------------
        # Ejemplo: "Embargo" -> 0, "Desembargo" -> 1, etc.
        train_df['label'] = train_df['label'].map(LABEL_TO_ID)
        eval_df['label'] = eval_df['label'].map(LABEL_TO_ID)

        # ----------------------------------------------------------------
        # PASO 3: Convertir DataFrames a formato Dataset de Hugging Face
        # ----------------------------------------------------------------
        train_dataset = Dataset.from_pandas(train_df)
        eval_dataset = Dataset.from_pandas(eval_df)

        # ----------------------------------------------------------------
        # PASO 4: Tokenizar los textos
        # ----------------------------------------------------------------
        # Convertir texto a tokens numéricos que el modelo puede procesar
        tokenized_train = train_dataset.map(self._tokenize_function, batched=True)
        tokenized_eval = eval_dataset.map(self._tokenize_function, batched=True)
        
        # ----------------------------------------------------------------
        # PASO 5: Configurar parámetros de entrenamiento
        # ----------------------------------------------------------------
        # Ajustar parámetros según el dispositivo disponible
        if torch.cuda.is_available():
            # Configuración optimizada para GPU
            batch_size = 16          # Batch size mayor para GPU
            gradient_accumulation = 2  # Acumular gradientes para simular batch más grande
            use_fp16 = True          # Precisión mixta para mayor velocidad
            num_workers = 4          # Más workers para carga de datos en paralelo
        else:
            # Configuración conservadora para CPU
            batch_size = 4           # Batch size menor para CPU
            gradient_accumulation = 1  # Sin acumulación de gradientes
            use_fp16 = False         # CPU no soporta fp16
            num_workers = 0          # Sin paralelización en CPU
        
        training_args = TrainingArguments(
            output_dir=OUTPUT_DIR,                    # Directorio para guardar checkpoints
            num_train_epochs=4,                       # Número de épocas (pasadas completas por los datos)
            per_device_train_batch_size=batch_size,   # Tamaño de lote para entrenamiento (dinámico)
            per_device_eval_batch_size=batch_size,    # Tamaño de lote para evaluación (dinámico)
            gradient_accumulation_steps=gradient_accumulation,  # Acumulación de gradientes
            warmup_steps=100,                         # Pasos de calentamiento para learning rate
            weight_decay=0.01,                        # Regularización L2
            logging_dir='./logs',                     # Directorio para logs de TensorBoard
            logging_steps=10,                         # Frecuencia de logging
            eval_strategy="epoch",                    # Evaluar al final de cada época
            save_strategy="epoch",                    # Guardar modelo al final de cada época
            load_best_model_at_end=True,              # Cargar el mejor modelo al finalizar
            metric_for_best_model='f1',               # Métrica para determinar el mejor modelo
            learning_rate=2e-5,                       # Tasa de aprendizaje
            seed=42,                                  # Semilla para reproducibilidad
            # CONFIGURACIÓN OPTIMIZADA PARA GPU
            fp16=use_fp16,                            # Usar precisión mixta (float16) si hay GPU
            dataloader_pin_memory=False,              # Desactivar pin_memory para evitar warnings
            dataloader_num_workers=num_workers,       # Workers para carga de datos en paralelo
            # Optimizaciones adicionales
            gradient_checkpointing=False,             # Activar si hay problemas de memoria
            optim="adamw_torch",                      # Optimizador AdamW de PyTorch
        )

        # ----------------------------------------------------------------
        # PASO 6: Inicializar el Trainer
        # ----------------------------------------------------------------
        trainer = Trainer(
            model=self.model,                         # Modelo a entrenar
            args=training_args,                       # Argumentos de entrenamiento
            train_dataset=tokenized_train,            # Dataset de entrenamiento
            eval_dataset=tokenized_eval,              # Dataset de evaluación
            processing_class=self.tokenizer,          # Tokenizador
            compute_metrics=self._compute_metrics,    # Función para calcular métricas
        )

        # ----------------------------------------------------------------
        # PASO 7: Entrenar el modelo
        # ----------------------------------------------------------------
        trainer.train()       
        # ----------------------------------------------------------------
        # PASO 8: Evaluación final
        # ----------------------------------------------------------------
        eval_results = trainer.evaluate()
        
        print("\n" + "="*70)
        print("📈 RESULTADOS DE EVALUACIÓN FINAL:")
        print("="*70)
        for metric, value in eval_results.items():
            print(f"   {metric}: {value:.4f}")
        
        
        # ----------------------------------------------------------------
        # PASO 9: Guardar el modelo entrenado
        # ----------------------------------------------------------------
        self.model.save_pretrained(OUTPUT_DIR)
        self.tokenizer.save_pretrained(OUTPUT_DIR)
        return eval_results

    def infer(self, texts):
        """
        Ejecuta inferencia (predicción) sobre una lista de textos.
        
        Args:
            texts: Lista de strings con los textos a clasificar
            
        Returns:
            Lista de diccionarios con predicciones y probabilidades
        """        
        # ----------------------------------------------------------------
        # PASO 1: Tokenizar los textos de entrada
        # ----------------------------------------------------------------
        inputs = self.tokenizer(
            texts, 
            return_tensors="pt",      # Retornar tensores de PyTorch
            padding=True,             # Rellenar dinámicamente al tamaño del lote
            truncation=True           # Truncar si excede longitud máxima
        )
        
        # ----------------------------------------------------------------
        # PASO 2: Mover datos a GPU/CPU
        # ----------------------------------------------------------------
        # Asegurar que el modelo esté en el dispositivo correcto
        self.model.to(self.device)
        # Mover los inputs al mismo dispositivo que el modelo
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # ----------------------------------------------------------------
        # PASO 3: Ejecutar el modelo (sin calcular gradientes)
        # ----------------------------------------------------------------
        print_gpu_memory_usage()
        self.model.eval()  # Poner modelo en modo evaluación
        with torch.no_grad():  # Desactivar cálculo de gradientes (más rápido)
            outputs = self.model(**inputs)
        
        # ----------------------------------------------------------------
        # PASO 4: Procesar resultados
        # ----------------------------------------------------------------
        # Los logits son las salidas crudas del modelo
        logits = outputs.logits
        # Convertir logits a probabilidades usando softmax
        probabilities = torch.softmax(logits, dim=1)
        
        # ----------------------------------------------------------------
        # PASO 5: Formatear resultados
        # ----------------------------------------------------------------
        results = []
        for text, prob_tensor in zip(texts, probabilities):
            # Encontrar la clase con mayor probabilidad
            predicted_id = torch.argmax(prob_tensor).item()
            predicted_label = self.model.config.id2label[predicted_id]
            max_probability = prob_tensor[predicted_id].item()
            
            result = {
                "texto": text,
                "prediccion": {
                    "tipo_documento": predicted_label,
                    "probabilidad": round(max_probability, 4)
                }
            }
            results.append(result)
        return results


# ============================================================================
# 5. EJECUCIÓN PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    # ----------------------------------------------------------------
    # FASE 1: Entrenar el modelo
    # ----------------------------------------------------------------
    classifier = DocumentClassifier() 
    metrics = classifier.train_model(TRAIN_DATA_PATH, EVAL_DATA_PATH)
    
    # ----------------------------------------------------------------
    # FASE 2: Probar el modelo con textos de ejemplo
    # ----------------------------------------------------------------
    
    # Textos de prueba para inferencia
    new_texts_for_inference = [
        "El juzgado ordena el levantamiento de las medidas cautelares sobre la cuenta A-54.", 
        "Se le requiere presentar el documento de identidad en un plazo de 24 horas.",          
        "El Juez dicta la orden de retención de fondos por un valor de 10.000 USD.",         
        "Nota oficial informando sobre la nueva dirección del bufete legal.",                  
        "Se libera completamente el vehículo incautado por errores en el expediente.",          
    ]
    
    # Ejecutar inferencia
    inference_results = classifier.infer(new_texts_for_inference)
    
    # ----------------------------------------------------------------
    # FASE 3: Guardar resultados en archivo JSON
    # ----------------------------------------------------------------
    print(f"\n💾 Guardando resultados en {RESULTS_JSON_PATH}...")
    with open(RESULTS_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(inference_results, f, ensure_ascii=False, indent=4)