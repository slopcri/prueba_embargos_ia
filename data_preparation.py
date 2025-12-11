# data_preparation.py
# ============================================================================
# PREPARACIÓN DE DATOS PARA CLASIFICACIÓN DE DOCUMENTOS LEGALES
# ============================================================================
# Este script prepara los datos para entrenar el clasificador:
# - Carga datos reales o genera datos sintéticos
# - Divide en conjuntos de entrenamiento y evaluación
# - Guarda las etiquetas para el clasificador
# ============================================================================

import pandas as pd
from sklearn.model_selection import train_test_split
import os
import json

# ============================================================================
# 1. CONFIGURACIÓN Y RUTAS
# ============================================================================

# Rutas de archivos
REAL_DATA_PATH = "data/real_dataset.csv"          # Dataset real (si existe)
SYNTHETIC_DATA_PATH = "data/synthetic_dataset.csv"  # Dataset sintético generado
TRAIN_DATA_PATH = "data/train_data.csv"           # Datos de entrenamiento (80%)
EVAL_DATA_PATH = "data/eval_data.csv"             # Datos de evaluación (20%)

# Configuración para generación sintética
DATASET_SIZE = 200  # Número total de muestras sintéticas a generar

# Categorías de documentos legales a clasificar
CATEGORIES = ["Embargo", "Desembargo", "Requerimiento", "Traslado"]

# ============================================================================
# 2. PLANTILLAS PARA GENERACIÓN DE DATOS SINTÉTICOS
# ============================================================================

# Plantillas de texto para cada categoría
# Estas se usan solo si no existe un dataset real
TEMPLATES = {
    "Embargo": [
        "El Juez dicta la orden de retención de fondos...", 
        "Se procede a la incautación de bienes muebles..."
    ],
    "Desembargo": [
        "El juzgado ordena el levantamiento de las medidas cautelares...", 
        "Se libera el bien raíz previamente sujeto a embargo."
    ],
    "Requerimiento": [
        "Se le requiere presentar la documentación faltante...", 
        "Notificación de la obligación de comparecer ante la corte..."
    ],
    "Traslado": [
        "Se remite oficio al Juzgado 982625 de Ejecución para la continuación del trámite...", 
        "El juzgado ordena remitir el expediente al despacho judicial de origen"
    ],
}

# Crear directorio de datos si no existe
os.makedirs("data", exist_ok=True)

# ============================================================================
# 3. FUNCIONES AUXILIARES
# ============================================================================

def generate_synthetic_data():
    """
    Genera un dataset sintético de respaldo.
    
    Esta función crea datos artificiales cuando no hay datos reales disponibles.
    Usa las plantillas definidas arriba para generar textos de ejemplo.
    
    Returns:
        DataFrame con columnas 'text' y 'label'
    """
    print("\n🔧 Generando datos sintéticos...")
    
    texts = []
    labels = []
    
    # Calcular cuántas muestras generar por categoría
    samples_per_category = DATASET_SIZE // len(CATEGORIES)
    
    # Generar muestras para cada categoría
    for category, templates in TEMPLATES.items():
        for i in range(samples_per_category):
            # Rotar entre las plantillas disponibles
            template = templates[i % len(templates)]
            # Agregar un identificador único
            text = f"{template} (Ref: DOC-{category}-{i+1})"
            texts.append(text)
            labels.append(category)
    
    print(f"   ✓ Generadas {len(texts)} muestras sintéticas")
    return pd.DataFrame({'text': texts, 'label': labels})


def prepare_dataset(df, source_name):
    """
    Divide el DataFrame en conjuntos de entrenamiento y evaluación.
    
    Realiza una división estratificada (mantiene la proporción de clases)
    y guarda los archivos CSV resultantes.
    
    Args:
        df: DataFrame con columnas 'text' y 'label'
        source_name: Nombre descriptivo del origen de datos (para logging)
        
    Returns:
        Lista de etiquetas únicas encontradas en el dataset
    """
    print(f"\n{'='*70}")
    print(f"📊 Dataset cargado: {source_name}")
    print(f"{'='*70}")
    print(f"   Total de muestras: {len(df)}")
    
    # ----------------------------------------------------------------
    # PASO 1: Normalizar nombres de columnas
    # ----------------------------------------------------------------
    # Asegurar que las columnas se llamen 'text' y 'label'
    df.columns = ['text', 'label'] 
    
    # ----------------------------------------------------------------
    # PASO 2: División estratificada
    # ----------------------------------------------------------------
    # Dividir en 80% entrenamiento y 20% evaluación
    # stratify=df['label'] asegura que cada clase mantenga su proporción
    print("\n🔀 Dividiendo dataset (80% entrenamiento, 20% evaluación)...")
    train_df, eval_df = train_test_split(
        df, 
        test_size=0.2,              # 20% para evaluación
        stratify=df['label'],       # Mantener proporción de clases
        random_state=42             # Semilla para reproducibilidad
    )
    
    # ----------------------------------------------------------------
    # PASO 3: Guardar archivos CSV
    # ----------------------------------------------------------------
    print(f"\n💾 Guardando archivos...")
    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    eval_df.to_csv(EVAL_DATA_PATH, index=False)
    print(f"   ✓ Entrenamiento: {TRAIN_DATA_PATH} ({len(train_df)} muestras)")
    print(f"   ✓ Evaluación: {EVAL_DATA_PATH} ({len(eval_df)} muestras)")
    
    # ----------------------------------------------------------------
    # PASO 4: Mostrar distribución de etiquetas
    # ----------------------------------------------------------------
    print(f"\n📈 Distribución de etiquetas en entrenamiento:")
    print(train_df['label'].value_counts())
    
    # Retornar lista de etiquetas únicas
    return list(df['label'].unique())


# ============================================================================
# 4. EJECUCIÓN PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🗂️  PREPARACIÓN DE DATOS - CLASIFICADOR DE DOCUMENTOS")
    print("="*70)
    
    # ----------------------------------------------------------------
    # OPCIÓN 1: Intentar cargar dataset real
    # ----------------------------------------------------------------
    if os.path.exists(REAL_DATA_PATH):
        print(f"\n✅ Archivo real '{REAL_DATA_PATH}' encontrado.")
        print("📂 Cargando datos reales...")
        
        try:
            # Intentar cargar el archivo CSV real
            df = pd.read_csv(REAL_DATA_PATH)
            
            # Renombrar columnas al formato esperado
            df.columns = ['text', 'label'] 
            
            # Guardar una copia como dataset sintético (por convención)
            df.to_csv(SYNTHETIC_DATA_PATH, index=False) 
            
            # Preparar y dividir el dataset
            final_labels = prepare_dataset(df, "Real")
            
        except Exception as e:
            # Si hay error al cargar datos reales, usar sintéticos
            print(f"\n❌ ERROR al cargar el dataset real: {e}")
            print("🔄 Generando dataset sintético como respaldo...")
            
            df = generate_synthetic_data()
            df.to_csv(SYNTHETIC_DATA_PATH, index=False)
            final_labels = prepare_dataset(df, "Sintético (Fallback)")
    
    # ----------------------------------------------------------------
    # OPCIÓN 2: Generar dataset sintético
    # ----------------------------------------------------------------
    else:
        print(f"\n⚠️  Archivo real '{REAL_DATA_PATH}' NO encontrado.")
        print("🔧 Generando datos sintéticos...")
        
        df = generate_synthetic_data()
        df.to_csv(SYNTHETIC_DATA_PATH, index=False)
        final_labels = prepare_dataset(df, "Sintético")

    # ----------------------------------------------------------------
    # PASO FINAL: Guardar etiquetas en JSON
    # ----------------------------------------------------------------
    # Guardar las etiquetas para que el clasificador las pueda leer
    # Esto asegura que ambos scripts usen exactamente las mismas etiquetas
    print(f"\n💾 Guardando etiquetas en data/labels.json...")
    with open("data/labels.json", 'w', encoding='utf-8') as f:
        json.dump(final_labels, f, ensure_ascii=False, indent=2)
    
    print(f"   ✓ Etiquetas guardadas: {final_labels}")
    
    # ----------------------------------------------------------------
    # Resumen final
    # ----------------------------------------------------------------
    print("\n" + "="*70)
    print("✨ PREPARACIÓN DE DATOS COMPLETADA")
    print("="*70)
    print(f"\n📁 Archivos generados:")
    print(f"   • {TRAIN_DATA_PATH}")
    print(f"   • {EVAL_DATA_PATH}")
    print(f"   • data/labels.json")
    print(f"\n🎯 Siguiente paso: Ejecutar document_classifier.py para entrenar el modelo")
    print("="*70 + "\n")