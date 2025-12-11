# run_inference.py
# ============================================================================
# SCRIPT DE INFERENCIA - Usar modelo ya entrenado para clasificar textos
# ============================================================================
# Este script carga el modelo previamente entrenado y ejecuta predicciones
# sobre textos de prueba sin necesidad de re-entrenar.
# ============================================================================

import json
from document_classifier import DocumentClassifier

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

# Ruta donde se guardó el modelo entrenado
MODEL_PATH = "./model_output"

# Ruta donde se guardarán los resultados
RESULTS_JSON_PATH = "inference_results.json"

# ============================================================================
# TEXTOS DE PRUEBA
# ============================================================================

# Puedes modificar estos textos o agregar más
textos_de_prueba = [
    "El juzgado dispone el levantamiento de la medida de embargo sobre la cuenta 364007.",
    "Se decreta medida cautelar de embargo sobre los bienes de Suárez.",
    "Se autoriza al banco Bancolombia a desbloquear los fondos retenidos judicialmente",
    "Se dispone el traslado del expediente al nuevo juzgado según reparto",
    "Se solicita al banco Davivienda enviar los estados de cuenta de los últimos tres meses",
]

# ============================================================================
# EJECUCIÓN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🔮 INFERENCIA CON MODELO ENTRENADO")
    print("="*70)
    
    # Cargar el modelo previamente entrenado
    print(f"\n📦 Cargando modelo desde {MODEL_PATH}...")
    try:
        classifier = DocumentClassifier(model_path=MODEL_PATH)
        print("✅ Modelo cargado exitosamente")
    except Exception as e:
        print(f"❌ Error al cargar el modelo: {e}")
        print("\n⚠️  Asegúrate de haber entrenado el modelo primero ejecutando:")
        print("   python document_classifier.py")
        exit(1)
    
    # Ejecutar inferencia
    print(f"\n🧪 Clasificando {len(textos_de_prueba)} textos...")
    resultados = classifier.infer(textos_de_prueba)
    
    # Guardar resultados en JSON
    print(f"\n💾 Guardando resultados en {RESULTS_JSON_PATH}...")
    with open(RESULTS_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(resultados, f, ensure_ascii=False, indent=4)
    
    print("✅ Resultados guardados exitosamente")
    
    # Mostrar resumen
    print("\n" + "="*70)
    print("📊 RESUMEN DE PREDICCIONES")
    print("="*70)
    for i, resultado in enumerate(resultados, 1):
        pred = resultado['prediccion']
        print(f"\n{i}. Texto: {resultado['texto'][:50]}...")
        print(f"   → Tipo: {pred['tipo_documento']}")
        print(f"   → Confianza: {pred['probabilidad']*100:.2f}%")
    
    print("\n" + "="*70)
    print("✨ PROCESO COMPLETADO")
    print("="*70 + "\n")
