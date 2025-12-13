"""
INSTRUCCIONES DE USO:
Script que analiza las trayectorias exitosas guardadas y genera estadísticas.
Crea un modelo de referencia basado en las acciones exitosas del usuario.

ORDEN DE EJECUCIÓN: Después de control_manual_parking.py
Comando: python analizar_trayectorias_referencia.py

El script:
- Lee las trayectorias guardadas en trayectorias_referencia/
- Analiza patrones de acciones exitosas
- Calcula estadísticas de rendimiento
- Genera un informe de referencia
"""

import json
import os
import numpy as np
from pathlib import Path
from collections import Counter

def cargar_trayectorias():
    """Carga todas las trayectorias guardadas"""
    directorio = "trayectorias_referencia"
    
    if not os.path.exists(directorio):
        print("❌ No se encontraron trayectorias guardadas")
        print(f"   Ejecuta primero: python control_manual_parking.py")
        return None
    
    archivos = list(Path(directorio).glob("parking_exitoso_*.json"))
    
    if not archivos:
        print("❌ No hay trayectorias exitosas en el directorio")
        return None
    
    trayectorias = []
    for archivo in sorted(archivos):
        try:
            with open(archivo, 'r') as f:
                datos = json.load(f)
                trayectorias.append(datos)
        except Exception as e:
            print(f"  Error al leer {archivo}: {e}")
    
    return trayectorias

def analizar_trayectorias(trayectorias):
    """Analiza las trayectorias y genera estadísticas"""
    
    print("\n" + "="*70)
    print("ANÁLISIS DE TRAYECTORIAS EXITOSAS")
    print("="*70)
    
    print(f"\n📊 Trayectorias cargadas: {len(trayectorias)}")
    
    if len(trayectorias) == 0:
        print("❌ No hay trayectorias para analizar")
        return
    
    # Estadísticas generales
    recompensas = [t['recompensa_total'] for t in trayectorias]
    pasos_lista = [t['pasos'] for t in trayectorias]
    
    print("\n--- ESTADÍSTICAS GENERALES ---")
    print(f"Recompensa promedio: {np.mean(recompensas):.2f}")
    print(f"Recompensa máxima: {np.max(recompensas):.2f}")
    print(f"Recompensa mínima: {np.min(recompensas):.2f}")
    print(f"\nPasos promedio: {np.mean(pasos_lista):.1f}")
    print(f"Pasos máximo: {np.max(pasos_lista)}")
    print(f"Pasos mínimo: {np.min(pasos_lista)}")
    
    # Análisis de acciones
    print("\n--- ANÁLISIS DE ACCIONES ---")
    nombres_acciones = ["Avanzar", "Frenar", "Girar Izq", "Girar Der", "No hacer nada"]
    
    for idx, tray in enumerate(trayectorias, 1):
        acciones = [paso['accion'] for paso in tray['trayectoria']]
        contador = Counter(acciones)
        
        print(f"\nTrayectoria {idx} ({tray['pasos']} pasos):")
        for accion, cantidad in sorted(contador.items()):
            porcentaje = (cantidad / len(acciones)) * 100
            print(f"  {nombres_acciones[accion]}: {cantidad} ({porcentaje:.1f}%)")
    
    # Patrón de acciones más común (promedio)
    print("\n--- DISTRIBUCIÓN PROMEDIO DE ACCIONES ---")
    todas_acciones = []
    for tray in trayectorias:
        todas_acciones.extend([paso['accion'] for paso in tray['trayectoria']])
    
    contador_total = Counter(todas_acciones)
    print("Distribución general de acciones en todas las trayectorias:")
    for accion, cantidad in sorted(contador_total.items()):
        porcentaje = (cantidad / len(todas_acciones)) * 100
        print(f"  {nombres_acciones[accion]}: {porcentaje:.1f}%")
    
    # Generar modelo de referencia
    print("\n--- GENERANDO MODELO DE REFERENCIA ---")
    generar_modelo_referencia(trayectorias, contador_total)

def generar_modelo_referencia(trayectorias, contador_acciones):
    """Genera un modelo de referencia basado en las trayectorias exitosas"""
    
    # Seleccionar la mejor trayectoria (más recompensa)
    mejor_idx = np.argmax([t['recompensa_total'] for t in trayectorias])
    mejor_tray = trayectorias[mejor_idx]
    
    modelo_referencia = {
        'tipo': 'modelo_referencia_usuario',
        'descripcion': 'Modelo de referencia generado a partir de trayectorias exitosas del usuario',
        'fecha_generacion': mejor_tray['timestamp'],
        'num_trayectorias_usadas': len(trayectorias),
        'mejor_trayectoria': {
            'pasos': mejor_tray['pasos'],
            'recompensa': mejor_tray['recompensa_total'],
            'timestamp': mejor_tray['timestamp']
        },
        'estadisticas': {
            'recompensa_promedio': float(np.mean([t['recompensa_total'] for t in trayectorias])),
            'pasos_promedio': float(np.mean([t['pasos'] for t in trayectorias])),
            'trayectorias_exitosas': len(trayectorias)
        },
        'distribucion_acciones': dict(contador_acciones),
        'acciones_labels': [
            "Avanzar",
            "Frenar",
            "Girar Izquierda",
            "Girar Derecha",
            "No hacer nada"
        ]
    }
    
    # Guardar modelo de referencia
    archivo_modelo = "trayectorias_referencia/modelo_referencia.json"
    try:
        with open(archivo_modelo, 'w') as f:
            json.dump(modelo_referencia, f, indent=2)
        print(f"\n Modelo de referencia guardado en: {archivo_modelo}")
    except Exception as e:
        print(f"\n❌ Error al guardar modelo de referencia: {e}")
        return
    
    # Imprimir resumen
    print("\n--- RESUMEN DEL MODELO DE REFERENCIA ---")
    print(f"Trayectorias exitosas utilizadas: {len(trayectorias)}")
    print(f"Recompensa promedio: {modelo_referencia['estadisticas']['recompensa_promedio']:.2f}")
    print(f"Pasos promedio: {modelo_referencia['estadisticas']['pasos_promedio']:.1f}")
    print("\nDistribución de acciones más efectiva:")
    nombres = modelo_referencia['acciones_labels']
    for accion_id, cantidad in sorted(modelo_referencia['distribucion_acciones'].items()):
        accion_id = int(accion_id)
        print(f"  {nombres[accion_id]}: {cantidad} veces")
    
    print("\n" + "="*70)
    print("Este modelo de referencia puede ser usado por los algoritmos de RL")
    print("para comparar su desempeño con el rendimiento del usuario.")
    print("="*70)

def main():
    """Función principal"""
    print("="*70)
    print("ANALIZADOR DE TRAYECTORIAS DE REFERENCIA")
    print("="*70)
    
    # Cargar trayectorias
    trayectorias = cargar_trayectorias()
    
    if trayectorias is None or len(trayectorias) == 0:
        print("\n No hay trayectorias para analizar")
        print("\nPaso 1: Ejecuta control_manual_parking.py")
        print("Paso 2: Logra un parking exitoso")
        print("Paso 3: Guarda la trayectoria (presiona S)")
        print("Paso 4: Ejecuta este script nuevamente")
        return
    
    # Analizar trayectorias
    analizar_trayectorias(trayectorias)
    
    print("\n" + "="*70)
    print("ANÁLISIS COMPLETADO")
    print("="*70)

if __name__ == "__main__":
    main()

