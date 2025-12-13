"""
INSTRUCCIONES DE USO:
Módulo de utilidad para detectar y seleccionar automáticamente GPU o CPU.

Este módulo detecta:
- Si CUDA (GPU NVIDIA) está disponible
- Si cuDNN (librería de GPU) está disponible
- Propiedades de la GPU
- Selecciona automáticamente el mejor dispositivo
"""

import torch
import torch.cuda as cuda

def obtener_dispositivo():
    """
    Detecta automáticamente y retorna el mejor dispositivo disponible.
    
    Returns:
        str: 'cuda' si GPU está disponible, 'cpu' si no
    """
    if cuda.is_available():
        return 'cuda'
    return 'cpu'

def obtener_info_dispositivo():
    """
    Obtiene información detallada del dispositivo disponible.
    
    Returns:
        dict: Información del dispositivo
    """
    info = {
        'dispositivo': obtener_dispositivo(),
        'cuda_disponible': cuda.is_available(),
        'cudnn_disponible': cuda.is_available() and torch.backends.cudnn.enabled,
        'num_gpus': cuda.device_count() if cuda.is_available() else 0,
        'version_pytorch': torch.__version__,
        'version_cuda': cuda.get_device_name(0) if cuda.is_available() else 'N/A'
    }
    
    if cuda.is_available():
        info['gpu_actual'] = cuda.current_device()
        info['nombre_gpu'] = cuda.get_device_name(0)
        props = cuda.get_device_properties(0)
        info['memoria_total_gb'] = props.total_memory / (1024**3)
        info['capacidad_computacional'] = f"{props.major}.{props.minor}"
    
    return info

def mostrar_info_dispositivo():
    """
    Muestra información del dispositivo en la consola.
    """
    info = obtener_info_dispositivo()
    
    print("="*70)
    print("INFORMACIÓN DEL DISPOSITIVO")
    print("="*70)
    print(f"Dispositivo seleccionado: {info['dispositivo'].upper()}")
    print(f"CUDA disponible: {'Sí ✓' if info['cuda_disponible'] else 'No ✗'}")
    print(f"cuDNN disponible: {'Sí ✓' if info['cudnn_disponible'] else 'No ✗'}")
    print(f"PyTorch version: {info['version_pytorch']}")
    
    if info['cuda_disponible']:
        print(f"\nDetalles de GPU:")
        print(f"  - Nombre: {info['nombre_gpu']}")
        print(f"  - Número de GPUs: {info['num_gpus']}")
        print(f"  - GPU actual: {info['gpu_actual']}")
        print(f"  - Memoria total: {info['memoria_total_gb']:.2f} GB")
        print(f"  - Capacidad de cómputo: {info['capacidad_computacional']}")
    
    print("="*70)
    return info

def limpiar_cache_gpu():
    """
    Limpia el cache de memoria de la GPU si está disponible.
    """
    if cuda.is_available():
        cuda.empty_cache()
        print("✓ Cache de GPU limpiado")

if __name__ == "__main__":
    mostrar_info_dispositivo()

