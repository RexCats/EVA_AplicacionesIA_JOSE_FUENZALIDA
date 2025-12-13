# AGENTE DE APRENDIZAJE POR REFUERZO PARA ESTACIONAR AUTO EN 2D

Proyecto de Inteligencia Artificial que entrena un agente mediante Aprendizaje por Refuerzo (RL) para estacionar un automóvil en un entorno 2D usando Gymnasium y Stable-Baselines3.

## DESCRIPCIÓN

El proyecto implementa un entorno personalizado donde un agente aprende a controlar un vehículo y estacionarlo correctamente en una zona objetivo. Se entrenan y comparan dos algoritmos de RL: PPO (Proximal Policy Optimization) y DQN (Deep Q-Network).

El entorno incluye elementos de robustez como viento lateral, fricción variable y ruido en sensores para evaluar el rendimiento en condiciones realistas.

### Capacidades principales:
- **Detección de parking exitoso**: El sistema detecta automáticamente cuando el auto logra estacionarse correctamente
- **Guardado del mejor modelo**: Se guarda automáticamente el modelo con mejor rendimiento durante el entrenamiento
- **Evaluación automática**: Se evalúa el modelo cada 10,000 pasos durante el entrenamiento
- **Logging detallado**: Se registran métricas en TensorBoard para análisis posterior
- **Visualización en tiempo real**: Opción de ver el entrenamiento con Pygame

## REQUISITOS DEL SISTEMA

- Python 3.9 o superior
- Solo CPU (no requiere GPU)
- 4GB RAM mínimo recomendado
- Sistema operativo: Linux, Windows o macOS

## INSTALACIÓN

1. Clonar o descargar el proyecto

2. Crear entorno virtual (recomendado):
```bash
python -m venv venv
```

3. Activar entorno virtual:
```bash
source venv/bin/activate
# O usar el script: source activar_entorno.sh
```

4. Instalar dependencias:
```bash
pip install -r requirements.txt
```

Nota: El entorno virtual ya está creado y configurado. Solo necesitas activarlo con `source venv/bin/activate`

## ORDEN DE EJECUCIÓN

### OPCIÓN A: SCRIPT INTERACTIVO (RECOMENDADO)
```bash
python ejecutar_proyecto.py
```
Script interactivo con menú de opciones que permite:
- Elegir qué algoritmo entrenar (PPO, DQN o ambos)
- Activar/desactivar visualización Pygame
- Evaluar modelos automáticamente
- Ver logs con TensorBoard

### OPCIÓN B: EJECUCIÓN MANUAL

#### 1. ENTRENAMIENTO (ejecutar primero)
```bash
python train_parking.py
```
Entrena dos modelos (PPO y DQN) durante ~35-45 minutos en CPU.
Genera modelos entrenados en carpeta `modelos/` y logs en `logs/`.

#### 2. EVALUACIÓN (ejecutar después del entrenamiento)
```bash
python evaluate_policy.py
```
Evalúa ambos modelos, muestra episodios con Pygame y genera métricas comparativas.

#### 3. VISUALIZAR LOGS DE TENSORBOARD (opcional)
```bash
tensorboard --logdir=./logs
```
Abre navegador en http://localhost:6006 para ver gráficos detallados.

## DESCRIPCIÓN DE ARCHIVOS

### Archivos principales:
- `ejecutar_proyecto.py`: Script interactivo con menú de opciones (RECOMENDADO)
- `parking_env.py`: Entorno Gymnasium personalizado con física del vehículo
- `train_parking.py`: Script de entrenamiento para PPO y DQN
- `evaluate_policy.py`: Script de evaluación y visualización
- `requirements.txt`: Dependencias del proyecto
- `README.md`: Este archivo

### Archivos generados (después de ejecutar):
- `modelos/`: Modelos entrenados (.zip)
- `logs/`: Logs de TensorBoard
- `comparacion_entrenamiento.png`: Gráfico de entrenamiento
- `evaluacion_comparativa.png`: Gráfico de evaluación

## ESTRUCTURA DEL ENTORNO

### Observaciones (8 variables):
- Posición del auto (x, y)
- Velocidad del auto (vx, vy)
- Orientación (theta)
- Velocidad angular (omega)
- Distancia al objetivo (dx, dy)

### Acciones (5 discretas):
- 0: Avanzar
- 1: Frenar/Retroceder
- 2: Girar izquierda
- 3: Girar derecha
- 4: No hacer nada

### Función de Recompensa:
- Penalización por distancia al objetivo (-0.1 por unidad)
- Penalización por desalineación angular (-0.5 por radián)
- Penalización por velocidad excesiva (-0.05 por unidad)
- Recompensa por estacionamiento exitoso (+100.0)
- Penalización por salir del área (-50.0)
- Penalización por tiempo (-0.1 por paso)

### Condiciones de Éxito:
- Distancia al objetivo < 0.5 unidades
- Error angular < 10 grados
- Velocidad < 0.2 unidades/segundo

**Cuando el agente cumple estas tres condiciones:**
1. Se otorga una recompensa de +100 puntos
2. El episodio termina exitosamente
3. El sistema registra este evento como "parking exitoso"
4. Si es el mejor modelo hasta ese momento, se guarda automáticamente

## ELEMENTOS DE ROBUSTEZ (BONUS)

El entorno incluye tres tipos de ruido para evaluar robustez:

1. **Viento lateral**: Fuerza aleatoria perpendicular al movimiento
2. **Fricción variable**: Coeficiente de fricción entre 0.95-1.0
3. **Ruido en sensores**: Ruido gaussiano en observaciones

Para desactivar el ruido, modificar en el código:
```python
activar_ruido=False
```

## SISTEMA DE DETECCIÓN Y GUARDADO

### Detección de Parking Exitoso

El entorno detecta un parking exitoso cuando se cumplen **simultáneamente** las tres condiciones:

```python
exito = (distancia_al_objetivo < 0.5) AND 
        (error_angular < 10 grados) AND 
        (velocidad_total < 0.2 unidades/seg)
```

**Proceso de detección:**
1. Después de cada paso, el entorno verifica las tres condiciones
2. Si todas se cumplen, se otorga +100 puntos de recompensa
3. El episodio termina inmediatamente (no continúa explorando)
4. Se registra en los logs como episodio exitoso

### Guardado Automático del Mejor Modelo

Durante el entrenamiento, cada 10,000 pasos:

1. **Evaluación**: Se ejecutan 5 episodios de prueba sin exploración
2. **Cálculo de métricas**: Se calcula el rendimiento promedio
3. **Comparación**: Se compara con el mejor modelo anterior
4. **Guardado**: Si es mejor, se guarda en `modelos/[algoritmo]/mejor/`

**Archivos guardados:**
- `modelos/ppo_parking/ppo_final.zip` - Modelo PPO final (tras 200k pasos)
- `modelos/ppo_parking/mejor/best_model.zip` - Mejor modelo PPO encontrado
- `modelos/dqn_parking/dqn_final.zip` - Modelo DQN final (tras 200k pasos)
- `modelos/dqn_parking/mejor/best_model.zip` - Mejor modelo DQN encontrado

**Checkpoints intermedios:**
- Se guardan checkpoints cada 50,000 pasos
- Permite reanudar el entrenamiento si se interrumpe
- Ejemplo: `modelos/ppo_parking/ppo_parking_50000_steps.zip`

### Métricas de Evaluación

Para cada evaluación se registra:
- **Recompensa promedio**: Suma de recompensas en los 5 episodios
- **Tasa de éxito**: Porcentaje de episodios con parking exitoso
- **Longitud promedio**: Pasos promedio por episodio
- **Varianza**: Consistencia del rendimiento

### Comparación entre Modelos

El sistema puede evaluar diferentes configuraciones:
- **Modelo entrenado**: Usa la política aprendida
- **Modelo determinista**: Siempre elige la mejor acción (sin exploración)
- **Modelo estocástico**: Muestrea según probabilidades (con exploración)

En `parking_env.py` se pueden ajustar:
- `magnitud_viento`: Intensidad del viento (default: 0.05)
- `friccion_min`: Fricción mínima (default: 0.95)
- `desviacion_sensor`: Ruido en sensores (default: 0.01)
- `max_pasos`: Límite de pasos por episodio (default: 500)

## DETECCIÓN AUTOMÁTICA DE GPU

El proyecto detecta automáticamente si una GPU está disponible y la utiliza para acelerar el entrenamiento.

### Detección automática:
```bash
# Ejecutar el script de detección de dispositivo
python device_detector.py
```

**Información mostrada:**
- Dispositivo seleccionado (GPU o CPU)
- Disponibilidad de CUDA y cuDNN
- Nombre del GPU (si está disponible)
- Número de GPUs disponibles
- Memoria total del GPU
- Versión de PyTorch
- Capacidad de cómputo del GPU

### Impacto en el rendimiento:
- **Con GPU NVIDIA**: ~10-50x más rápido que CPU (dependiendo del modelo)
- **Con CPU**: Entrenamiento más lento pero completamente funcional
- **Detección automática**: El sistema selecciona el dispositivo más rápido disponible

### Cómo funciona:
1. **Antes de entrenar**: El sistema detecta si CUDA está disponible
2. **Si GPU disponible**: Usa CUDA automáticamente (entrenamiento más rápido)
3. **Si no hay GPU**: Usa CPU automáticamente (entrenamiento más lento pero funcional)
4. **Información visual**: Se muestra el dispositivo seleccionado al iniciar entrenamiento

### Requisitos para GPU:
- Driver NVIDIA actualizado
- CUDA Toolkit compatible
- cuDNN (NVIDIA Deep Neural Network library)
- GPU NVIDIA compatible

Si tienes GPU disponible pero PyTorch no la detecta:
```bash
# Reinstalar PyTorch con soporte CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## ALGORITMOS ENTRENADOS

### PPO (Proximal Policy Optimization)
- Tipo: On-policy
- Learning rate: 3e-4
- Batch size: 64
- Pasos totales: 200,000

### DQN (Deep Q-Network)
- Tipo: Off-policy
- Learning rate: 1e-4
- Buffer size: 100,000
- Pasos totales: 200,000

## RESULTADOS ESPERADOS

- Tasa de éxito: 70-95% (dependiendo del algoritmo y ruido)
- Tiempo de convergencia: ~100,000-150,000 pasos
- Recompensa promedio final: 50-90 puntos

## SOLUCIÓN DE PROBLEMAS

Si hay errores de importación:
```bash
pip install --upgrade gymnasium stable-baselines3
```

Si Pygame no muestra ventana:
```bash
# En Linux, puede requerir:
sudo apt-get install python3-pygame
```

Para reproducibilidad exacta, usar la misma semilla aleatoria (ya configurada en el código).

## NOTAS IMPORTANTES

- **Dispositivo automático**: El sistema detecta y utiliza GPU si está disponible, de lo contrario usa CPU
- La visualización con Pygame puede ralentizar la evaluación
- Los modelos son completamente reproducibles
- Todas las variables están en español con comentarios explicativos
- Entrenamiento más rápido con GPU NVIDIA (10-50x más rápido)

