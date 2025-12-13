# INSTRUCCIONES GENERALES DE USO

## ORDEN DE EJECUCIÓN

### Paso 0: Crear y activar entorno virtual
```bash
# Crear entorno virtual (solo la primera vez)
python -m venv venv

# Activar entorno virtual
source venv/bin/activate

# Verificar que está activado (deberías ver "(venv)" al inicio del terminal)
```
**IMPORTANTE**: El entorno virtual ya está creado. Solo necesitas activarlo:
```bash
source venv/bin/activate
# O usar el script: source activar_entorno.sh
```

### Paso 1: Instalación de dependencias
```bash
pip install -r requirements.txt
```
Instala todas las librerías necesarias (Gymnasium, Stable-Baselines3, Pygame, etc.)
**Nota**: Las dependencias ya están instaladas en el entorno virtual.

### Paso 2: EJECUTAR EL PROYECTO

#### OPCIÓN A: Script Interactivo (RECOMENDADO)
```bash
python ejecutar_proyecto.py
```
Menú interactivo que permite:
- **[1] Entrenar modelos**: Elegir PPO, DQN o ambos
- **[2] Evaluar modelos**: Evaluar modelos ya entrenados
- **[3] Entrenar y evaluar**: Flujo completo automático
- **[4] Ver TensorBoard**: Visualizar logs de entrenamiento
- **[5] Salir**: Cerrar el programa

Opciones configurables:
- Activar/desactivar visualización Pygame durante entrenamiento
- Elegir cuántos episodios visualizar en la evaluación
- Advertencias de parking exitoso

#### OPCIÓN B: Ejecución Manual

##### Paso 2a: Entrenamiento de modelos
```bash
python train_parking.py
```
- Duración: ~35-45 minutos en CPU
- Entrena PPO y DQN con 200,000 pasos cada uno
- Genera modelos en carpeta `modelos/`
- Crea logs en carpeta `logs/`

##### Paso 2b: Evaluación de modelos
```bash
python evaluate_policy.py
```
- Duración: ~2-3 minutos
- Evalúa ambos modelos entrenados
- Muestra episodios con visualización Pygame
- Genera gráficos comparativos
- Calcula tasas de éxito y métricas

##### Paso 2c (Opcional): Visualizar logs detallados
```bash
tensorboard --logdir=./logs
```
- Abre navegador en: http://localhost:6006
- Muestra curvas de aprendizaje detalladas
- Compara rendimiento de PPO vs DQN

## ARCHIVOS DEL PROYECTO

### Archivos principales (no modificar sin entender el código):
1. `parking_env.py` - Entorno Gymnasium personalizado
2. `train_parking.py` - Script de entrenamiento
3. `evaluate_policy.py` - Script de evaluación
4. `requirements.txt` - Dependencias Python
5. `README.md` - Documentación completa

### Archivos generados automáticamente:
- `modelos/ppo_parking/` - Modelos PPO entrenados
- `modelos/sac_parking/` - Modelos SAC entrenados
- `logs/ppo/` - Logs de TensorBoard para PPO
- `logs/sac/` - Logs de TensorBoard para SAC
- `comparacion_entrenamiento.png` - Gráfico de entrenamiento
- `evaluacion_comparativa.png` - Gráfico de evaluación

## DESCRIPCIÓN BREVE DEL ENTORNO

- **Área**: 20x20 unidades
- **Objetivo**: Estacionar auto en zona específica
- **Observaciones**: Posición, velocidad, orientación del auto
- **Acciones**: Avanzar, frenar, girar izquierda/derecha, nada
- **Éxito**: Auto en zona objetivo, bien orientado y detenido
- **Ruido**: Viento, fricción variable, sensores imperfectos (para robustez)

## NOTAS IMPORTANTES

- **Entorno virtual**: Siempre activa el entorno virtual antes de ejecutar cualquier comando
- Solo requiere CPU (no GPU)
- Código completamente reproducible
- Variables en español con comentarios
- Tiempo total: ~40-50 minutos desde inicio hasta resultados finales
- Para desactivar el entorno virtual: `deactivate`

