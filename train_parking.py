"""
INSTRUCCIONES DE USO:
Este script entrena dos modelos de RL (PPO y SAC) para el entorno de estacionamiento.
El entrenamiento es visible mediante una ventana de Pygame (opcional, puede desactivarse).

ORDEN DE EJECUCIÓN: 2° (después de instalar dependencias)
Comando: python train_parking.py

El script:
- Entrena modelo PPO por 150,000 pasos
- Entrena modelo SAC por 150,000 pasos
- Guarda modelos en carpeta 'modelos/'
- Genera logs para TensorBoard en carpeta 'logs/'
- Crea gráficos comparativos de rendimiento
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import os
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from parking_env import ParkingEnv
from device_detector import obtener_dispositivo, mostrar_info_dispositivo


class ContadorExitosRealesCallback(BaseCallback):
    """
    Callback personalizado que cuenta SOLO parkings exitosos reales
    usando el flag 'exito_parking' del entorno, no la recompensa.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.exitos_reales = 0  # Contador de éxitos REALES (dentro del rectángulo)
        self.episodios_totales = 0  # Total de episodios
        self.fallos = 0  # Fallos (salidas, orientación incorrecta)
        self.timeouts = 0  # Timeouts

    def _on_step(self) -> bool:
        # Verificar si hay un episodio terminado
        infos = self.locals.get('infos', [])
        dones = self.locals.get('dones', [])

        for i, (info, done) in enumerate(zip(infos, dones)):
            if done:
                self.episodios_totales += 1

                # Usar el FLAG EXPLÍCITO del entorno para detectar éxito real
                if info.get('exito_parking', False):
                    self.exitos_reales += 1
                    if self.verbose > 0:
                        print(f"ÉXITO REAL #{self.exitos_reales} en episodio {self.episodios_totales}")
                elif info.get('TimeLimit.truncated', False):
                    self.timeouts += 1
                else:
                    self.fallos += 1

        return True

    def _on_training_end(self) -> None:
        tasa_exito = (self.exitos_reales / max(1, self.episodios_totales)) * 100
        print(f"\n{'='*60}")
        print(f"RESUMEN DE ÉXITOS REALES (dentro del rectángulo verde)")
        print(f"{'='*60}")
        print(f"Episodios totales: {self.episodios_totales}")
        print(f"Éxitos REALES: {self.exitos_reales}")
        print(f"Fallos: {self.fallos}")
        print(f"Timeouts: {self.timeouts}")
        print(f"Tasa de éxito REAL: {tasa_exito:.2f}%")
        print(f"{'='*60}")

# Registrar el entorno personalizado de Gymnasium (SOLO UNA VEZ)
try:
    gym.register(
        id='ParkingEnv-v0',
        entry_point='parking_env:ParkingEnv',
        max_episode_steps=500,  # Usar el mismo valor que en parking_env.py
    )
except:
    pass  # Ya registrado

# Crear directorios para guardar modelos y logs
os.makedirs("modelos/ppo_parking", exist_ok=True)
os.makedirs("modelos/dqn_parking", exist_ok=True)
os.makedirs("logs/ppo", exist_ok=True)
os.makedirs("logs/dqn", exist_ok=True)

# Configuración de semillas para reproducibilidad
semilla = 42  # Semilla aleatoria para reproducibilidad en diferentes PCs
np.random.seed(semilla)

# Parámetros de entrenamiento
pasos_totales = 150000  # Total de pasos de entrenamiento para cada algoritmo
frecuencia_guardado = 50000  # Guardar modelo cada 50k pasos
frecuencia_evaluacion = 10000  # Evaluar modelo cada 10k pasos
episodios_evaluacion = 5  # Número de episodios para evaluación intermedia

print("="*60)
print("ENTRENAMIENTO DE AGENTES PARA ESTACIONAMIENTO DE AUTO")
print("="*60)

# Detectar dispositivo disponible (GPU o CPU)
dispositivo = obtener_dispositivo()
mostrar_info_dispositivo()

print(f"Pasos totales por algoritmo: {pasos_totales}")
print(f"Semilla aleatoria: {semilla}")
print(f"Ruido activado: True (ACTIVADO para robustez)")
print(f"Dispositivo: {dispositivo.upper()}")
print("="*60)

# Función para crear el entorno
def crear_entorno():
    """
    Crea y configura el entorno de estacionamiento.
    """
    env = gym.make('ParkingEnv-v0', render_mode=None, activar_ruido=True)  # CON RUIDO ACTIVADO
    env = Monitor(env)  # Monitorear para logging
    return env


print("\n[1/4] Creando entornos de entrenamiento...")
# Crear entornos para entrenamiento
env_ppo = DummyVecEnv([crear_entorno])
env_dqn = crear_entorno()  # DQN no requiere VecEnv

# Crear entorno para evaluación
env_eval = crear_entorno()

print("[2/4] Configurando callbacks...")

# Callback personalizado para contar éxitos REALES
contador_exitos_ppo = ContadorExitosRealesCallback(verbose=1)
contador_exitos_dqn = ContadorExitosRealesCallback(verbose=1)

# Callbacks para PPO
checkpoint_callback_ppo = CheckpointCallback(
    save_freq=frecuencia_guardado,
    save_path='modelos/ppo_parking',
    name_prefix='ppo_parking'
)

eval_callback_ppo = EvalCallback(
    env_eval,
    best_model_save_path='modelos/ppo_parking/mejor',
    log_path='logs/ppo',
    eval_freq=frecuencia_evaluacion,
    n_eval_episodes=episodios_evaluacion,
    deterministic=True,
    render=False
)

# Callbacks para DQN
checkpoint_callback_dqn = CheckpointCallback(
    save_freq=frecuencia_guardado,
    save_path='modelos/dqn_parking',
    name_prefix='dqn_parking'
)

eval_callback_dqn = EvalCallback(
    env_eval,
    best_model_save_path='modelos/dqn_parking/mejor',
    log_path='logs/dqn',
    eval_freq=frecuencia_evaluacion,
    n_eval_episodes=episodios_evaluacion,
    deterministic=True,
    render=False
)

print("\n" + "="*60)
print("ENTRENANDO MODELO PPO")
print("="*60)
print("Algoritmo: Proximal Policy Optimization (on-policy)")
print("Hiperparámetros:")
print("  - Learning rate: 3e-4")
print("  - Batch size: 64")
print("  - N steps: 500")
print("="*60)

# Configurar y entrenar modelo PPO con hiperparámetros optimizados
device_ppo = 'cpu'  # Forzar CPU para PPO con MlpPolicy
print(f"Nota: PPO usará dispositivo: {device_ppo} (MlpPolicy recomendado en CPU para mayor rendimiento)")

modelo_ppo = PPO(
    'MlpPolicy',  # Red neuronal multicapa
    env_ppo,
    learning_rate=3e-4,
    n_steps=500,  # Pasos antes de actualizar política (REDUCIDO para actualizaciones más frecuentes)
    batch_size=256,  # Tamaño de lote (AUMENTADO de 64 a 128)
    n_epochs=15,  # Épocas de optimización (AUMENTADO de 10 a 15)
    gamma=0.995,  # Factor de descuento (AUMENTADO de 0.99 a 0.995 - más visión a largo plazo)
    gae_lambda=0.98,  # Lambda para GAE (AUMENTADO de 0.95 a 0.98)
    clip_range=0.15,  # Rango de clipping (REDUCIDO de 0.2 a 0.15 para actualizaciones más conservadoras)
    ent_coef=0.01,  # Coeficiente de entropía (AÑADIDO para exploración)
    verbose=1,  # Mostrar información durante entrenamiento
    tensorboard_log="logs/ppo",
    seed=semilla,
    device=device_ppo  # Forzar CPU para PPO con MlpPolicy
)

print("\nIniciando entrenamiento PPO...")
modelo_ppo.learn(
    total_timesteps=pasos_totales,
    callback=[checkpoint_callback_ppo, eval_callback_ppo, contador_exitos_ppo],
    progress_bar=True
)

print("\nGuardando modelo PPO final...")
modelo_ppo.save("modelos/ppo_parking/ppo_final")
print("✓ Modelo PPO guardado en: modelos/ppo_parking/ppo_final.zip")

print("\n" + "="*60)
print("ENTRENANDO MODELO DQN")
print("="*60)
print("Algoritmo: Deep Q-Network (off-policy)")
print("Hiperparámetros:")
print("  - Learning rate: 1e-4")
print("  - Buffer size: 100,000")
print("  - Batch size: 32")
print("="*60)

# Configurar y entrenar modelo DQN
modelo_dqn = DQN(
    'MlpPolicy',  # Red neuronal multicapa
    env_dqn,
    learning_rate=3e-4,  # Tasa de aprendizaje
    buffer_size=200000,  # Tamaño del replay buffer (AUMENTADO de 100k a 200k)
    batch_size=256,  # Tamaño de lote (AUMENTADO de 32 a 64)
    gamma=0.995,  # Factor de descuento (AUMENTADO para visión a largo plazo)
    train_freq=2,  # Frecuencia de actualización (MÁS FRECUENTE)
    gradient_steps=2,  # Pasos de gradiente (AUMENTADO de 1 a 2)
    target_update_interval=500,  # Actualizar target network (REDUCIDO de 1000 a 500)
    exploration_fraction=0.2,  # Fracción para exploración (AUMENTADO de 0.1 a 0.2)
    exploration_initial_eps=1.0,  # Epsilon inicial
    exploration_final_eps=0.02,  # Epsilon final (REDUCIDO de 0.05 a 0.02)
    learning_starts=5000,  # Empezar a aprender después de 5k pasos (AÑADIDO)
    verbose=1,  # Mostrar información durante entrenamiento
    tensorboard_log="logs/dqn",
    seed=semilla,
    device=dispositivo  # Usar dispositivo detectado automáticamente (GPU o CPU)
)
print("Nota: DQN usa el dispositivo detectado. DQN puede aprovechar GPU para redes grandes, pero para pequeñas MLP la CPU puede ser igual o más rápida.")

print("\nIniciando entrenamiento DQN...")
modelo_dqn.learn(
    total_timesteps=pasos_totales,
    callback=[checkpoint_callback_dqn, eval_callback_dqn, contador_exitos_dqn],
    progress_bar=True
)

print("\nGuardando modelo DQN final...")
modelo_dqn.save("modelos/dqn_parking/dqn_final")
print("✓ Modelo DQN guardado en: modelos/dqn_parking/dqn_final.zip")

print("\n" + "="*60)
print("[3/4] Generando gráficos comparativos...")
print("="*60)

# Cargar datos de entrenamiento desde los logs de Monitor
def cargar_datos_monitor(ruta_log):
    """
    Carga recompensas episódicas desde archivos de Monitor.
    """
    import pandas as pd
    archivos = [f for f in os.listdir(ruta_log) if f.endswith('.monitor.csv')]
    if not archivos:
        return [], []

    recompensas = []
    longitudes = []
    for archivo in archivos:
        try:
            df = pd.read_csv(os.path.join(ruta_log, archivo), skiprows=1)
            recompensas.extend(df['r'].tolist())
            longitudes.extend(df['l'].tolist())
        except:
            pass
    return recompensas, longitudes

# Intentar cargar datos
recompensas_ppo, longitudes_ppo = cargar_datos_monitor('logs/ppo')
recompensas_dqn, longitudes_dqn = cargar_datos_monitor('logs/dqn')

# Crear gráficos si hay datos disponibles
if len(recompensas_ppo) > 0 and len(recompensas_dqn) > 0:
    plt.figure(figsize=(14, 5))

    # Gráfico 1: Recompensa promedio
    plt.subplot(1, 2, 1)

    # Suavizar curvas con media móvil
    ventana = 50  # Ventana para media móvil
    if len(recompensas_ppo) >= ventana:
        recompensas_ppo_suave = np.convolve(recompensas_ppo, np.ones(ventana)/ventana, mode='valid')
        plt.plot(recompensas_ppo_suave, label='PPO', linewidth=2, color='blue')

    if len(recompensas_dqn) >= ventana:
        recompensas_dqn_suave = np.convolve(recompensas_dqn, np.ones(ventana)/ventana, mode='valid')
        plt.plot(recompensas_dqn_suave, label='DQN', linewidth=2, color='green')

    plt.xlabel('Episodio')
    plt.ylabel('Recompensa Promedio')
    plt.title('Comparación de Recompensa durante Entrenamiento')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Gráfico 2: Longitud de episodio
    plt.subplot(1, 2, 2)

    if len(longitudes_ppo) >= ventana:
        longitudes_ppo_suave = np.convolve(longitudes_ppo, np.ones(ventana)/ventana, mode='valid')
        plt.plot(longitudes_ppo_suave, label='PPO', linewidth=2, color='blue')

    if len(longitudes_dqn) >= ventana:
        longitudes_dqn_suave = np.convolve(longitudes_dqn, np.ones(ventana)/ventana, mode='valid')
        plt.plot(longitudes_dqn_suave, label='DQN', linewidth=2, color='green')

    plt.xlabel('Episodio')
    plt.ylabel('Longitud de Episodio (pasos)')
    plt.title('Comparación de Longitud de Episodio')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('comparacion_entrenamiento.png', dpi=150, bbox_inches='tight')
    print("✓ Gráfico guardado en: comparacion_entrenamiento.png")
    plt.close()
else:
    print("⚠ No hay suficientes datos para generar gráficos")

print("\n" + "="*60)
print("[4/4] ENTRENAMIENTO COMPLETADO")
print("="*60)
print("\nResumen:")
print(f"✓ Modelo PPO entrenado: modelos/ppo_parking/ppo_final.zip")
print(f"✓ Modelo DQN entrenado: modelos/dqn_parking/dqn_final.zip")
print(f"✓ Logs TensorBoard en: logs/ppo/ y logs/dqn/")
print(f"✓ Gráficos: comparacion_entrenamiento.png")
print("\nPróximos pasos:")
print("1. Ver logs detallados: tensorboard --logdir=./logs")
print("2. Evaluar modelos: python evaluate_policy.py")
print("="*60)

# Cerrar entornos
env_ppo.close()
env_dqn.close()
env_eval.close()

