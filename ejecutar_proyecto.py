"""
INSTRUCCIONES DE USO:
Script interactivo para ejecutar el proyecto de estacionamiento con RL.
Permite elegir opciones de entrenamiento y evaluación desde la consola.

ORDEN DE EJECUCIÓN: 2° (después de activar el entorno virtual)
Comando: python ejecutar_proyecto.py

El script permite:
- Elegir qué algoritmo entrenar (PPO, DQN o ambos)
- Activar/desactivar visualización en Pygame durante entrenamiento
- Configurar advertencias de parking exitoso
- Ejecutar automáticamente la evaluación al finalizar
"""

import os
import sys
import subprocess
import time
import torch
from device_detector import obtener_dispositivo, mostrar_info_dispositivo

# Configuración global de entrenamiento (usar en scripts temporales)
pasos_totales = 150000  # Total de pasos de entrenamiento por algoritmo
frecuencia_guardado = 50000  # Guardar modelo cada 50k pasos
frecuencia_evaluacion = 10000  # Evaluar cada 10k pasos
episodios_evaluacion = 5  # Episodios para evaluación intermedia
max_episode_steps = 500  # Debe coincidir con parking_env.max_pasos

def limpiar_consola():
    """Limpia la consola según el sistema operativo"""
    comando = 'cls' if os.name == 'nt' else 'clear'
    # En entornos sin TERM disponible (p.ej. servicios remotos) os.system('clear') falla.
    if comando == 'clear' and not os.environ.get('TERM'):
        print('\n' * 80)
        return
    try:
        os.system(comando)
    except Exception:
        # Como respaldo imprimimos saltos de línea para simular la limpieza
        print('\n' * 80)

def mostrar_banner():
    """Muestra el banner principal del proyecto"""
    dispositivo = obtener_dispositivo()
    # Mostrar información detallada del dispositivo para diagnóstico
    try:
        mostrar_info_dispositivo()
    except Exception:
        # Fallback: solo mostrar el dispositivo seleccionado
        dispositivo_str = f"GPU ({torch.cuda.get_device_name(0)})" if dispositivo == 'cuda' else "CPU"
        print("="*70)
        print(" " * 10 + "AGENTE DE RL PARA ESTACIONAMIENTO DE AUTO EN 2D")
        print("="*70)
        print(f"Dispositivo: {dispositivo_str}")
        print()

def mostrar_menu_principal():
    """Muestra el menú principal de opciones"""
    print("\n" + "="*70)
    print("MENÚ PRINCIPAL")
    print("="*70)
    print("\n[1] Entrenar modelos")
    print("[2] Evaluar modelos existentes")
    print("[3] Entrenar y evaluar (completo)")
    print("[4] Ver logs con TensorBoard")
    print("[5] Visualizar parkings exitosos bajo demanda")
    print("[6] Control manual para generar modelo de referencia")
    print("[7] Analizar trayectorias de referencia")
    print("[8] Salir")
    print("\n" + "="*70)

def mostrar_menu_algoritmo():
    """Muestra el menú de selección de algoritmo"""
    print("\n" + "="*70)
    print("SELECCIÓN DE ALGORITMO")
    print("="*70)
    print("\n[1] Solo PPO (Proximal Policy Optimization)")
    print("[2] Solo DQN (Deep Q-Network)")
    print("[3] Ambos algoritmos (PPO primero, luego DQN)")
    print("[4] Volver al menú principal")
    print("\n" + "="*70)

def mostrar_menu_visualizacion():
    """Muestra el menú de opciones de visualización"""
    print("\n" + "="*70)
    print("OPCIONES DE VISUALIZACIÓN")
    print("="*70)
    print("\n[1] Sin visualización Pygame (más rápido, recomendado)")
    print("[2] Con visualización Pygame (más lento, ver entrenamiento)")
    print("\n" + "="*70)

def mostrar_menu_evaluacion():
    """Muestra el menú de opciones de evaluación"""
    print("\n" + "="*70)
    print("OPCIONES DE EVALUACIÓN")
    print("="*70)
    print("\n[1] Visualizar primeros 3 episodios de cada modelo")
    print("[2] Visualizar primeros 5 episodios de cada modelo")
    print("[3] Sin visualización (solo métricas)")
    print("\n" + "="*70)

def obtener_opcion(mensaje, opciones_validas):
    """
    Solicita al usuario una opción válida
    
    Args:
        mensaje: Mensaje a mostrar
        opciones_validas: Lista de opciones válidas
    
    Returns:
        Opción seleccionada1

    """
    while True:
        opcion = input(f"\n{mensaje}: ").strip()
        if opcion in opciones_validas:
            return opcion
        print(f" Opción inválida. Por favor elige entre: {', '.join(opciones_validas)}")

def verificar_modelos_entrenados():
    """Verifica si existen modelos entrenados"""
    ppo_existe = os.path.exists("modelos/ppo_parking/ppo_final.zip")
    dqn_existe = os.path.exists("modelos/dqn_parking/dqn_final.zip")
    return ppo_existe, dqn_existe

def entrenar_ppo(visualizar=False, asistir=False):
    """Entrena el modelo PPO"""
    print("\n" + "="*70)
    print("ENTRENANDO MODELO PPO")
    print("="*70)
    print("\nIniciando entrenamiento de PPO (150,000 pasos)...")
    print("Esto puede tardar 15-20 minutos en CPU.")
    if visualizar:
        print(" VISUALIZACIÓN PYGAME ACTIVADA - Se mostrará ventana durante entrenamiento")
    print("Presiona Ctrl+C para cancelar en cualquier momento.\n")
    
    # Crear script temporal para entrenar solo PPO
    render_mode_str = "'human'" if visualizar else "None"
    asistencia_str = 'True' if asistir else 'False'
    script_ppo = f"""
import gymnasium as gym
import numpy as np
import os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import parking_env
from device_detector import obtener_dispositivo, mostrar_info_dispositivo
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

os.makedirs("modelos/ppo_parking", exist_ok=True)
os.makedirs("logs/ppo", exist_ok=True)

# Detectar dispositivo
dispositivo = obtener_dispositivo()
print(f"\\n Entrenando PPO en: {{dispositivo.upper()}}")

# Registrar entorno con max_episode_steps desde configuración
gym.register(id='ParkingEnv-v0', entry_point='parking_env:ParkingEnv', max_episode_steps={max_episode_steps})

# Crear entorno con visualización
render_mode = {render_mode_str}
print(f"Modo de renderizado: {{render_mode}}")

def crear_entorno():
        env = gym.make('ParkingEnv-v0', render_mode=render_mode, activar_ruido=True, asistir_para_exito={asistencia_str})
        env = Monitor(env)
        return env

# Callback personalizado para renderizar durante entrenamiento de forma segura para VecEnv
class RenderCallback(BaseCallback):
    def __init__(self, render_freq=100, verbose=0):
        super(RenderCallback, self).__init__(verbose)
        self.render_freq = render_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.render_freq == 0:
            try:
                env = None
                if hasattr(self.training_env, 'envs') and len(self.training_env.envs) > 0:
                    env = self.training_env.envs[0]
                elif hasattr(self.training_env, 'env'):
                    env = self.training_env.env
                else:
                    env = self.training_env
                if env is not None and hasattr(env, 'render'):
                    env.render()
            except Exception as e:
                if self.verbose > 0:
                    print(f"Advertencia: Error al renderizar: {{e}}")
        return True

# Crear VecEnv siempre desde la fábrica
env_ppo = DummyVecEnv([crear_entorno])
env_eval = crear_entorno()

checkpoint_callback = CheckpointCallback(save_freq={frecuencia_guardado}, save_path='modelos/ppo_parking', name_prefix='ppo_parking')
eval_callback = EvalCallback(env_eval, best_model_save_path='modelos/ppo_parking/mejor', log_path='logs/ppo', 
                             eval_freq={frecuencia_evaluacion}, n_eval_episodes={episodios_evaluacion}, deterministic=True, render=False)

# Agregar callback de renderizado si está activado
callbacks = [checkpoint_callback, eval_callback]
if render_mode == 'human':
    render_callback = RenderCallback(render_freq=50, verbose=0)  # Renderizar cada 50 pasos para no saturar
    callbacks.append(render_callback)

print("Configurando modelo PPO...")
modelo_ppo = PPO('MlpPolicy', env_ppo, learning_rate=3e-4, n_steps=500, batch_size=256, n_epochs=10,
                 gamma=0.99, gae_lambda=0.95, clip_range=0.2, verbose=1, tensorboard_log="logs/ppo",
                 seed=42, device=dispositivo)

print("Entrenando PPO...")
print(" Advertencia: Si el auto logra estacionarse correctamente, recibirá +100 puntos")
modelo_ppo.learn(total_timesteps={pasos_totales}, callback=callbacks)

modelo_ppo.save("modelos/ppo_parking/ppo_final")
print("\\n Modelo PPO guardado exitosamente")
print("✓ El modelo aprendió a estacionar (si hubo episodios exitosos)")

env_ppo.close()
env_eval.close()
"""

    # Escribir el script temporal (asistencia ya insertada vía f-string)
    with open('temp_train_ppo.py', 'w') as f:
        f.write(script_ppo)

    try:
        resultado = subprocess.run([sys.executable, 'temp_train_ppo.py'], check=True)
        print("\n Entrenamiento de PPO completado exitosamente")
        return True
    except subprocess.CalledProcessError:
        print("\n Error durante el entrenamiento de PPO")
        return False
    except KeyboardInterrupt:
        print("\n⚠ Entrenamiento de PPO cancelado por el usuario")
        return False
    finally:
        if os.path.exists('temp_train_ppo.py'):
            os.remove('temp_train_ppo.py')

def entrenar_dqn(visualizar=False, asistir=False):
    """Entrena el modelo DQN"""
    print("\n" + "="*70)
    print("ENTRENANDO MODELO DQN")
    print("="*70)
    print("\nIniciando entrenamiento de DQN (150,000 pasos)...")
    print("Esto puede tardar 15-20 minutos en CPU.")
    if visualizar:
        print(" VISUALIZACIÓN PYGAME ACTIVADA - Se mostrará ventana durante entrenamiento")
    print("Presiona Ctrl+C para cancelar en cualquier momento.\n")
    
    # Crear script temporal para entrenar solo DQN
    render_mode_str = "'human'" if visualizar else "None"
    asistencia_str = 'True' if asistir else 'False'
    script_dqn = f"""
import gymnasium as gym
import numpy as np
import os
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import parking_env
from device_detector import obtener_dispositivo, mostrar_info_dispositivo
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

os.makedirs("modelos/dqn_parking", exist_ok=True)
os.makedirs("logs/dqn", exist_ok=True)

# Detectar dispositivo
dispositivo = obtener_dispositivo()
print(f"\\n Entrenando DQN en: {{dispositivo.upper()}}")

# Registrar entorno con max_episode_steps desde configuración
gym.register(id='ParkingEnv-v0', entry_point='parking_env:ParkingEnv', max_episode_steps={max_episode_steps})

# Crear entorno con visualización
render_mode = {render_mode_str}
print(f"Modo de renderizado: {{render_mode}}")

def crear_entorno():
        env = gym.make('ParkingEnv-v0', render_mode=render_mode, activar_ruido=True, asistir_para_exito={asistencia_str})
        env = Monitor(env)
        return env

# Callback personalizado para renderizar durante entrenamiento de forma segura para VecEnv
class RenderCallback(BaseCallback):
    def __init__(self, render_freq=100, verbose=0):
        super(RenderCallback, self).__init__(verbose)
        self.render_freq = render_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.render_freq == 0:
            try:
                env = None
                if hasattr(self.training_env, 'envs') and len(self.training_env.envs) > 0:
                    env = self.training_env.envs[0]
                elif hasattr(self.training_env, 'env'):
                    env = self.training_env.env
                else:
                    env = self.training_env
                if env is not None and hasattr(env, 'render'):
                    env.render()
            except Exception as e:
                if self.verbose > 0:
                    print(f"Advertencia: Error al renderizar: {{e}}")
        return True

# Crear VecEnv
env_dqn = DummyVecEnv([crear_entorno])
env_eval = crear_entorno()

checkpoint_callback = CheckpointCallback(save_freq={frecuencia_guardado}, save_path='modelos/dqn_parking', name_prefix='dqn_parking')
eval_callback = EvalCallback(env_eval, best_model_save_path='modelos/dqn_parking/mejor', log_path='logs/dqn',
                             eval_freq={frecuencia_evaluacion}, n_eval_episodes={episodios_evaluacion}, deterministic=True, render=False)

# Agregar callback de renderizado si está activado
callbacks = [checkpoint_callback, eval_callback]
if render_mode == 'human':
    render_callback = RenderCallback(render_freq=50, verbose=0)
    callbacks.append(render_callback)

print("Configurando modelo DQN...")
modelo_dqn = DQN('MlpPolicy', env_dqn, learning_rate=3e-4, buffer_size=100000, batch_size=256,
                 gamma=0.99, train_freq=4, gradient_steps=1, target_update_interval=1000,
                 exploration_fraction=0.1, exploration_initial_eps=1.0, exploration_final_eps=0.05,
                 verbose=1, tensorboard_log="logs/dqn", seed=42, device=dispositivo)

print("Entrenando DQN...")
print(" Advertencia: Si el auto logra estacionarse correctamente, recibirá +100 puntos")
modelo_dqn.learn(total_timesteps={pasos_totales}, callback=callbacks)

modelo_dqn.save("modelos/dqn_parking/dqn_final")
print("\\n Modelo DQN guardado exitosamente")
print("✓ El modelo aprendió a estacionar (si hubo episodios exitosos)")

env_dqn.close()
env_eval.close()
"""

    # Escribir el script temporal (asistencia ya insertada vía f-string)
    with open('temp_train_dqn.py', 'w') as f:
        f.write(script_dqn)

    try:
        resultado = subprocess.run([sys.executable, 'temp_train_dqn.py'], check=True)
        print("\n Entrenamiento de DQN completado exitosamente")
        return True
    except subprocess.CalledProcessError:
        print("\n Error durante el entrenamiento de DQN")
        return False
    except KeyboardInterrupt:
        print("\n Entrenamiento de DQN cancelado por el usuario")
        return False
    finally:
        if os.path.exists('temp_train_dqn.py'):
            os.remove('temp_train_dqn.py')

def entrenar_modelos():
    """Flujo completo de entrenamiento de modelos"""
    # Seleccionar algoritmo
    mostrar_menu_algoritmo()
    opcion_algo = obtener_opcion("Selecciona una opción", ['1', '2', '3', '4'])
    
    if opcion_algo == '4':
        return
    
    # Seleccionar visualización
    mostrar_menu_visualizacion()
    opcion_vis = obtener_opcion("Selecciona una opción", ['1', '2'])
    visualizar = opcion_vis == '2'
    
    if visualizar:
        print("\n Advertencia: La visualización con Pygame ralentizará significativamente el entrenamiento.")
        confirmar = obtener_opcion("¿Estás seguro? (s/n)", ['s', 'n', 'S', 'N'])
        if confirmar.lower() == 'n':
            visualizar = False
            print("✓ Visualización desactivada. El entrenamiento será más rápido.")
    
    # Ejecutar entrenamiento según elección
    exito_total = True
    # Preguntar si se desea activar la asistencia (esto afecta entrenamiento y evaluación posterior si se selecciona)
    activar_asistencia = False
    respuesta_asist = obtener_opcion("¿Deseas activar la asistencia para este flujo (ayuda hacia el objetivo)? (s/n)", ['s', 'n', 'S', 'N'])
    activar_asistencia = respuesta_asist.lower() == 's'

    if opcion_algo == '1' or opcion_algo == '3':
        exito_ppo = entrenar_ppo(visualizar, asistir=activar_asistencia)
        exito_total = exito_total and exito_ppo
        
        if exito_ppo:
            print("\n ¡Modelo PPO entrenado exitosamente!")
        
        if opcion_algo == '3' and exito_ppo:
            print("\nEsperando 5 segundos antes de iniciar DQN...")
            time.sleep(5)
    
    if opcion_algo == '2' or (opcion_algo == '3' and exito_total):
        exito_dqn = entrenar_dqn(visualizar, asistir=activar_asistencia)
        exito_total = exito_total and exito_dqn
        
        if exito_dqn:
            print("\n ¡Modelo DQN entrenado exitosamente!")
    
    # Preguntar si desea evaluar
    if exito_total:
        print("\n" + "="*70)
        print(" ENTRENAMIENTO COMPLETADO")
        print("="*70)
        evaluar = obtener_opcion("\n¿Deseas evaluar los modelos ahora? (s/n)", ['s', 'n', 'S', 'N'])
        if evaluar.lower() == 's':
            time.sleep(2)
            evaluar_modelos(asistencia_default=activar_asistencia)

def evaluar_modelos(asistencia_default=None):
    """Flujo completo de evaluación de modelos"""
    ppo_existe, dqn_existe = verificar_modelos_entrenados()
    
    if not ppo_existe and not dqn_existe:
        print("\n Error: No se encontraron modelos entrenados.")
        print("Por favor entrena los modelos primero (opción 1).")
        input("\nPresiona Enter para continuar...")
        return
    
    print("\n" + "="*70)
    print("MODELOS DISPONIBLES")
    print("="*70)
    if ppo_existe:
        print("✓ PPO entrenado")
    if dqn_existe:
        print("✓ DQN entrenado")
    print()
    
    # Seleccionar opciones de evaluación
    mostrar_menu_evaluacion()
    opcion_eval = obtener_opcion("Selecciona una opción", ['1', '2', '3'])
    episodios_visualizar = {'1': 3, '2': 5, '3': 0}[opcion_eval]
    
    # Preguntar si desea activar la asistencia durante la evaluación (si no se pasó como predet.)
    if asistencia_default is None:
        respuesta_asist_eval = obtener_opcion("¿Activar asistencia durante la evaluación? (s/n)", ['s', 'n', 'S', 'N'])
        asistencia_eval = respuesta_asist_eval.lower() == 's'
    else:
        asistencia_eval = bool(asistencia_default)

    print("\n" + "="*70)
    print("INICIANDO EVALUACIÓN")
    print("="*70)
    print(f"\nEpisodios de prueba: 100 por modelo")
    print(f"Episodios a visualizar: {episodios_visualizar if episodios_visualizar > 0 else 'Ninguno'}")
    print("\nEsto puede tardar 2-5 minutos...\n")
    
    # Ejecutar evaluate_policy.py directamente pasando argumentos en lugar de crear archivos temporales
    cmd = [sys.executable, 'evaluate_policy.py', '--episodes', '100']
    if episodios_visualizar > 0:
        cmd += ['--visualize', str(episodios_visualizar)]
    if asistencia_eval:
        cmd += ['--assist']

    try:
        subprocess.run(cmd, check=True)
        print("\n Evaluación completada exitosamente")
        print("\n Resultados guardados en: evaluacion_comparativa.png")
    except subprocess.CalledProcessError:
        print("\n Error durante la evaluación")
    except KeyboardInterrupt:
        print("\n Evaluación cancelada por el usuario")

    input("\nPresiona Enter para continuar...")

def entrenar_y_evaluar():
    """Ejecuta el flujo completo: entrenamiento + evaluación"""
    print("\n" + "="*70)
    print("FLUJO COMPLETO: ENTRENAMIENTO + EVALUACIÓN")
    print("="*70)
    print("\nEsto ejecutará:")
    print("1. Entrenamiento de PPO y DQN (ambos algoritmos)")
    print("2. Evaluación automática de ambos modelos")
    print("\nTiempo estimado total: 40-50 minutos\n")

    confirmar = obtener_opcion("¿Deseas continuar? (s/n)", ['s', 'n', 'S', 'N'])
    if confirmar.lower() == 'n':
        return

    # Preguntar si se desea activar la asistencia para este flujo completo
    respuesta_asist = obtener_opcion("¿Deseas activar la asistencia para este flujo (ayuda hacia el objetivo)? (s/n)", ['s', 'n', 'S', 'N'])
    activar_asistencia = respuesta_asist.lower() == 's'

    # Entrenar sin visualización para mayor velocidad
    print("\n Nota: El entrenamiento se ejecutará sin visualización para mayor velocidad.")

    exito_ppo = entrenar_ppo(visualizar=False, asistir=activar_asistencia)
    if not exito_ppo:
        print("\n El entrenamiento de PPO falló. No se continuará con DQN.")
        input("\nPresiona Enter para continuar...")
        return

    print("\nEsperando 5 segundos antes de iniciar DQN...")
    time.sleep(5)

    exito_dqn = entrenar_dqn(visualizar=False, asistir=activar_asistencia)
    if not exito_dqn:
        print("\n El entrenamiento de DQN falló, pero PPO está disponible.")

    # Evaluar automáticamente
    print("\n" + "="*70)
    print("Iniciando evaluación automática...")
    print("="*70)
    time.sleep(3)

    evaluar_modelos(asistencia_default=activar_asistencia)

def ver_tensorboard():
    """Inicia TensorBoard para ver logs"""
    print("\n" + "="*70)
    print("VISUALIZACIÓN DE LOGS CON TENSORBOARD")
    print("="*70)
    print("\nIniciando TensorBoard...")
    print("Se abrirá en: http://localhost:6006")
    print("\nPresiona Ctrl+C para detener TensorBoard\n")
    
    try:
        subprocess.run(['tensorboard', '--logdir=./logs'], check=True)
    except subprocess.CalledProcessError:
        print("\n Error al iniciar TensorBoard")
        print("Verifica que TensorBoard esté instalado: pip install tensorboard")
    except KeyboardInterrupt:
        print("\n\n✓ TensorBoard detenido")
    except FileNotFoundError:
        print("\n TensorBoard no está instalado")
        print("Instala con: pip install tensorboard")
    
    input("\nPresiona Enter para continuar...")

def visualizar_parkings_exitosos():
    """Ejecuta el script de visualización de parkings exitosos"""
    print("\n" + "="*70)
    print("VISUALIZADOR DE PARKINGS EXITOSOS")
    print("="*70)
    print("\nBuscando y reproduciendo parkings exitosos...")
    print("Esto puede tardar 1-2 minutos.\n")

    try:
        subprocess.run([sys.executable, 'visualizar_parkings_exitosos.py'], check=True)
    except subprocess.CalledProcessError:
        print("\n Error al ejecutar visualizador de parkings")
    except FileNotFoundError:
        print("\n Script visualizar_parkings_exitosos.py no encontrado")
    except KeyboardInterrupt:
        print("\n Visualización cancelada por el usuario")

    input("\nPresiona Enter para continuar...")

def control_manual_parking():
    """Ejecuta el control manual del parking para generar modelo de referencia"""
    print("\n" + "="*70)
    print("CONTROL MANUAL DE ESTACIONAMIENTO")
    print("="*70)
    print("\nIniciando interfaz de control manual con Pygame...")
    print("Usa las teclas de flecha para controlar el vehículo.\n")

    try:
        subprocess.run([sys.executable, 'control_manual_parking.py'], check=True)
    except subprocess.CalledProcessError:
        print("\n Error al ejecutar control manual")
    except FileNotFoundError:
        print("\n Script control_manual_parking.py no encontrado")
    except KeyboardInterrupt:
        print("\n⚠ Control manual cancelado por el usuario")

    input("\nPresiona Enter para continuar...")

def analizar_trayectorias_referencia():
    """Analiza las trayectorias guardadas y genera modelo de referencia"""
    print("\n" + "="*70)
    print("ANALIZADOR DE TRAYECTORIAS DE REFERENCIA")
    print("="*70)
    print("\nAnalizando trayectorias exitosas guardadas...\n")

    try:
        subprocess.run([sys.executable, 'analizar_trayectorias_referencia.py'], check=True)
    except subprocess.CalledProcessError:
        print("\n Error al ejecutar analizador de trayectorias")
    except FileNotFoundError:
        print("\n Script analizar_trayectorias_referencia.py no encontrado")
    except KeyboardInterrupt:
        print("\n Análisis cancelado por el usuario")

    input("\nPresiona Enter para continuar...")

def main():
    """Función principal del script"""
    while True:
        limpiar_consola()
        mostrar_banner()
        mostrar_menu_principal()
        
        opcion = obtener_opcion("Selecciona una opción", ['1', '2', '3', '4', '5', '6', '7', '8'])

        if opcion == '1':
            entrenar_modelos()
        elif opcion == '2':
            evaluar_modelos()
        elif opcion == '3':
            entrenar_y_evaluar()
        elif opcion == '4':
            ver_tensorboard()
        elif opcion == '5':
            visualizar_parkings_exitosos()
        elif opcion == '6':
            control_manual_parking()
        elif opcion == '7':
            analizar_trayectorias_referencia()
        elif opcion == '8':
            print("\n5"
                  " ¡Hasta luego!")
            print("="*70)
            sys.exit(0)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n Programa interrumpido por el usuario")
        print(" PROCESO FINALIZADO")
        sys.exit(0)
