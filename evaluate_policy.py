"""
INSTRUCCIONES DE USO:
Este script evalúa los modelos entrenados (PPO y SAC) y muestra su rendimiento.
Visualiza episodios usando Pygame y calcula métricas de éxito.

ORDEN DE EJECUCIÓN: 3° (después de entrenar los modelos)
Comando: python evaluate_policy.py

El script:
- Carga los modelos PPO y SAC entrenados
- Ejecuta episodios de prueba con visualización
- Calcula tasa de éxito y recompensa promedio
- Muestra resultados comparativos
"""

import gymnasium as gym
import numpy as np
import time
import os
from stable_baselines3 import PPO, DQN
import parking_env

# Verificar que existen los modelos entrenados
if not os.path.exists("modelos/ppo_parking/ppo_final.zip"):
    print("ERROR: No se encontró el modelo PPO entrenado.")
    print("Por favor ejecuta primero: python train_parking.py")
    exit(1)

if not os.path.exists("modelos/dqn_parking/dqn_final.zip"):
    print("ERROR: No se encontró el modelo DQN entrenado.")
    print("Por favor ejecuta primero: python train_parking.py")
    exit(1)

# Registrar el entorno (solo si no está registrado)
try:
    # Extraer max_episode_steps desde parking_env.py para consistencia
    from parking_env import ParkingEnv
    _temp_env = ParkingEnv(render_mode=None, activar_ruido=False)
    max_steps = int(getattr(_temp_env, 'max_pasos', 2048))
    _temp_env.close()

    gym.register(
        id='ParkingEnv-v0',
        entry_point='parking_env:ParkingEnv',
        max_episode_steps=max_steps,
    )
except:
    pass  # Ya registrado

# Parámetros de evaluación
episodios_prueba = 100  # Número de episodios para evaluar cada modelo
visualizar = True  # Mostrar primeros episodios con Pygame
episodios_visualizar = 3  # Cuántos episodios visualizar de cada modelo

print("="*60)
print("EVALUACIÓN DE MODELOS ENTRENADOS")
print("="*60)
print(f"Episodios de prueba por modelo: {episodios_prueba}")
print(f"Episodios a visualizar: {episodios_visualizar}")
print("="*60)

# Directorio para guardar parkings exitosos
os.makedirs("parkings_exitosos", exist_ok=True)

def evaluar_modelo(modelo, nombre_modelo, num_episodios, visualizar_episodios=0):
    """
    Evalúa un modelo entrenado y retorna métricas de rendimiento.

    Args:
        modelo: Modelo de Stable-Baselines3 entrenado
        nombre_modelo: Nombre del modelo para logging
        num_episodios: Número de episodios a evaluar
        visualizar_episodios: Número de episodios a visualizar con Pygame

    Returns:
        dict con métricas de evaluación
    """
    recompensas_totales = []
    longitudes_episodio = []
    exitos = 0
    salidas_area = 0
    timeouts = 0
    # Registrar episodios exitosos para guardar y visualizar posteriormente
    episodios_exitosos = []  # cada item: { 'episodio', 'recompensa_total', 'pasos', 'modelo' }

    for episodio in range(num_episodios):
        # Visualización con ruido activado
        if episodio < visualizar_episodios and visualizar_episodios > 0:
            env = gym.make('ParkingEnv-v0', render_mode='human', activar_ruido=True)
            print(f"\n[{nombre_modelo}] Visualizando episodio {episodio + 1}/{visualizar_episodios}...")
        else:
            env = gym.make('ParkingEnv-v0', render_mode=None, activar_ruido=True)
            if episodio == visualizar_episodios and num_episodios > visualizar_episodios:
                print(f"\n[{nombre_modelo}] Evaluando episodios restantes sin visualización...")

        obs, info = env.reset()
        recompensa_episodio = 0.0
        pasos = 0
        terminado = False
        truncado = False

        # Guardar la trayectoria mínima para un episodio con éxito
        trayectoria = []

        while not terminado and not truncado:
            accion, _ = modelo.predict(obs, deterministic=True)
            obs, recompensa, terminado, truncado, info = env.step(accion)
            recompensa_episodio += float(recompensa)
            pasos += 1
            trayectoria.append({'paso': pasos, 'accion': int(accion), 'distancia': float(info.get('distancia_al_objetivo', 0.0)), 'recompensa': float(recompensa)})

            if episodio < visualizar_episodios and visualizar_episodios > 0:
                time.sleep(0.02)

        recompensas_totales.append(recompensa_episodio)
        longitudes_episodio.append(pasos)

        # Clasificar finalización usando el flag explícito del entorno
        if terminado:
            # Verificar EXPLÍCITAMENTE el flag de éxito del entorno (no solo recompensa)
            if info.get('exito_parking', False):
                exitos += 1
                tipo_fin = "ÉXITO"
                # Guardar episodio exitoso en disco
                registro = {
                    'modelo': nombre_modelo,
                    'episodio': episodio + 1,
                    'recompensa_total': recompensa_episodio,
                    'pasos': pasos,
                    'trayectoria': trayectoria,
                }
                episodios_exitosos.append(registro)
                # Guardado inmediato para no perder información
                archivo_json = os.path.join("parkings_exitosos", f"{nombre_modelo.lower()}_ep{episodio+1}.json")
                try:
                    import json
                    with open(archivo_json, 'w') as f:
                        json.dump(registro, f, indent=2)
                    if episodio < visualizar_episodios:
                        print(f"  ✓ Guardado: {archivo_json}")
                except Exception as e:
                    print(f"  ⚠ No se pudo guardar el episodio exitoso: {e}")
            else:
                salidas_area += 1
                tipo_fin = "FALLO (salida/orientación incorrecta)"
        else:
            timeouts += 1
            tipo_fin = "TIMEOUT"

        if episodio < visualizar_episodios and visualizar_episodios > 0:
            # Mostrar información detallada incluyendo posición y si está dentro
            dentro = info.get('dentro_rectangulo', False)
            pos_x = obs[0] if len(obs) > 0 else 0
            pos_y = obs[1] if len(obs) > 1 else 0
            print(f"  Resultado: {tipo_fin} | Recompensa: {recompensa_episodio:.2f} | Pasos: {pasos}")
            print(f"    Dentro del rectángulo: {dentro}")
            if info.get('exito_parking', False):
                print(f"    ✅ ÉXITO REAL VERIFICADO")

        env.close()

    # Métricas robustas (manejar listas vacías)
    tasa_exito = (exitos / max(1, num_episodios)) * 100.0
    recompensa_promedio = float(np.mean(recompensas_totales)) if len(recompensas_totales) > 0 else 0.0
    recompensa_std = float(np.std(recompensas_totales)) if len(recompensas_totales) > 0 else 0.0
    longitud_promedio = float(np.mean(longitudes_episodio)) if len(longitudes_episodio) > 0 else 0.0

    return {
        'nombre': nombre_modelo,
        'tasa_exito': tasa_exito,
        'exitos': exitos,
        'salidas_area': salidas_area,
        'timeouts': timeouts,
        'recompensa_promedio': recompensa_promedio,
        'recompensa_std': recompensa_std,
        'longitud_promedio': longitud_promedio,
        'recompensas': recompensas_totales,
        'episodios_exitosos': episodios_exitosos,
    }

# Cargar modelos entrenados
print("\n[1/3] Cargando modelos entrenados...")
modelo_ppo = PPO.load("modelos/ppo_parking/ppo_final")
print("✓ Modelo PPO cargado")
modelo_dqn = DQN.load("modelos/dqn_parking/dqn_final")
print("✓ Modelo DQN cargado")

# Evaluar PPO
print("\n" + "="*60)
print("[2/3] EVALUANDO MODELO PPO")
print("="*60)
resultados_ppo = evaluar_modelo(
    modelo_ppo,
    "PPO",
    episodios_prueba,
    episodios_visualizar
)

# Evaluar DQN
print("\n" + "="*60)
print("[3/3] EVALUANDO MODELO DQN")
print("="*60)
resultados_dqn = evaluar_modelo(
    modelo_dqn,
    "DQN",
    episodios_prueba,
    episodios_visualizar
)

# Mostrar resultados comparativos
print("\n" + "="*60)
print("RESULTADOS COMPARATIVOS")
print("="*60)

# Métricas adicionales (medianas)
def _mediana(xs):
    return float(np.median(xs)) if len(xs) > 0 else 0.0

print("\n--- MODELO PPO ---")
print(f"Tasa de éxito: {resultados_ppo['tasa_exito']:.2f}%")
print(f"Estacionamientos exitosos: {resultados_ppo['exitos']}/{episodios_prueba}")
print(f"Salidas del área: {resultados_ppo['salidas_area']}/{episodios_prueba}")
print(f"Timeouts: {resultados_ppo['timeouts']}/{episodios_prueba}")
print(f"Recompensa promedio: {resultados_ppo['recompensa_promedio']:.2f} ± {resultados_ppo['recompensa_std']:.2f} (mediana: {_mediana(resultados_ppo['recompensas']):.2f})")
print(f"Longitud promedio de episodio: {resultados_ppo['longitud_promedio']:.1f} pasos")

print("\n--- MODELO DQN ---")
print(f"Tasa de éxito: {resultados_dqn['tasa_exito']:.2f}%")
print(f"Estacionamientos exitosos: {resultados_dqn['exitos']}/{episodios_prueba}")
print(f"Salidas del área: {resultados_dqn['salidas_area']}/{episodios_prueba}")
print(f"Timeouts: {resultados_dqn['timeouts']}/{episodios_prueba}")
print(f"Recompensa promedio: {resultados_dqn['recompensa_promedio']:.2f} ± {resultados_dqn['recompensa_std']:.2f} (mediana: {_mediana(resultados_dqn['recompensas']):.2f})")
print(f"Longitud promedio de episodio: {resultados_dqn['longitud_promedio']:.1f} pasos")

# Guardar índice de parkings exitosos para visualización on-demand
def guardar_indice_parkings(res_ppo, res_dqn):
    index_path = os.path.join("parkings_exitosos", "indice.json")
    data = {
        'PPO': [{'episodio': e['episodio'], 'archivo': f"parkings_exitosos/ppo_ep{e['episodio']}.json", 'recompensa': e['recompensa_total']} for e in res_ppo['episodios_exitosos']],
        'DQN': [{'episodio': e['episodio'], 'archivo': f"parkings_exitosos/dqn_ep{e['episodio']}.json", 'recompensa': e['recompensa_total']} for e in res_dqn['episodios_exitosos']],
    }
    try:
        import json
        with open(index_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"\n✓ Índice de parkings exitosos guardado en: {index_path}")
    except Exception as e:
        print(f"\n⚠ No se pudo guardar índice de parkings exitosos: {e}")

guardar_indice_parkings(resultados_ppo, resultados_dqn)

# Generar gráfico de distribución de recompensas
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))

# Histograma de recompensas con fallback inteligente de bins
plt.subplot(1, 2, 1)
recomp_ppo = resultados_ppo['recompensas']
recomp_dqn = resultados_dqn['recompensas']

bins_ppo = max(5, min(30, len(recomp_ppo)//2 if len(recomp_ppo) > 0 else 5))
bins_dqn = max(5, min(30, len(recomp_dqn)//2 if len(recomp_dqn) > 0 else 5))

plt.hist(recomp_ppo if len(recomp_ppo) > 0 else [0], bins=bins_ppo, alpha=0.7, label='PPO', color='blue', edgecolor='black')
plt.hist(recomp_dqn if len(recomp_dqn) > 0 else [0], bins=bins_dqn, alpha=0.7, label='DQN', color='green', edgecolor='black')
plt.xlabel('Recompensa Total por Episodio')
plt.ylabel('Frecuencia')
plt.title('Distribución de Recompensas (con ruido)')
plt.legend()
plt.grid(True, alpha=0.3)

# Gráfico de barras comparativo robusto
plt.subplot(1, 2, 2)
categorias = ['Éxitos', 'Salidas', 'Timeouts']
valores_ppo = [resultados_ppo['exitos'], resultados_ppo['salidas_area'], resultados_ppo['timeouts']]
valores_dqn = [resultados_dqn['exitos'], resultados_dqn['salidas_area'], resultados_dqn['timeouts']]

x = np.arange(len(categorias))
ancho = 0.35

plt.bar(x - ancho/2, valores_ppo, ancho, label='PPO', color='blue', edgecolor='black')
plt.bar(x + ancho/2, valores_dqn, ancho, label='DQN', color='green', edgecolor='black')
plt.xlabel('Tipo de Resultado')
plt.ylabel('Cantidad')
plt.title('Comparación de Resultados (ruido activado)')
plt.xticks(x, categorias)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('evaluacion_comparativa.png', dpi=150, bbox_inches='tight')
print("\n✓ Gráfico guardado en: evaluacion_comparativa.png")
plt.close()

# Mensajes finales y verificación de parkings
total_exitos = resultados_ppo['exitos'] + resultados_dqn['exitos']
print("\n" + "="*60)
print("EVALUACIÓN COMPLETADA")
print("="*60)
print("\nArchivos generados:")
print("- evaluacion_comparativa.png: Gráficos comparativos")
if total_exitos > 0:
    print(f"- JSONs de parkings exitosos en: parkings_exitosos/ (total: {total_exitos})")
else:
    print("- No hubo parkings exitosos en esta ejecución (ajusta hiperparámetros y reintenta)")
print("\nPara más detalles del entrenamiento:")
print("- tensorboard --logdir=./logs")
print("="*60)
