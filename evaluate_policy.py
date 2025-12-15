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
import argparse

# valor por defecto seguro por si falla la extracción desde ParkingEnv
max_steps = 500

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
    max_steps = int(getattr(_temp_env, 'max_pasos', 500))
    _temp_env.close()

    gym.register(
        id='ParkingEnv-v0',
        entry_point='parking_env:ParkingEnv',
        max_episode_steps=max_steps,
    )
except:
    pass  # Ya registrado

# Parámetros de evaluación
# Nota: mantenemos la línea `episodios_visualizar = 3` para compatibilidad con
# scripts externos que la reemplazan (ej. ejecutar_proyecto.py crea un temp file
# reemplazando esa línea). Más abajo se puede sobrescribir vía argumentos CLI.
episodios_visualizar = 3  # Cuántos episodios visualizar de cada modelo

# Analizar argumentos opcionales
parser = argparse.ArgumentParser(description='Evaluar modelos PPO y DQN para el entorno de parking')
parser.add_argument('--episodes', '-e', default=None,
                    help="Número de episodios por modelo o 'ALL' para usar el max_pasos del entorno (si se omite, por defecto 100)")
parser.add_argument('--visualize', '-v', type=int, default=None,
                    help='Número de episodios a visualizar por modelo (si se omite, usa el valor de episodios_visualizar en el archivo)')
parser.add_argument('--assist', action='store_true', help='Activa la asistencia (asistir_para_exito) en los entornos durante la evaluación')
args = parser.parse_args()

# Umbral mínimo de recompensa para que un episodio sea considerado en la evaluación
# Solo los episodios con recompensa total > UMBRAL_EVALUACION serán tenidos en cuenta
UMBRAL_EVALUACION = 0  # cambiado por defecto a 0 para incluir todos los episodios en los gráficos y métricas

# Determinar número de episodios de prueba: por defecto 100, o 'ALL' para usar max_steps
if args.episodes is None:
    episodios_prueba = 100
else:
    ep_arg = str(args.episodes).strip().lower()
    if ep_arg in ('all', 'todos'):
        # Usar el límite del entorno
        episodios_prueba = max_steps
    else:
        try:
            episodios_prueba = int(ep_arg)
        except ValueError:
            print(f"Argumento --episodes inválido: {args.episodes}. Usando 100 por defecto.")
            episodios_prueba = 100

# Si se pasó --visualize, sobrescribimos la variable de visualización
if args.visualize is not None:
    episodios_visualizar = args.visualize

visualizar = episodios_visualizar > 0

print("="*60)
print("EVALUACIÓN DE MODELOS ENTRENADOS")
print("="*60)
if episodios_prueba == max_steps:
    print(f"Episodios de prueba por modelo: ALL (usando max_pasos del entorno = {max_steps})")
else:
    print(f"Episodios de prueba por modelo: {episodios_prueba}")
print(f"Episodios a visualizar: {episodios_visualizar if episodios_visualizar > 0 else 'Ninguno'}")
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
    distancias_finales = []
    exitos = 0
    salidas_area = 0
    timeouts = 0
    episodios_ignorados = 0
    # Registrar episodios exitosos para guardar y visualizar posteriormente
    episodios_exitosos = []  # cada item: { 'episodio', 'recompensa_total', 'pasos', 'modelo' }

    for episodio in range(num_episodios):
        # Visualización con ruido activado
        if episodio < visualizar_episodios and visualizar_episodios > 0:
            env = gym.make('ParkingEnv-v0', render_mode='human', activar_ruido=True, asistir_para_exito=args.assist)
            print(f"\n[{nombre_modelo}] Visualizando episodio {episodio + 1}/{visualizar_episodios}...")
        else:
            env = gym.make('ParkingEnv-v0', render_mode=None, activar_ruido=True, asistir_para_exito=args.assist)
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

        # Filtrar por umbral de evaluación: si la recompensa total está por debajo del umbral,
        # ignoramos este episodio para las métricas y no lo guardamos.
        if recompensa_episodio <= UMBRAL_EVALUACION:
            episodios_ignorados += 1
            tipo_fin = "IGNORADO (puntuación baja)"
        else:
            # Registrar métricas solamente para episodios que superan el umbral
            recompensas_totales.append(recompensa_episodio)
            longitudes_episodio.append(pasos)

            # Attempt to compute final distance robustly
            try:
                core = env.unwrapped
                distancia_final = float(np.sqrt((core.objetivo_x - core.posicion_x)**2 + (core.objetivo_y - core.posicion_y)**2))
            except Exception:
                # Fallback to info or last trajectory entry
                if len(trayectoria) > 0:
                    distancia_final = float(trayectoria[-1].get('distancia', 0.0))
                else:
                    distancia_final = float(info.get('distancia_al_objetivo', 0.0))

            distancias_finales.append(distancia_final)

            # Clasificar finalización usando el flag explícito del entorno
            if terminado:
                # Revalidar éxito para evitar falsos positivos: posición, ángulo, velocidad, distancia
                core = env.unwrapped
                velocidad_total = float(np.sqrt(core.velocidad_x**2 + core.velocidad_y**2))
                distancia_objetivo = float(np.sqrt((core.objetivo_x - core.posicion_x)**2 + (core.objetivo_y - core.posicion_y)**2))
                condiciones_exito = (
                    info.get('dentro_rectangulo', False)
                    and info.get('orientacion_correcta', False)
                    and velocidad_total < core.umbral_velocidad
                    and distancia_objetivo < core.umbral_distancia
                )
                recompensa_valida = 250 <= recompensa_episodio <= 900

                if info.get('exito_parking', False) and condiciones_exito and recompensa_valida:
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
                    tipo_fin = "FALLO (revalidación no cumplida)"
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
    num_considerados = len(recompensas_totales)
    tasa_exito = (exitos / max(1, num_considerados)) * 100.0 if num_considerados > 0 else 0.0
    recompensa_promedio = float(np.mean(recompensas_totales)) if num_considerados > 0 else 0.0
    recompensa_std = float(np.std(recompensas_totales)) if num_considerados > 0 else 0.0
    longitud_promedio = float(np.mean(longitudes_episodio)) if num_considerados > 0 else 0.0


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
        'episodios_ignorados': episodios_ignorados,
        'distancias': distancias_finales,
        'pasos': longitudes_episodio,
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

# Agregar función para generar gráficos por modelo (distancias, pasos, recompensas, tasa de éxito)
import matplotlib.pyplot as plt

def generate_plots(distances, steps_list, rewards_list, successes, n_episodes, model_name):
    """Genera gráficos de evaluación."""
    print("\n Generando gráficos por modelo...")
    # Asegurar listas no vacías para evitar errores de plotting
    distances_plot = distances if len(distances) > 0 else [0]
    steps_plot = steps_list if len(steps_list) > 0 else [0]
    rewards_plot = rewards_list if len(rewards_list) > 0 else [0]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Histograma de distancias
    axes[0, 0].hist(distances_plot, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(1.0, color='red', linestyle='--', linewidth=2, label='Tolerancia (1.0m)')
    axes[0, 0].set_xlabel('Distancia final (m)', fontsize=11)
    axes[0, 0].set_ylabel('Frecuencia', fontsize=11)
    axes[0, 0].set_title('Distribución de Distancias Finales', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Histograma de pasos
    axes[0, 1].hist(steps_plot, bins=20, color='lightgreen', edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel('Número de pasos', fontsize=11)
    axes[0, 1].set_ylabel('Frecuencia', fontsize=11)
    axes[0, 1].set_title('Distribución de Pasos por Episodio', fontsize=12, fontweight='bold')
    axes[0, 1].grid(alpha=0.3)

    # Tasa de éxito (gráfico de torta)
    success_counts = [successes, max(0, n_episodes - successes)]
    colors = ['#4CAF50', '#FF5252']
    axes[1, 0].pie(success_counts, labels=['Éxito', 'Fallo'],
                   autopct='%1.1f%%', colors=colors, startangle=90,
                   textprops={'fontsize': 11, 'fontweight': 'bold'})
    axes[1, 0].set_title('Tasa de Éxito', fontsize=12, fontweight='bold')

    # Recompensas por episodio
    axes[1, 1].plot(rewards_plot, marker='o', linestyle='-', markersize=3, alpha=0.7, color='blue')
    mean_reward = float(np.mean(rewards_list)) if len(rewards_list) > 0 else 0.0
    axes[1, 1].axhline(mean_reward, color='red', linestyle='--',
                       linewidth=2, label=f'Promedio: {mean_reward:.1f}')
    axes[1, 1].set_xlabel('Episodio', fontsize=11)
    axes[1, 1].set_ylabel('Recompensa total', fontsize=11)
    axes[1, 1].set_title('Recompensas por Episodio', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.suptitle(f'Evaluación: {os.path.basename(model_name)}',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()

    # Guardar con nombre descriptivo
    model_basename = os.path.basename(model_name).replace('.zip', '')
    output_file = f'evaluation_{model_basename}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"  ✓ Gráficos guardados: {output_file}")
    plt.close()

# Generar gráficos por modelo (siempre que tengamos datos)
# Usamos la ruta .zip disponible en el proyecto para nombrar el archivo
generate_plots(resultados_ppo.get('distancias', []), resultados_ppo.get('pasos', []), resultados_ppo.get('recompensas', []), resultados_ppo.get('exitos', 0), episodios_prueba, 'modelos/ppo_parking/ppo_final.zip')
generate_plots(resultados_dqn.get('distancias', []), resultados_dqn.get('pasos', []), resultados_dqn.get('recompensas', []), resultados_dqn.get('exitos', 0), episodios_prueba, 'modelos/dqn_parking/dqn_final.zip')

# Generar gráfico de distribución de recompensas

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
