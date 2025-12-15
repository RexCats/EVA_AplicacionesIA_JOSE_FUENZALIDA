"""
INSTRUCCIONES DE USO:
Script para rastrear, guardar y visualizar parkings exitosos encontrados durante la evaluación.

ORDEN DE EJECUCIÓN: Después de evaluate_policy.py
Comando: python rastrear_parkings_exitosos.py
"""

import os
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, DQN

class RastreadorParkingsExitosos:
    def __init__(self):
        self.dir_parkings = "parkings_exitosos"
        os.makedirs(self.dir_parkings, exist_ok=True)
        
        # Registrar entorno (solo si no está registrado)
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

    def evaluar_y_rastrear(self, modelo, nombre_modelo):
        """Evalúa modelo y rastrea parkings exitosos en todos los episodios posibles según el entorno."""
        from parking_env import ParkingEnv
        _temp_env = ParkingEnv(render_mode=None, activar_ruido=False)
        num_episodios = int(getattr(_temp_env, 'max_pasos', 500))
        _temp_env.close()
        print(f"\n{'='*70}")
        print(f"EVALUANDO {nombre_modelo.upper()} Y RASTREANDO PARKINGS EXITOSOS")
        print(f"{'='*70}")
        print(f"Evaluando {num_episodios} episodios...\n")
        parkings_encontrados = []
        for ep in range(num_episodios):
            env = gym.make('ParkingEnv-v0', render_mode=None, activar_ruido=True)
            obs, info = env.reset()
            recompensa_total = 0
            pasos = 0
            terminado = False
            truncado = False
            trayectoria = []
            while not terminado and not truncado:
                accion, _ = modelo.predict(obs, deterministic=True)
                obs, recompensa, terminado, truncado, info = env.step(accion)
                
                recompensa_total += recompensa
                pasos += 1
                
                trayectoria.append({
                    'paso': pasos,
                    'accion': int(accion),
                    'recompensa': float(recompensa),
                    'distancia': float(info['distancia_al_objetivo'])
                })
            
            # Revalidar éxito para evitar falsos positivos del modelo
            core = env.unwrapped
            velocidad_total = float(np.sqrt(core.velocidad_x**2 + core.velocidad_y**2))
            distancia_objetivo = float(np.sqrt((core.objetivo_x - core.posicion_x)**2 + (core.objetivo_y - core.posicion_y)**2))
            condiciones_exito = (
                info.get('dentro_rectangulo', False)
                and info.get('orientacion_correcta', False)
                and velocidad_total < core.umbral_velocidad
                and distancia_objetivo < core.umbral_distancia
            )
            es_exitoso = info.get('exito_parking', False) and condiciones_exito

            # Validación adicional: recompensa en rango razonable (más estricta)
            # Parkings reales: ~300-700 puntos. Fuera de rango se descarta.
            recompensa_valida = 250 <= recompensa_total <= 900

            if es_exitoso and recompensa_valida:
                print(f"   ✓ PARKING EXITOSO - Episodio {ep+1} ({nombre_modelo})")
                print(f"   Recompensa: {recompensa_total:.2f}")
                print(f"   Pasos: {pasos}")
                
                # Guardar información del parking exitoso con nombre estandarizado
                parking_data = {
                    'modelo': nombre_modelo,
                    'episodio': ep + 1,
                    'recompensa_total': recompensa_total,
                    'pasos': pasos,
                    'trayectoria': trayectoria
                }
                
                archivo = f"{self.dir_parkings}/{nombre_modelo.lower()}_ep{ep+1}.json"
                with open(archivo, 'w') as f:
                    json.dump(parking_data, f, indent=2)
                
                parkings_encontrados.append({
                    'episodio': ep + 1,
                    'recompensa': recompensa_total,
                    'pasos': pasos,
                    'archivo': archivo,
                    'modelo': nombre_modelo,
                })
            elif es_exitoso and not recompensa_valida:
                print(f"   ⚠ FALSO POSITIVO - Episodio {ep+1} ({nombre_modelo})")
                print(f"   Recompensa: {recompensa_total:.2f} (fuera de rango 250-900)")
                print(f"   Descartado: recompensa anómala")
            elif info.get('exito_parking', False) and not condiciones_exito:
                print(f"   ⚠ FALSO POSITIVO - Episodio {ep+1} ({nombre_modelo})")
                print(f"   Motivo: no cumple chequeo manual -> dentro:{info.get('dentro_rectangulo', False)} angulo:{info.get('orientacion_correcta', False)} vel:{velocidad_total:.2f} dist:{distancia_objetivo:.2f}")

            if (ep + 1) % 10 == 0:
                print(f"Procesados {ep+1}/{num_episodios} episodios... ({len(parkings_encontrados)} exitosos)")
            
            env.close()
        
        return parkings_encontrados
    
    def listar_parkings_disponibles(self):
        """Lista todos los parkings guardados"""
        print(f"\n{'='*70}")
        print("PARKINGS EXITOSOS DISPONIBLES PARA VISUALIZAR")
        print(f"{'='*70}\n")
        
        archivos = sorted(Path(self.dir_parkings).glob("*.json"))
        
        if not archivos:
            print("No hay parkings guardados aún.")
            return []
        
        parkings = []
        for idx, archivo in enumerate(archivos, 1):
            try:
                with open(archivo) as f:
                    data = json.load(f)
            except Exception as e:
                print(f"⚠ Archivo inválido o corrupto: {archivo.name} ({e})")
                continue

            # Usar valores por defecto si faltan claves
            modelo = data.get('modelo', 'DESCONOCIDO')
            episodio = data.get('episodio', data.get('ep', 'N/A'))
            recompensa_total = data.get('recompensa_total', data.get('recompensa', 0.0))
            pasos = data.get('pasos', len(data.get('trayectoria', [])))

            print(f"[{idx}] {archivo.name}")
            print(f"    Modelo: {modelo}")
            print(f"    Episodio: {episodio}")
            print(f"    Recompensa: {float(recompensa_total):.2f}")
            print(f"    Pasos: {pasos}")
            print()
            
            parkings.append({
                'index': idx,
                'archivo': archivo,
                'data': data,
                'modelo': modelo,
                'episodio': episodio,
                'recompensa_total': recompensa_total,
                'pasos': pasos,
            })
        
        return parkings
    
    def visualizar_parking(self, archivo):
        """Visualiza un parking exitoso guardado"""
        with open(archivo) as f:
            data = json.load(f)
        
        print(f"\n{'='*70}")
        print(f"VISUALIZANDO PARKING EXITOSO")
        print(f"{'='*70}")
        print(f"Modelo: {data['modelo']}")
        print(f"Recompensa total: {data['recompensa_total']:.2f}")
        print(f"Pasos: {data['pasos']}\n")
        
        env = gym.make('ParkingEnv-v0', render_mode='human', activar_ruido=False)
        obs, info = env.reset()
        
        for paso_data in data['trayectoria']:
            accion = paso_data['accion']
            obs, reward, terminated, truncated, info = env.step(accion)
            
            if paso_data['paso'] % 50 == 0:
                print(f"Paso {paso_data['paso']}: Distancia={paso_data['distancia']:.2f}")
            
            # Corregido: usar 'truncated' en lugar de 'truncado'
            if terminated or truncated:
                break
        
        env.close()
        print("Visualización completada")

def main():
    print("="*70)
    print("RASTREADOR DE PARKINGS EXITOSOS")
    print("="*70)
    
    rastreador = RastreadorParkingsExitosos()
    
    # Verificar modelos
    if not os.path.exists("modelos/ppo_parking/ppo_final.zip"):
        print("\n❌ Modelo PPO no encontrado")
        return
    
    if not os.path.exists("modelos/dqn_parking/dqn_final.zip"):
        print("\n❌ Modelo DQN no encontrado")
        return
    
    # Cargar modelos
    print("\nCargando modelos...")
    modelo_ppo = PPO.load("modelos/ppo_parking/ppo_final")
    modelo_dqn = DQN.load("modelos/dqn_parking/dqn_final")
    print("✓ Modelos cargados")
    
    # Evaluar PPO (todos los episodios posibles)
    parkings_ppo = rastreador.evaluar_y_rastrear(modelo_ppo, "PPO")
    # Evaluar DQN (todos los episodios posibles)
    parkings_dqn = rastreador.evaluar_y_rastrear(modelo_dqn, "DQN")
    
    # Mostrar resumen (confirmar rastreo en ambos)
    print(f"\n{'='*70}")
    print("RESUMEN")
    print(f"{'='*70}")
    print(f"Parkings exitosos PPO: {len(parkings_ppo)}")
    print(f"Parkings exitosos DQN: {len(parkings_dqn)}")
    print(f"Total parkings exitosos: {len(parkings_ppo) + len(parkings_dqn)}")
    print(f"\nGuardados en: {rastreador.dir_parkings}/")
    
    # Listar parkings disponibles
    parkings_disponibles = rastreador.listar_parkings_disponibles()
    
    # Permitir visualización interactiva
    if parkings_disponibles:
        while True:
            opcion = input("\nSelecciona un parking para visualizar (número) o 'q' para salir: ").strip()
            
            if opcion.lower() == 'q':
                break
            
            try:
                idx = int(opcion) - 1
                if 0 <= idx < len(parkings_disponibles):
                    rastreador.visualizar_parking(parkings_disponibles[idx]['archivo'])
                else:
                    print("Opción inválida")
            except ValueError:
                print("Entrada inválida")
    
    print("\n✓ Rastreo completado")

if __name__ == "__main__":
    main()
