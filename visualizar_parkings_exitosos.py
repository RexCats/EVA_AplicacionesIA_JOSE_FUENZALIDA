"""
INSTRUCCIONES DE USO:
Script para visualizar parkings exitosos bajo demanda desde los logs.
Permite buscar y reproducir episodios exitosos registrados durante el entrenamiento.

ORDEN DE EJECUCIÓN: Ejecutar después de entrenar
Comando: python visualizar_parkings_exitosos.py

El script permite:
- Seleccionar un modelo entrenado (PPO o DQN)
- Buscar parkings exitosos en los logs
- Reproducir visualmente episodios exitosos con Pygame
- Ver estadísticas de parkings exitosos
"""

import os
import sys
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, DQN
import parking_env

class VisualizadorParkingsExitosos:
    def __init__(self):
        self.modelos_disponibles = {
            'ppo': 'modelos/ppo_parking/ppo_final.zip',
            'dqn': 'modelos/dqn_parking/dqn_final.zip',
            'ppo_mejor': 'modelos/ppo_parking/mejor/best_model.zip',
            'dqn_mejor': 'modelos/dqn_parking/mejor/best_model.zip'
        }
        
        # Registrar entorno con max_episode_steps desde parking_env.py
        try:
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

    def verificar_modelos(self):
        """Verifica qué modelos están disponibles"""
        disponibles = {}
        for nombre, ruta in self.modelos_disponibles.items():
            if os.path.exists(ruta):
                disponibles[nombre] = ruta
        return disponibles
    
    def mostrar_menu_modelos(self, disponibles):
        """Muestra menu de modelos disponibles"""
        print("\n" + "="*70)
        print("MODELOS DISPONIBLES")
        print("="*70)
        
        if not disponibles:
            print("\n❌ No hay modelos entrenados disponibles")
            print("Por favor, entrena primero: python ejecutar_proyecto.py")
            return None
        
        opciones = {}
        idx = 1
        
        for nombre, ruta in disponibles.items():
            etiqueta = nombre.replace('_', ' ').title()
            print(f"\n[{idx}] {etiqueta}")
            opciones[str(idx)] = (nombre, ruta)
            idx += 1
        
        print(f"\n[{idx}] Salir")
        print("\n" + "="*70)
        
        opcion = input(f"\nSelecciona un modelo (1-{idx}): ").strip()
        
        if opcion == str(idx):
            return None
        
        return opciones.get(opcion)
    
    def cargar_modelo(self, nombre, ruta):
        """Carga el modelo especificado"""
        print(f"\nCargando modelo {nombre.upper()}...")
        
        try:
            if 'ppo' in nombre:
                modelo = PPO.load(ruta, device='cpu')
                print(f"✓ Modelo PPO cargado correctamente")
            else:
                modelo = DQN.load(ruta, device='cpu')
                print(f"✓ Modelo DQN cargado correctamente")
            
            return modelo
        except Exception as e:
            print(f"❌ Error al cargar modelo: {e}")
            return None
    
    def buscar_parkings_exitosos(self, modelo, num_episodios=50):
        """Busca parkings exitosos ejecutando episodios"""
        print(f"\nBuscando parkings exitosos (ejecutando {num_episodios} episodios)...")
        
        env = gym.make('ParkingEnv-v0', render_mode=None, activar_ruido=True)
        
        # Obtener el entorno base si está envuelto en TimeLimit
        base_env = env
        while hasattr(base_env, 'env'):
            base_env = base_env.env

        parkings_exitosos = []
        exitos = 0
        
        for ep in range(num_episodios):
            obs, _ = env.reset()
            terminado = False
            truncado = False
            pasos = 0
            recompensa_total = 0
            
            # Grabar trayectoria
            trayectoria = []
            trayectoria.append({
                'obs': obs.copy(),
                'accion': None,
                'recompensa': 0,
                'posicion': (base_env.posicion_x, base_env.posicion_y),
                'orientacion': base_env.orientacion,
                'velocidad': np.sqrt(base_env.velocidad_x**2 + base_env.velocidad_y**2)
            })
            
            while not terminado and not truncado:
                accion, _ = modelo.predict(obs, deterministic=True)
                obs, recompensa, terminado, truncado, info = env.step(accion)
                recompensa_total += recompensa
                pasos += 1
                
                trayectoria.append({
                    'obs': obs.copy(),
                    'accion': accion,
                    'recompensa': recompensa,
                    'posicion': (base_env.posicion_x, base_env.posicion_y),
                    'orientacion': base_env.orientacion,
                    'velocidad': np.sqrt(base_env.velocidad_x**2 + base_env.velocidad_y**2)
                })
                
                # Detectar éxito (recompensa > 50 indica parking exitoso)
                if terminado and recompensa > 50:
                    exitos += 1
                    parkings_exitosos.append({
                        'episodio': ep + 1,
                        'pasos': pasos,
                        'recompensa': recompensa_total,
                        'trayectoria': trayectoria
                    })
                    print(f"✓ Episodio {ep+1}: PARKING EXITOSO (pasos: {pasos}, recompensa: {recompensa_total:.0f})")
                    break
            
            if (ep + 1) % 10 == 0:
                print(f"  Procesados {ep+1} episodios... ({exitos} parkings exitosos)")
        
        env.close()
        
        print(f"\n" + "="*70)
        print(f"RESULTADOS DE BÚSQUEDA")
        print("="*70)
        print(f"Total episodios: {num_episodios}")
        print(f"Parkings exitosos encontrados: {exitos}")
        print(f"Tasa de éxito: {(exitos/num_episodios)*100:.1f}%")
        print("="*70)
        
        return parkings_exitosos
    
    def reproducir_parking_exitoso(self, parking_info):
        """Reproduce visualmente un parking exitoso"""
        print(f"\n" + "="*70)
        print(f"REPRODUCIENDO PARKING EXITOSO")
        print("="*70)
        print(f"Episodio: {parking_info['episodio']}")
        print(f"Pasos totales: {parking_info['pasos']}")
        print(f"Recompensa: {parking_info['recompensa']:.0f}")
        print("\nAbriendo visualización Pygame...\n")
        
        env = gym.make('ParkingEnv-v0', render_mode='human', activar_ruido=False)
        
        # Usar seed para reproducir exactamente la trayectoria
        env.reset(seed=42)
        
        trayectoria = parking_info['trayectoria']
        
        for paso, estado in enumerate(trayectoria[:-1]):
            # Ejecutar acción
            obs, reward, terminado, truncado, info = env.step(estado['accion'] if estado['accion'] is not None else 4)
            
            # Renderizar
            env.render()
            
            # Mostrar información
            if paso % 10 == 0:
                pos = estado['posicion']
                vel = estado['velocidad']
                print(f"Paso {paso}: Pos=({pos[0]:.2f}, {pos[1]:.2f}), Vel={vel:.2f}, Ori={estado['orientacion']:.2f}")
        
        env.close()
        print("\n Visualización completada")
    
    def mostrar_menu_parkings(self, parkings_exitosos):
        """Muestra menu de parkings disponibles para visualizar"""
        if not parkings_exitosos:
            print("\n❌ No se encontraron parkings exitosos")
            return None
        
        print("\n" + "="*70)
        print("PARKINGS EXITOSOS DISPONIBLES")
        print("="*70)
        
        for idx, parking in enumerate(parkings_exitosos, 1):
            print(f"\n[{idx}] Episodio {parking['episodio']}")
            print(f"    Pasos: {parking['pasos']}")
            print(f"    Recompensa: {parking['recompensa']:.0f}")
        
        print(f"\n[0] Salir")
        print("="*70)
        
        opcion = input(f"\nSelecciona un parking para visualizar (0-{len(parkings_exitosos)}): ").strip()
        
        if opcion == '0':
            return None
        
        try:
            idx = int(opcion) - 1
            if 0 <= idx < len(parkings_exitosos):
                return parkings_exitosos[idx]
        except ValueError:
            pass
        
        print("❌ Opción inválida")
        return None
    
    def ejecutar(self):
        """Ejecuta el flujo principal"""
        print("="*70)
        print("VISUALIZADOR DE PARKINGS EXITOSOS")
        print("="*70)
        
        # Verificar modelos disponibles
        disponibles = self.verificar_modelos()
        
        if not disponibles:
            print("\n❌ No hay modelos entrenados disponibles")
            return
        
        # Seleccionar modelo
        seleccion = self.mostrar_menu_modelos(disponibles)
        if not seleccion:
            print("\n Saliendo...")
            return
        
        nombre_modelo, ruta_modelo = seleccion
        
        # Cargar modelo
        modelo = self.cargar_modelo(nombre_modelo, ruta_modelo)
        if not modelo:
            return
        
        # Buscar parkings exitosos
        parkings_exitosos = self.buscar_parkings_exitosos(modelo, num_episodios=50)
        
        if not parkings_exitosos:
            print("\n No se encontraron parkings exitosos en esta búsqueda")
            return
        
        # Seleccionar y visualizar parking
        while True:
            parking = self.mostrar_menu_parkings(parkings_exitosos)
            if not parking:
                break
            
            self.reproducir_parking_exitoso(parking)
            
            continuar = input("\n¿Visualizar otro parking? (s/n): ").strip().lower()
            if continuar != 's':
                break
        
        print("\n SALIENDO")

if __name__ == "__main__":
    try:
        visualizador = VisualizadorParkingsExitosos()
        visualizador.ejecutar()
    except KeyboardInterrupt:
        print("\n\n Programa interrumpido por el usuario")
        sys.exit(0)

