"""
INSTRUCCIONES DE USO:
Script para controlar manualmente el auto con Pygame y lograr un parking exitoso.
La trayectoria exitosa se guarda como modelo de referencia para los algoritmos de RL.

ORDEN DE EJECUCIÓN: Opcional (para generar modelo de referencia)
Comando: python control_manual_parking.py

CONTROLES DEL TECLADO:
  ↑ (Arriba)  : Avanzar
  ↓ (Abajo)   : Retroceder
  ← (Izq)     : Girar izquierda
  → (Der)     : Girar derecha
  ESPACIO     : Frenar/Mantener posición
  R           : Reiniciar episodio
  Q           : Salir
  S           : Guardar trayectoria exitosa como referencia

El script:
- Permite control manual del vehículo con Pygame
- Detecta automáticamente cuando logras un parking exitoso
- Guarda la trayectoria exitosa como referencia
- Muestra métricas en tiempo real
"""

import gymnasium as gym
import numpy as np
import pygame
import parking_env
import json
import os
from datetime import datetime

# Registrar el entorno
gym.register(
    id='ParkingEnv-v0',
    entry_point='parking_env:ParkingEnv',
    max_episode_steps=1000,
)

class ControladorParkingManual:
    def __init__(self):
        self.env = gym.make('ParkingEnv-v0', render_mode='human', activar_ruido=False)
        self.obs, self.info = self.env.reset()
        
        # Velocidades de movimiento (ajustables)
        self.velocidad_movimiento = 0.1  # Cambio de velocidad por paso
        self.velocidad_rotacion = 0.05   # Cambio de rotación por paso
        
        # Estado actual del control
        self.accion_actual = 4  # 4 = No hacer nada
        self.trayectoria = []   # Guardar trayectoria del episodio
        self.recompensa_total = 0
        self.pasos = 0
        self.parking_exitoso = False
        self.mensaje_pantalla = ""
        self.tiempo_mensaje = 0
        
        # Crear directorio para guardar trayectorias
        os.makedirs("trayectorias_referencia", exist_ok=True)
    
    def mostrar_instrucciones(self):
        """Muestra las instrucciones de control en la consola"""
        print("="*70)
        print("CONTROL MANUAL DE ESTACIONAMIENTO")
        print("="*70)
        print("\nCONTROLES DEL TECLADO:")
        print("  ↑ (Arriba)  : Avanzar")
        print("  ↓ (Abajo)   : Retroceder")
        print("  ← (Izq)     : Girar izquierda")
        print("  → (Der)     : Girar derecha")
        print("  ESPACIO     : Frenar/Parar")
        print("  R           : Reiniciar episodio")
        print("  Q           : Salir")
        print("  S           : Guardar trayectoria exitosa")
        print("\nOBJETIVO:")
        print("  Estaciona el auto en la zona verde (arriba a la derecha)")
        print("  - Posición correcta: Dentro de la zona verde")
        print("  - Orientación: Alineado horizontalmente")
        print("  - Velocidad: Detenido (velocidad < 0.5)")
        print("\nMÉTRICAS A ALCANZAR:")
        print("  ✓ Distancia al objetivo: < 1.0 unidades")
        print("  ✓ Error angular: < 25 grados")
        print("  ✓ Velocidad: < 0.5 unidades/segundo")
        print("\n" + "="*70 + "\n")
    
    def procesar_entrada(self):
        """Procesa entrada del teclado y retorna acción"""
        keys = pygame.key.get_pressed()
        
        # Mapeo de teclas a acciones
        # 0: Avanzar, 1: Frenar, 2: Girar izq, 3: Girar der, 4: No hacer nada
        
        if keys[pygame.K_UP]:
            return 0  # Avanzar
        elif keys[pygame.K_DOWN]:
            return 1  # Frenar/Retroceder
        elif keys[pygame.K_LEFT]:
            return 2  # Girar izquierda
        elif keys[pygame.K_RIGHT]:
            return 3  # Girar derecha
        elif keys[pygame.K_SPACE]:
            return 1  # Frenar (mantener posición)
        else:
            return 4  # No hacer nada
    
    def obtener_accion(self, evento=None):
        """Obtiene la acción actual basada en entrada de teclado"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None  # Señal para salir
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    return None  # Salir con Q
                elif event.key == pygame.K_r:
                    return "reiniciar"  # Reiniciar episodio
                elif event.key == pygame.K_s:
                    return "guardar"  # Guardar trayectoria
        
        # Obtener acción continua de teclas presionadas
        return self.procesar_entrada()
    
    def guardar_trayectoria(self):
        """Guarda la trayectoria exitosa como referencia"""
        if not self.parking_exitoso:
            print("\n⚠️ No hay parking exitoso para guardar. ¡Completa primero!")
            self.mensaje_pantalla = "Debes completar un parking exitoso primero"
            self.tiempo_mensaje = 60
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        nombre_archivo = f"trayectorias_referencia/parking_exitoso_{timestamp}.json"
        
        datos_trayectoria = {
            'timestamp': timestamp,
            'recompensa_total': float(self.recompensa_total),
            'pasos': self.pasos,
            'trayectoria': self.trayectoria,
            'metricas': {
                'umbral_distancia': 1.0,
                'umbral_angular': np.deg2rad(25),
                'umbral_velocidad': 0.5
            }
        }
        
        try:
            with open(nombre_archivo, 'w') as f:
                json.dump(datos_trayectoria, f, indent=2)
            
            print(f"\n✅ Trayectoria guardada en: {nombre_archivo}")
            self.mensaje_pantalla = f"Trayectoria guardada como referencia"
            self.tiempo_mensaje = 120
        except Exception as e:
            print(f"\n❌ Error al guardar trayectoria: {e}")
            self.mensaje_pantalla = f"Error al guardar"
            self.tiempo_mensaje = 60
    
    def reiniciar_episodio(self):
        """Reinicia un nuevo episodio"""
        self.obs, self.info = self.env.reset()
        self.trayectoria = []
        self.recompensa_total = 0
        self.pasos = 0
        self.parking_exitoso = False
        self.mensaje_pantalla = "Episodio reiniciado"
        self.tiempo_mensaje = 30
        print("\n🔄 Episodio reiniciado")
    
    def actualizar_pantalla(self):
        """Actualiza el mensaje de la pantalla"""
        if self.tiempo_mensaje > 0:
            self.tiempo_mensaje -= 1
        else:
            self.mensaje_pantalla = ""
    
    def ejecutar(self):
        """Loop principal del control manual"""
        self.mostrar_instrucciones()
        
        ejecutando = True
        while ejecutando:
            # Obtener entrada del usuario
            accion = self.obtener_accion()
            
            if accion is None:
                ejecutando = False
                break
            elif accion == "reiniciar":
                self.reiniciar_episodio()
                continue
            elif accion == "guardar":
                self.guardar_trayectoria()
                continue
            
            # Ejecutar acción en el entorno
            self.obs, reward, terminated, truncated, info = self.env.step(accion)
            
            self.recompensa_total += reward
            self.pasos += 1
            
            # Guardar en trayectoria
            self.trayectoria.append({
                'accion': int(accion),
                'recompensa': float(reward),
                'observacion': self.obs.tolist() if hasattr(self.obs, 'tolist') else list(self.obs),
                'distancia': float(info['distancia_al_objetivo'])
            })
            
            # Verificar condiciones de éxito
            distancia = info['distancia_al_objetivo']
            
            # Obtener otras métricas del entorno
            velocidad_x = self.obs[2]
            velocidad_y = self.obs[3]
            orientacion = self.obs[4]
            velocidad_total = np.sqrt(velocidad_x**2 + velocidad_y**2)
            error_angular = abs(orientacion - 0.0)
            if error_angular > np.pi:
                error_angular = 2 * np.pi - error_angular
            
            # Mostrar información en consola cada 50 pasos
            if self.pasos % 50 == 0:
                print(f"Pasos: {self.pasos} | Recompensa: {self.recompensa_total:.1f} | "
                      f"Distancia: {distancia:.2f} | Velocidad: {velocidad_total:.2f}")
            
            # Actualizar mensaje de pantalla
            self.actualizar_pantalla()
            
            # Mensaje dinámico en pantalla
            if reward > 50:
                self.mensaje_pantalla = "🎉 ¡PARKING EXITOSO!"
                self.parking_exitoso = True
                self.tiempo_mensaje = 120
                print(f"\n✅ ¡PARKING EXITOSO EN {self.pasos} PASOS!")
                print(f"   Recompensa total: {self.recompensa_total:.1f}")
                print(f"   Presiona S para guardar esta trayectoria como referencia")
            elif distancia < 2.0:
                self.mensaje_pantalla = f"Distancia: {distancia:.2f} | Vel: {velocidad_total:.2f}"
            elif self.pasos % 30 == 0:
                self.mensaje_pantalla = f"Pasos: {self.pasos} | Dist: {distancia:.1f}"
            
            # Renderizar
            self.env.render()
            
            # Condiciones de terminación
            if terminated or truncated:
                if self.parking_exitoso:
                    respuesta = input("\n✅ ¡Parking exitoso! ¿Guardar trayectoria? (s/n): ")
                    if respuesta.lower() == 's':
                        self.guardar_trayectoria()
                    
                    respuesta = input("¿Reintentar? (s/n): ")
                    if respuesta.lower() == 's':
                        self.reiniciar_episodio()
                    else:
                        ejecutando = False
                else:
                    print(f"\n❌ Episodio terminado. Pasos: {self.pasos}, Recompensa: {self.recompensa_total:.1f}")
                    respuesta = input("¿Reintentar? (s/n): ")
                    if respuesta.lower() == 's':
                        self.reiniciar_episodio()
                    else:
                        ejecutando = False
        
        print("\n" + "="*70)
        print("SESIÓN FINALIZADA")
        print("="*70)
        self.env.close()

if __name__ == "__main__":
    controlador = ControladorParkingManual()
    controlador.ejecutar()

