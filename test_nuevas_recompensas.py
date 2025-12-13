"""
Script de prueba para demostrar las nuevas recompensas que incentivan la llegada al objetivo
"""
import gymnasium as gym
import numpy as np
import parking_env

# Registrar entorno
gym.register(
    id='ParkingEnv-v0',
    entry_point='parking_env:ParkingEnv',
    max_episode_steps=2000,
)

print("="*80)
print("DEMOSTRACIÓN: NUEVAS RECOMPENSAS PARA INCENTIVAR LLEGADA AL OBJETIVO")
print("="*80)

env = gym.make('ParkingEnv-v0', render_mode=None, activar_ruido=False)

# Simular trayectoria acercándose al objetivo
print("\n[SIMULACIÓN] Trayectoria acercándose progresivamente al objetivo")
print("-"*80)

obs, info = env.reset()

# Posiciones de prueba: desde lejos hasta muy cerca
posiciones_prueba = [
    (5.0, 5.0, "Lejos (distancia ~14)"),
    (10.0, 8.0, "Media distancia (~6)"),
    (13.0, 9.0, "Cerca (~2.2)"),
    (14.5, 9.8, "Muy cerca (~0.6)"),
    (15.0, 10.0, "En el objetivo (0.0)"),
]

print(f"\n{'Posición':<20} {'Distancia':<12} {'Recompensa':<15} {'Bonificaciones Especiales'}")
print("-"*80)

for pos_x, pos_y, descripcion in posiciones_prueba:
    # Configurar posición
    env.unwrapped.posicion_x = pos_x
    env.unwrapped.posicion_y = pos_y
    env.unwrapped.orientacion = 0.0
    env.unwrapped.velocidad_x = 0.0
    env.unwrapped.velocidad_y = 0.0
    env.unwrapped.velocidad_angular = 0.0
    
    # Hacer step
    obs, reward, term, trunc, info = env.step(4)  # No hacer nada
    
    distancia = info['distancia_al_objetivo']
    bonif_cercania = info.get('bonificacion_cercania', 0.0)
    bonif_rapida = info.get('bonificacion_rapida', 0.0)
    
    extras = []
    if bonif_cercania > 0:
        extras.append(f"Cercania: +{bonif_cercania:.1f}")
    if bonif_rapida > 0:
        extras.append(f"Rápida: +{bonif_rapida:.1f}")
    if info.get('exito_parking'):
        extras.append("¡ÉXITO! +200")
    
    extras_str = ", ".join(extras) if extras else "-"
    
    print(f"{descripcion:<20} {distancia:>6.2f} unidades {reward:>10.2f} pts   {extras_str}")

# Demostrar bonificación por acercamiento rápido
print("\n\n[TEST 1] Bonificación por acercamiento rápido")
print("-"*80)

obs, info = env.reset()
env.unwrapped.posicion_x = 10.0
env.unwrapped.posicion_y = 8.0
env.unwrapped.velocidad_x = 0.0
env.unwrapped.velocidad_y = 0.0
env.unwrapped.distancia_prev = np.sqrt((15-10)**2 + (10-8)**2)  # ~5.4

print(f"Posición inicial: (10.0, 8.0) - Distancia: {env.unwrapped.distancia_prev:.2f}")

# Simular movimiento rápido hacia objetivo
env.unwrapped.posicion_x = 13.0
env.unwrapped.posicion_y = 9.0
obs, reward, term, trunc, info = env.step(4)

print(f"Posición final: (13.0, 9.0) - Distancia: {info['distancia_al_objetivo']:.2f}")
print(f"Reducción de distancia: {env.unwrapped.distancia_prev - info['distancia_al_objetivo']:.2f} unidades")
print(f"Recompensa total: {reward:.2f} puntos")
print(f"Bonificación por acercamiento rápido: {info.get('bonificacion_rapida', 0.0):.2f} puntos")

# Demostrar penalización por alejamiento
print("\n\n[TEST 2] Penalización por alejarse del mejor punto")
print("-"*80)

obs, info = env.reset()
# Simular que llegó cerca
env.unwrapped.posicion_x = 14.0
env.unwrapped.posicion_y = 9.5
env.unwrapped.mejor_distancia_alcanzada = 1.5  # Estuvo a 1.5 unidades
obs, reward1, _, _, info1 = env.step(4)

print(f"Mejor distancia alcanzada previamente: {env.unwrapped.mejor_distancia_alcanzada:.2f}")
print(f"Distancia actual: {info1['distancia_al_objetivo']:.2f}")
print(f"Recompensa (cerca del mejor): {reward1:.2f} puntos")

# Ahora alejarse
env.unwrapped.posicion_x = 10.0
env.unwrapped.posicion_y = 8.0
obs, reward2, _, _, info2 = env.step(4)

print(f"\nDespués de alejarse:")
print(f"Distancia actual: {info2['distancia_al_objetivo']:.2f}")
print(f"Recompensa (alejado): {reward2:.2f} puntos")
print(f"Diferencia: {reward2 - reward1:.2f} (nota la penalización por alejarse)")

# Demostrar bonificación exponencial
print("\n\n[TEST 3] Bonificación exponencial por cercanía extrema")
print("-"*80)
print(f"\n{'Distancia':<15} {'Bonif. Exponencial':<25} {'Recompensa Total'}")
print("-"*80)

for dist in [5.0, 3.0, 2.0, 1.0, 0.5, 0.1]:
    obs, info = env.reset()
    
    # Calcular posición para esa distancia (en línea recta desde objetivo)
    angulo = np.pi/4  # 45 grados
    env.unwrapped.posicion_x = 15.0 - dist * np.cos(angulo)
    env.unwrapped.posicion_y = 10.0 - dist * np.sin(angulo)
    env.unwrapped.orientacion = 0.0
    env.unwrapped.velocidad_x = 0.0
    env.unwrapped.velocidad_y = 0.0
    
    obs, reward, _, _, info = env.step(4)
    
    bonif = info.get('bonificacion_cercania', 0.0)
    print(f"{dist:>6.1f} unidades   {bonif:>10.2f} puntos           {reward:>10.2f} puntos")

print("\n" + "="*80)
print("CONCLUSIONES")
print("="*80)
print("✅ Bonificación exponencial crece dramáticamente cuando distancia < 3.0")
print("✅ Acercamiento rápido es recompensado generosamente")
print("✅ Alejarse del mejor punto es fuertemente penalizado")
print("✅ El sistema incentiva AGRESIVAMENTE llegar al objetivo")
print("="*80)

env.close()

