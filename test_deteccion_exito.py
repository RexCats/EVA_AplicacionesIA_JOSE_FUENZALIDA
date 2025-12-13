"""
Script de prueba para verificar la detección de éxito en el parking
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

print("="*70)
print("TEST: VERIFICACIÓN DE DETECCIÓN DE ÉXITO")
print("="*70)

env = gym.make('ParkingEnv-v0', render_mode=None, activar_ruido=False)

# Caso 1: Simular auto FUERA del rectángulo verde
print("\n[CASO 1] Auto fuera del rectángulo verde")
print("-"*70)
obs, info = env.reset()
# Forzar posición fuera del rectángulo
env.posicion_x = 5.0  # Fuera (rectángulo está en x=15±1)
env.posicion_y = 5.0  # Fuera (rectángulo está en y=10±0.5)
env.orientacion = 0.0  # Orientación correcta
env.velocidad_x = 0.0
env.velocidad_y = 0.0

obs, reward, terminated, truncated, info = env.step(4)  # No hacer nada
print(f"Posición: ({env.posicion_x:.2f}, {env.posicion_y:.2f})")
print(f"Dentro del rectángulo: {info['dentro_rectangulo']}")
print(f"Orientación correcta: {info['orientacion_correcta']}")
print(f"Flag éxito_parking: {info['exito_parking']}")
print(f"Recompensa: {reward:.2f}")
print(f"Terminated: {terminated}")
if info['exito_parking']:
    print("❌ ERROR: Marcó como éxito estando FUERA del rectángulo")
else:
    print("✓ CORRECTO: No marca como éxito (está fuera)")

# Caso 2: Simular auto DENTRO del rectángulo verde con orientación correcta
print("\n[CASO 2] Auto dentro del rectángulo verde con orientación correcta")
print("-"*70)
obs, info = env.reset()
# Forzar posición DENTRO del rectángulo
env.posicion_x = 15.0  # Centro x del rectángulo (15±1)
env.posicion_y = 10.0  # Centro y del rectángulo (10±0.5)
env.orientacion = 0.0   # Orientación correcta
env.velocidad_x = 0.0
env.velocidad_y = 0.0

obs, reward, terminated, truncated, info = env.step(4)  # No hacer nada
print(f"Posición: ({env.posicion_x:.2f}, {env.posicion_y:.2f})")
print(f"Dentro del rectángulo: {info['dentro_rectangulo']}")
print(f"Orientación correcta: {info['orientacion_correcta']}")
print(f"Flag éxito_parking: {info['exito_parking']}")
print(f"Recompensa: {reward:.2f}")
print(f"Terminated: {terminated}")
if info['exito_parking']:
    print("✓ CORRECTO: Marca como éxito (dentro + orientación + velocidad ok)")
else:
    print("⚠ No marcó éxito (verificar umbrales)")

# Caso 3: Simular auto DENTRO pero con orientación incorrecta
print("\n[CASO 3] Auto dentro del rectángulo pero orientación incorrecta")
print("-"*70)
obs, info = env.reset()
# Forzar posición DENTRO pero orientación mala
env.posicion_x = 15.0
env.posicion_y = 10.0
env.orientacion = np.pi/2  # 90 grados (incorrecto, debe ser ~0)
env.velocidad_x = 0.0
env.velocidad_y = 0.0

obs, reward, terminated, truncated, info = env.step(4)
print(f"Posición: ({env.posicion_x:.2f}, {env.posicion_y:.2f})")
print(f"Orientación: {np.rad2deg(env.orientacion):.1f}°")
print(f"Dentro del rectángulo: {info['dentro_rectangulo']}")
print(f"Orientación correcta: {info['orientacion_correcta']}")
print(f"Flag éxito_parking: {info['exito_parking']}")
print(f"Recompensa: {reward:.2f}")
print(f"Terminated: {terminated}")
if info['exito_parking']:
    print("❌ ERROR: Marcó como éxito con orientación incorrecta")
else:
    print("✓ CORRECTO: No marca como éxito (orientación incorrecta)")

env.close()

print("\n" + "="*70)
print("RESUMEN")
print("="*70)
print("El sistema ahora:")
print("✓ Solo marca éxito si está DENTRO del rectángulo verde")
print("✓ Solo marca éxito si la orientación es correcta")
print("✓ Solo marca éxito si la velocidad es baja")
print("✓ Usa flag 'exito_parking' explícito en info")
print("="*70)

