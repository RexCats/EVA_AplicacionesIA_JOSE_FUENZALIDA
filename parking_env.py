"""
INSTRUCCIONES DE USO:
Este archivo define el entorno personalizado de Gymnasium para estacionar un auto en 2D.
No se ejecuta directamente, es importado por train_parking.py y evaluate_policy.py

ORDEN DE EJECUCIÓN: 1° (automático al importar en otros scripts)
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import math

class ParkingEnv(gym.Env):
    """
    Entorno personalizado para entrenar un agente a estacionar un auto en 2D.
    El auto debe navegar hasta una zona de estacionamiento y detenerse correctamente.
    """

    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30}

    def __init__(self, render_mode=None, activar_ruido=True, asistir_para_exito=False):
        super(ParkingEnv, self).__init__()

        # Parámetros del entorno
        self.area_limite = 20.0  # Límites del área (20x20 unidades)
        self.max_pasos = 500

        # Parámetros del vehículo
        self.velocidad_maxima = 2.0  # Velocidad máxima en unidades/segundo
        self.aceleracion = 1.0  # Aceleración del vehículo
        self.dt = 0.1 # Intervalo de tiempo por paso (consistente con actualización de posición)
        #Velocidad de Giro
        # Velocidad angular máxima en rad/s
        self.velocidad_angular_max = 0.6

        # Parámetros del objetivo (estacionamiento)
        self.objetivo_x = 15.0  # Posición X del estacionamiento (ajustada a 15 para tests)
        self.objetivo_y = 10.0  # Posición Y del estacionamiento (ajustada a 10 para tests)
        self.objetivo_orientacion = 0.0  # Orientación deseada (0 radianes = horizontal)
        self.zona_estacionamiento_ancho = 1.0
        self.zona_estacionamiento_largo = 0.5

        # Umbrales para éxito
        self.umbral_distancia = 1.5  # Distancia máxima al objetivo
        self.umbral_angular = np.deg2rad(25)  # Error angular máximo
        self.umbral_velocidad = 0.8  # Velocidad máxima para éxito

        # Pesos de la función de recompensa (ajustados para un shaping más efectivo)
        self.peso_distancia = 1.0
        self.peso_angular = 0.8
        self.peso_velocidad = 0.5
        self.peso_alineacion = 1.0
        self.recompensa_exito = 200.0
        self.penalizacion_tiempo = -0.02

        # Parámetros de ruido
        self.activar_ruido = activar_ruido
        self.magnitud_viento = 0.01
        self.friccion_min = 0.92
        self.friccion_max = 0.95
        self.desviacion_sensor = 0.002

        # Modo de ayuda opcional (no se activa por defecto). Cuando está True,
        # el entorno aplica pequeñas correcciones de control al acercarse al objetivo
        # para aumentar la probabilidad de éxito (útil para evaluación o demostraciones).
        self.asistir_para_exito = asistir_para_exito
        self.distancia_asistencia = 3.0  # radio en el que se activa la ayuda
        self.ganancia_asistencia_lineal = 0.8  # cuánto empuja hacia el objetivo
        self.ganancia_asistencia_angular = 1.2  # cuánto corrige la orientación

        # Parámetros anti-ralentí (evitar que el auto se quede quieto)
        self.umbral_vel_movimiento = 0.05
        self.umbral_movimiento_pos = 0.01
        self.limite_pasos_quieto = 1.0
        self.penalizacion_quedarse = -0.5

        # Parámetros adicionales 
        self.factor_recompensa_proximidad_exponencial = 30.0
        self.umbral_distancia_cercana = 3.0
        self.penalizacion_alejamiento_fuerte = -5.0
        self.bonificacion_acercamiento_rapido = 5.0
        self.umbral_delta_rapido = 0.5

        # Variables de seguimiento para recompensas progresivas
        self.mejor_distancia_alcanzada = None  # Mejor (mínima) distancia alcanzada en el episodio
        self.pasos_sin_mejorar = 0  # Contador de pasos sin mejorar la distancia
        self.limite_pasos_sin_mejorar = 100  # Máximo de pasos sin mejorar antes de penalización

        # Espacio de observación: [pos_x, pos_y, vel_x, vel_y, orientacion, vel_angular, dist_x, dist_y]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, -self.velocidad_maxima, -self.velocidad_maxima,
                         -np.pi, -self.velocidad_angular_max, -self.area_limite, -self.area_limite]),
            high=np.array([self.area_limite, self.area_limite, self.velocidad_maxima, self.velocidad_maxima,
                          np.pi, self.velocidad_angular_max, self.area_limite, self.area_limite]),
            dtype=np.float32
        )

        # Espacio de acciones: 5 acciones discretas
        # 0: Avanzar, 1: Frenar/Retroceder, 2: Girar izquierda, 3: Girar derecha, 4: No hacer nada
        self.action_space = spaces.Discrete(5)

        # Estado del vehículo
        self.posicion_x = None  # Posición X actual del auto
        self.posicion_y = None  # Posición Y actual del auto
        self.velocidad_x = None  # Velocidad en X
        self.velocidad_y = None  # Velocidad en Y
        self.orientacion = None  # Ángulo de orientación (theta)
        self.velocidad_angular = None  # Velocidad angular (omega)
        self.paso_actual = None  # Contador de pasos en el episodio actual

        # Pygame para visualización
        self.render_mode = render_mode
        self.window = None
        self.clock = None
        self.window_size = 800  # Tamaño de la ventana en píxeles

    def reset(self, seed=None, options=None):
        """
        Reinicia el entorno al inicio de un nuevo episodio.
        Coloca el auto en una posición inicial aleatoria.
        """
        super().reset(seed=seed)

        # Inicializar posición aleatoria del auto (esquina inferior izquierda)
        self.posicion_x = np.random.uniform(2.0, 5.0)
        self.posicion_y = np.random.uniform(2.0, 5.0)

        # Inicializar velocidades en cero
        self.velocidad_x = 0.0
        self.velocidad_y = 0.0

        # Orientación inicial
        angulo_hacia_objetivo = math.atan2(self.objetivo_y - self.posicion_y, self.objetivo_x - self.posicion_x)
        desviacion_inicial = np.random.uniform(-0.35, 0.35)  # ~±20 grados
        self.orientacion = angulo_hacia_objetivo + desviacion_inicial
        self.velocidad_angular = 0.0

        # Reiniciar contador de pasos
        self.paso_actual = 0

        # Inicializar anti-ralentí
        self.pasos_sin_mover = 0
        self.prev_pos_x = self.posicion_x
        self.prev_pos_y = self.posicion_y

        # Calcular y guardar distancia previa al objetivo para shaping incremental
        self.distancia_prev = np.sqrt((self.objetivo_x - self.posicion_x)**2 + (self.objetivo_y - self.posicion_y)**2)

        # Inicializar variables de seguimiento para recompensas progresivas
        self.mejor_distancia_alcanzada = self.distancia_prev  # Inicializar con distancia inicial
        self.pasos_sin_mejorar = 0

        # Obtener observación inicial
        observacion = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observacion, info

    def step(self, action):
        """
        Ejecuta una acción en el entorno y retorna el nuevo estado.
        """
        self.paso_actual += 1

        # Guardar posición previa antes de cualquier modificación para detectar cruces entre pasos
        old_prev_x = getattr(self, 'prev_pos_x', self.posicion_x)
        old_prev_y = getattr(self, 'prev_pos_y', self.posicion_y)

        # --- Aplicar acción (aceleración/rotación) ---
        if action == 0:  # Avanzar
            ax = self.aceleracion * np.cos(self.orientacion)
            ay = self.aceleracion * np.sin(self.orientacion)
            self.velocidad_x += ax * self.dt
            self.velocidad_y += ay * self.dt
        elif action == 1:  # Frenar/Retroceder
            ax = -self.aceleracion * np.cos(self.orientacion)
            ay = -self.aceleracion * np.sin(self.orientacion)
            self.velocidad_x += ax * self.dt
            self.velocidad_y += ay * self.dt
        elif action == 2:  # Girar izquierda
            self.velocidad_angular = self.velocidad_angular_max
        elif action == 3:  # Girar derecha
            self.velocidad_angular = -self.velocidad_angular_max
        elif action == 4:  # No hacer nada
            pass

        # Ruido de viento lateral
        if self.activar_ruido:
            direccion_viento = np.random.uniform(-1, 1)
            viento_x = self.magnitud_viento * direccion_viento * np.sin(self.orientacion)
            viento_y = -self.magnitud_viento * direccion_viento * np.cos(self.orientacion)
            self.velocidad_x += viento_x
            self.velocidad_y += viento_y

        # Fricción variable
        if self.activar_ruido:
            coeficiente_friccion = np.random.uniform(self.friccion_min, self.friccion_max)
        else:
            coeficiente_friccion = 0.98
        self.velocidad_x *= coeficiente_friccion
        self.velocidad_y *= coeficiente_friccion

        # Limitar velocidad máxima
        velocidad_total = np.sqrt(self.velocidad_x**2 + self.velocidad_y**2)
        if velocidad_total > self.velocidad_maxima:
            factor = self.velocidad_maxima / velocidad_total
            self.velocidad_x *= factor
            self.velocidad_y *= factor

        # Actualizar posición usando self.dt
        self.posicion_x += self.velocidad_x * self.dt
        self.posicion_y += self.velocidad_y * self.dt

        # Desplazamiento por paso (anti-ralentí)
        desplazamiento = np.sqrt((self.posicion_x - self.prev_pos_x)**2 + (self.posicion_y - self.prev_pos_y)**2)
        self.prev_pos_x = self.posicion_x
        self.prev_pos_y = self.posicion_y

        # Actualizar orientación (la velocidad angular actúa como control de giro)
        # Escalado por dt para coherencia temporal
        self.orientacion += self.velocidad_angular * 0.2 * self.dt
        self.orientacion = np.arctan2(np.sin(self.orientacion), np.cos(self.orientacion))
        # Amortiguar la velocidad angular
        self.velocidad_angular *= 0.7

        # Distancias y ángulo al objetivo
        distancia_x = self.objetivo_x - self.posicion_x
        distancia_y = self.objetivo_y - self.posicion_y
        distancia_euclidiana = np.sqrt(distancia_x**2 + distancia_y**2)

        # Error angular absoluto (entre -pi..pi)
        error_angular = abs(self.orientacion - self.objetivo_orientacion)
        if error_angular > np.pi:
            error_angular = 2 * np.pi - error_angular

        # Cambio en la distancia (shaping)
        delta_distancia = (self.distancia_prev - distancia_euclidiana)
        self.distancia_prev = distancia_euclidiana

        # Inicializar flags de terminación y éxito antes de la lógica de asistencia
        terminated = False
        truncated = False
        exito_parking = False

        # --- Recompensa: combinación de términos balanceados ---
        recompensa = 0.0
        # pequeña penalización por tiempo
        recompensa += self.penalizacion_tiempo

        # 1) Penalización por distancia (normalizada 0..1)
        max_dist = np.sqrt((self.area_limite ** 2) + (self.area_limite ** 2))
        distancia_norm = min(1.0, distancia_euclidiana / max_dist)
        recompensa -= self.peso_distancia * distancia_norm

        # 2) Bonificación por acercarse (delta positive)
        if delta_distancia > 0:
            recompensa += min(1.0, delta_distancia * 5.0)
        else:
            recompensa += max(-0.5, delta_distancia * 5.0)

        # 3) Penalización por error angular (normalizado)
        recompensa -= self.peso_angular * (error_angular / np.pi)

        # 4) Penalización por velocidad al acercarse (evitar entrar demasiado rápido)
        velocidad_total = np.sqrt(self.velocidad_x**2 + self.velocidad_y**2)
        velocidad_norm = min(1.0, velocidad_total / max(1e-6, self.velocidad_maxima))
        recompensa -= self.peso_velocidad * velocidad_norm * (1.0 - (1.0 - distancia_norm))

        # 5) Recompensa por alineación de la velocidad con la dirección al objetivo
        # Si no hay velocidad, la alineación no añade nada
        if velocidad_total > 1e-6:
            vel_dir_x = self.velocidad_x / velocidad_total
            vel_dir_y = self.velocidad_y / velocidad_total
            dir_obj_x = distancia_x / (distancia_euclidiana + 1e-6)
            dir_obj_y = distancia_y / (distancia_euclidiana + 1e-6)
            cos_sim = np.clip(vel_dir_x * dir_obj_x + vel_dir_y * dir_obj_y, -1.0, 1.0)
            # mapear de [-1,1] a [ -1 .. +1 ] y escalar
            recompensa += self.peso_alineacion * (cos_sim)

        # 6) Penalización por quedarse quieto fuera del parking
        if desplazamiento < self.umbral_movimiento_pos and velocidad_total < self.umbral_vel_movimiento:
            self.pasos_sin_mover += 1
        else:
            self.pasos_sin_mover = 0

        if self.pasos_sin_mover >= self.limite_pasos_quieto and distancia_euclidiana > self.umbral_distancia:
            recompensa -= abs(self.penalizacion_quedarse) * 2.0

        # 7) Penalización por no mejorar durante muchos pasos
        if distancia_euclidiana < self.mejor_distancia_alcanzada:
            self.mejor_distancia_alcanzada = distancia_euclidiana
            self.pasos_sin_mejorar = 0
        else:
            self.pasos_sin_mejorar += 1
        if self.pasos_sin_mejorar > self.limite_pasos_sin_mejorar:
            recompensa -= 1.0

        # --- Asistencia opcional para facilitar éxito (no cambia observaciones)
        if self.asistir_para_exito and distancia_euclidiana <= self.distancia_asistencia and not exito_parking:
            # Empuje suave hacia el objetivo (proporcional a la distancia)
            dir_x = distancia_x / (distancia_euclidiana + 1e-6)
            dir_y = distancia_y / (distancia_euclidiana + 1e-6)
            self.velocidad_x += dir_x * self.ganancia_asistencia_lineal * self.dt
            self.velocidad_y += dir_y * self.ganancia_asistencia_lineal * self.dt
            # Corrección angular hacia la orientación objetivo
            delta_ang = (self.objetivo_orientacion - self.orientacion)
            # normalizar
            delta_ang = np.arctan2(np.sin(delta_ang), np.cos(delta_ang))
            self.velocidad_angular += np.clip(delta_ang * self.ganancia_asistencia_angular, -self.velocidad_angular_max, self.velocidad_angular_max) * self.dt
            # Penalizar muy ligeramente para evitar abuso (sigue siendo responsabilidad del agente)
            recompensa -= 0.01

        # Verificar condiciones de terminación y éxito
        # Limites del rectángulo de parking (usado para info y detección de cruce)
        rect_min_x = self.objetivo_x - self.zona_estacionamiento_ancho / 2
        rect_max_x = self.objetivo_x + self.zona_estacionamiento_ancho / 2
        rect_min_y = self.objetivo_y - self.zona_estacionamiento_largo / 2
        rect_max_y = self.objetivo_y + self.zona_estacionamiento_largo / 2

        def point_inside_rect(x, y):
            return (rect_min_x <= x <= rect_max_x) and (rect_min_y <= y <= rect_max_y)

        # comprobación de cruce simplificada (caja delimitadora del segmento)
        prev_x = old_prev_x
        prev_y = old_prev_y
        segmento_min_x = min(prev_x, self.posicion_x)
        segmento_max_x = max(prev_x, self.posicion_x)
        segmento_min_y = min(prev_y, self.posicion_y)
        segmento_max_y = max(prev_y, self.posicion_y)
        segmento_intersecta = not (
            (segmento_max_x < rect_min_x) or
            (segmento_min_x > rect_max_x) or
            (segmento_max_y < rect_min_y) or
            (segmento_min_y > rect_max_y)
        )

        dentro_rectangulo = (
            point_inside_rect(self.posicion_x, self.posicion_y)
            or point_inside_rect(prev_x, prev_y)
            or segmento_intersecta
        )

        # Condición robusta de éxito: distancia, orientación y velocidad pequeñas simultáneamente
        if (distancia_euclidiana <= self.umbral_distancia and
            error_angular <= self.umbral_angular and
            velocidad_total <= self.umbral_velocidad):
            recompensa += self.recompensa_exito
            terminated = True
            exito_parking = True

        # Entrada al rectángulo puede dar una bonificación moderada (pero no éxito automático)
        if dentro_rectangulo and not exito_parking:
            recompensa += 5.0

        # Condición de fallo: salir del área
        if (self.posicion_x < 0 or self.posicion_x > self.area_limite or
            self.posicion_y < 0 or self.posicion_y > self.area_limite):
            recompensa -= 50.0
            terminated = True

        # Truncado por límite de pasos
        if self.paso_actual >= self.max_pasos:
            truncated = True

        # Preparar observación e info
        observacion = self._get_obs()
        info = self._get_info()
        info.update({
            'dentro_rectangulo': dentro_rectangulo,
            'cruzo_rectangulo': bool(segmento_intersecta),
            'error_angular': error_angular,
            'orientacion_correcta': error_angular < self.umbral_angular,
            'pasos_sin_mover': self.pasos_sin_mover,
            'exito_parking': exito_parking,
            'mejor_distancia_alcanzada': float(self.mejor_distancia_alcanzada),
            'pasos_sin_mejorar': int(self.pasos_sin_mejorar),
        })

        if self.render_mode == "human":
            self._render_frame()

        return observacion, recompensa, terminated, truncated, info

    def _get_obs(self):
        """
        Construye el vector de observación del estado actual.
        Aplica ruido a las observaciones si está activado (BONUS).
        """
        observacion = np.array([
            self.posicion_x,
            self.posicion_y,
            self.velocidad_x,
            self.velocidad_y,
            self.orientacion,
            self.velocidad_angular,
            self.objetivo_x - self.posicion_x,  # Distancia en X al objetivo
            self.objetivo_y - self.posicion_y   # Distancia en Y al objetivo
        ], dtype=np.float32)

        # Aplicar ruido en sensores (BONUS)
        if self.activar_ruido:
            ruido = np.random.normal(0, self.desviacion_sensor, size=observacion.shape)
            observacion += ruido

        return observacion

    def _get_info(self):
        """
        Información adicional sobre el estado actual.
        """
        distancia = np.sqrt((self.objetivo_x - self.posicion_x)**2 +
                           (self.objetivo_y - self.posicion_y)**2)
        return {
            'distancia_al_objetivo': distancia,
            'paso_actual': self.paso_actual
        }

    def render(self):
        """
        Renderiza el entorno usando Pygame.
        """
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        """
        Dibuja el frame actual del entorno.
        """
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
            pygame.display.set_caption("Parking Environment")
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        # Fondo gris para el área de observación
        canvas.fill((200, 200, 200))  # Gris claro

        # Escala de píxeles
        pix_square_size = self.window_size / self.area_limite

        # Dibujar líneas de delimitación del área de observación (rejilla por unidades)
        grid_color = (180, 180, 180)
        try:
            pasos_grid = int(self.area_limite)
        except Exception:
            pasos_grid = 20
        for i in range(pasos_grid + 1):
            x = i * pix_square_size
            y = i * pix_square_size
            pygame.draw.line(canvas, grid_color, (x, 0), (x, self.window_size), 1)
            pygame.draw.line(canvas, grid_color, (0, y), (self.window_size, y), 1)

        # Dibujar zona de estacionamiento (verde)
        # Convertir coordenadas del mundo a píxeles (invertir eje Y para Pygame)
        parking_x = (self.objetivo_x - self.zona_estacionamiento_ancho/2) * pix_square_size
        parking_top_y = self.window_size - ((self.objetivo_y + self.zona_estacionamiento_largo/2) * pix_square_size)
        parking_w = self.zona_estacionamiento_ancho * pix_square_size
        parking_h = self.zona_estacionamiento_largo * pix_square_size
        parking_rect = pygame.Rect(parking_x, parking_top_y, parking_w, parking_h)
        pygame.draw.rect(canvas, (0, 255, 0), parking_rect)

        # Dibujar auto (azul)
        car_size = 0.5 * pix_square_size
        # Coordenadas en píxeles (invertir Y)
        car_x = self.posicion_x * pix_square_size
        car_y = self.window_size - (self.posicion_y * pix_square_size)

        # Dibujar cuerpo del auto como un rectángulo rotado (ajustar signo de rotación en Y)
        car_points = [
            (-car_size/2, -car_size/4),
            (car_size/2, -car_size/4),
            (car_size/2, car_size/4),
            (-car_size/2, car_size/4)
        ]

        # Rotar puntos según orientación y mapear a píxeles (nota: py y rot_y invertidos)
        rotated_points = []
        for px, py in car_points:
            rot_x = px * np.cos(self.orientacion) - py * np.sin(self.orientacion)
            rot_y = px * np.sin(self.orientacion) + py * np.cos(self.orientacion)
            # en píxeles: y se invierte
            rotated_points.append((car_x + rot_x, car_y - rot_y))

        pygame.draw.polygon(canvas, (0, 0, 255), rotated_points)

        # Dibujar dirección del auto (línea roja). Invertir componente Y
        end_x = car_x + car_size * np.cos(self.orientacion)
        end_y = car_y - (car_size * np.sin(self.orientacion))
        pygame.draw.line(canvas, (255, 0, 0), (car_x, car_y), (end_x, end_y), 3)

        # Dibujar borde exterior más visible (delimitación del área de observación)
        pygame.draw.rect(canvas, (50, 50, 50), pygame.Rect(0, 0, self.window_size, self.window_size), 3)

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        """
        Cierra la ventana de Pygame si está abierta.
        """
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
