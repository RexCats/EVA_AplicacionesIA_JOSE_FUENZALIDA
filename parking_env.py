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

    def __init__(self, render_mode=None, activar_ruido=True):
        super(ParkingEnv, self).__init__()

        # Parámetros del entorno
        self.area_limite = 20.0  # Límites del área (20x20 unidades)
        self.max_pasos = 2048

        # Parámetros del vehículo
        self.velocidad_maxima = 2.0  # Velocidad máxima en unidades/segundo
        self.aceleracion = 0.1  # Aceleración del vehículo
        #Velocidad de Giro
        # Velocidad angular máxima en rad/s
        self.velocidad_angular_max = 0.6

        # Parámetros del objetivo (estacionamiento)
        self.objetivo_x = self.area_limite / 2.0  # Posición X del estacionamiento (centro)
        self.objetivo_y = self.area_limite / 2.0  # Posición Y del estacionamiento (centro)
        self.objetivo_orientacion = 0.0  # Orientación deseada (0 radianes = horizontal)
        self.zona_estacionamiento_ancho = 2.0
        self.zona_estacionamiento_largo = 1.0

        # Umbrales para éxito (RELAJADOS para facilitar aprendizaje)
        self.umbral_distancia = 1.5  # Distancia máxima al objetivo (AUMENTADO de 1.0)
        self.umbral_angular = np.deg2rad(25)  # Error angular máximo (AUMENTADO de 25° a 35°)
        self.umbral_velocidad = 0.8  # Velocidad máxima para éxito (AUMENTADO de 0.5 a 0.8)

        # Pesos de la función de recompensa (mejorados para convergencia)
        self.peso_distancia = 0.3  # Penalización por distancia (aumentado de 0.1 a 0.3)
        self.peso_angular = 0.3  # Penalización por desalineación angular (reducido de 0.5)
        self.peso_velocidad = 0.05  # Penalización por velocidad excesiva (aumentado de 0.05)
        self.recompensa_exito = 100.0  # Recompensa por estacionar correctamente
        self.penalizacion_tiempo = -0.05  # Penalización por cada paso (reducida de -0.1)

        # Parámetros de ruido
        self.activar_ruido = activar_ruido  # Activar/desactivar ruido
        self.magnitud_viento = 0.01  # Intensidad del viento lateral (REDUCIDA para estabilidad)
        self.friccion_min = 0.92  # Coeficiente de fricción mínimo (REDUCIDO de 0.98 a 0.92 para frenar más rápido)
        self.friccion_max = 0.95  # Coeficiente de fricción máximo (REDUCIDO de 1.0 a 0.95)
        self.desviacion_sensor = 0.002  # Desviación estándar del ruido en sensores (REDUCIDA)

        # Parámetros anti-ralentí (evitar que el auto se quede quieto)
        self.umbral_vel_movimiento = 0.05  # Velocidad mínima para considerar que se mueve
        self.umbral_movimiento_pos = 0.01  # Desplazamiento mínimo por paso
        self.limite_pasos_quieto = 30      # Límite de pasos permitidos quieto fuera del parking
        self.penalizacion_quedarse = -0.5  # Penalización por paso al superar límite (fuera del parking)

        # Parámetros adicionales para incentivar llegada al objetivo
        self.factor_recompensa_proximidad_exponencial = 30.0  # Factor para bonificación exponencial cuando está muy cerca
        self.umbral_distancia_cercana = 3.0  # Distancia para activar bonificación exponencial (unidades)
        self.penalizacion_alejamiento_fuerte = -2.0  # Penalización adicional por alejarse del mejor punto
        self.bonificacion_acercamiento_rapido = 5.0  # Bonificación extra por reducir distancia rápidamente
        self.umbral_delta_rapido = 0.5  # Umbral de reducción de distancia para considerar "rápido"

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
        self.orientacion = angulo_hacia_objetivo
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

        # Aplicar acción
        if action == 0:  # Avanzar
            aceleracion_x = self.aceleracion * np.cos(self.orientacion)
            aceleracion_y = self.aceleracion * np.sin(self.orientacion)
            self.velocidad_x += aceleracion_x
            self.velocidad_y += aceleracion_y
        elif action == 1:  # Frenar/Retroceder
            aceleracion_x = -self.aceleracion * np.cos(self.orientacion)
            aceleracion_y = -self.aceleracion * np.sin(self.orientacion)
            self.velocidad_x += aceleracion_x
            self.velocidad_y += aceleracion_y
        elif action == 2:  # Girar izquierda
            self.velocidad_angular = self.velocidad_angular_max
        elif action == 3:  # Girar derecha
            self.velocidad_angular = -self.velocidad_angular_max
        elif action == 4:  # No hacer nada
            pass

        # Aplicar ruido de viento lateral (BONUS)
        if self.activar_ruido:
            direccion_viento = np.random.uniform(-1, 1)
            viento_x = self.magnitud_viento * direccion_viento * np.sin(self.orientacion)
            viento_y = -self.magnitud_viento * direccion_viento * np.cos(self.orientacion)
            self.velocidad_x += viento_x
            self.velocidad_y += viento_y

        # Aplicar fricción variable (BONUS)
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

        # Actualizar posición
        self.posicion_x += self.velocidad_x * 0.1  # dt = 0.1
        self.posicion_y += self.velocidad_y * 0.1

        # Medir desplazamiento por paso (anti-ralentí)
        desplazamiento = np.sqrt((self.posicion_x - self.prev_pos_x)**2 + (self.posicion_y - self.prev_pos_y)**2)
        self.prev_pos_x = self.posicion_x
        self.prev_pos_y = self.posicion_y

        # Actualizar orientación
        # Aplicar giro con mayor ganancia para giros más rápidos
        # factor_giro incrementa cuánto rota el vehículo por unidad de velocidad angular
        self.orientacion += self.velocidad_angular * 0.2
        # Normalizar orientación entre -pi y pi
        self.orientacion = np.arctan2(np.sin(self.orientacion), np.cos(self.orientacion))

        # Decrementar velocidad angular (fricción rotacional)
        # Mayor amortiguamiento para permitir detener la rotación rápidamente tras soltar el control
        self.velocidad_angular *= 0.7

        # Calcular distancia y error angular al objetivo
        distancia_x = self.objetivo_x - self.posicion_x
        distancia_y = self.objetivo_y - self.posicion_y
        distancia_euclidiana = np.sqrt(distancia_x**2 + distancia_y**2)

        # Recompensa por reducción de distancia respecto al paso anterior
        delta_distancia = (self.distancia_prev - distancia_euclidiana)
        self.distancia_prev = distancia_euclidiana

        # NUEVA FUNCIÓN DE RECOMPENSA SIMPLIFICADA Y BALANCEADA
        # Principio: penalizar cada paso, recompensar solo el éxito

        # Inicializar recompensa base: pequeña penalización por cada paso
        recompensa = -0.1  # Penalización por tiempo para incentivar eficiencia

        # Bonificación moderada por acercarse (evitar acumulación excesiva)
        if delta_distancia > 0:
            # Solo si se acerca, dar pequeña bonificación (máximo +2 por paso)
            recompensa += min(2.0, delta_distancia * 5.0)
        else:
            # Penalización leve por alejarse
            recompensa += max(-1.0, delta_distancia * 5.0)

        # Actualizar mejor distancia para tracking
        if distancia_euclidiana < self.mejor_distancia_alcanzada:
            self.mejor_distancia_alcanzada = distancia_euclidiana
            self.pasos_sin_mejorar = 0
        else:
            self.pasos_sin_mejorar += 1

        # Penalización progresiva si no mejora durante mucho tiempo
        if self.pasos_sin_mejorar > 100:
            recompensa -= 0.5

        # Penalización por quedarse quieto fuera del parking
        if desplazamiento < self.umbral_movimiento_pos and velocidad_total < self.umbral_vel_movimiento:
            self.pasos_sin_mover += 1
        else:
            self.pasos_sin_mover = 0


        # Penalización fuerte por quedarse quieto fuera del parking
        dentro_rectangulo = (
            (self.objetivo_x - self.zona_estacionamiento_ancho/2) <= self.posicion_x <= (self.objetivo_x + self.zona_estacionamiento_ancho/2)
            and (self.objetivo_y - self.zona_estacionamiento_largo/2) <= self.posicion_y <= (self.objetivo_y + self.zona_estacionamiento_largo/2)
        )

        if (not dentro_rectangulo) and (self.pasos_sin_mover >= self.limite_pasos_quieto):
            recompensa -= 2.0  # Penalización significativa por quedarse quieto fuera

        # Verificar condiciones de terminación
        terminated = False
        truncated = False
        exito_parking = False

        error_angular = abs(self.orientacion - self.objetivo_orientacion)
        if error_angular > np.pi:
            error_angular = 2 * np.pi - error_angular

        # Condición de éxito: dentro del rectángulo + orientación correcta + baja velocidad
        if dentro_rectangulo:
            if (error_angular < self.umbral_angular) and (velocidad_total < self.umbral_velocidad):
                # GRAN RECOMPENSA ÚNICA POR ÉXITO (no acumulativa)
                recompensa += 500.0
                terminated = True
                exito_parking = True
            # Si está dentro pero no cumple condiciones, NO dar bonificación
            # (evita acumular puntos quedándose dentro sin completar)

        # Condición de fallo: salir del área
        if (self.posicion_x < 0 or self.posicion_x > self.area_limite or
            self.posicion_y < 0 or self.posicion_y > self.area_limite):
            recompensa -= 50.0  # Penalización por salir
            terminated = True

        # Condición de truncado: límite de pasos
        if self.paso_actual >= self.max_pasos:
            truncated = True

        # Obtener observación
        observacion = self._get_obs()
        info = self._get_info()
        info.update({
            'dentro_rectangulo': dentro_rectangulo,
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
        canvas.fill((255, 255, 255))  # Fondo blanco

        # Escala de píxeles
        pix_square_size = self.window_size / self.area_limite

        # Dibujar zona de estacionamiento (verde)
        parking_rect = pygame.Rect(
            (self.objetivo_x - self.zona_estacionamiento_ancho/2) * pix_square_size,
            (self.objetivo_y - self.zona_estacionamiento_largo/2) * pix_square_size,
            self.zona_estacionamiento_ancho * pix_square_size,
            self.zona_estacionamiento_largo * pix_square_size
        )
        pygame.draw.rect(canvas, (0, 255, 0), parking_rect)

        # Dibujar auto (azul)
        car_size = 0.5 * pix_square_size
        car_x = self.posicion_x * pix_square_size
        car_y = self.posicion_y * pix_square_size

        # Dibujar cuerpo del auto como un rectángulo rotado
        car_points = [
            (-car_size/2, -car_size/4),
            (car_size/2, -car_size/4),
            (car_size/2, car_size/4),
            (-car_size/2, car_size/4)
        ]

        # Rotar puntos según orientación
        rotated_points = []
        for px, py in car_points:
            rot_x = px * np.cos(self.orientacion) - py * np.sin(self.orientacion)
            rot_y = px * np.sin(self.orientacion) + py * np.cos(self.orientacion)
            rotated_points.append((car_x + rot_x, car_y + rot_y))

        pygame.draw.polygon(canvas, (0, 0, 255), rotated_points)

        # Dibujar dirección del auto (línea roja)
        end_x = car_x + car_size * np.cos(self.orientacion)
        end_y = car_y + car_size * np.sin(self.orientacion)
        pygame.draw.line(canvas, (255, 0, 0), (car_x, car_y), (end_x, end_y), 3)

        # Dibujar bordes del área
        pygame.draw.rect(canvas, (0, 0, 0), pygame.Rect(0, 0, self.window_size, self.window_size), 3)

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
