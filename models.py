import math
from dataclasses import dataclass
import config


@dataclass
class Player:
    """Класс состояния игрока на миникарте с предсказанием и сглаживанием"""
    id: int
    map_w: float = 288.0
    map_h: float = 288.0

    # Сырые центры с детектора (в %)
    circle_raw_x: float = 0.0
    circle_raw_y: float = 0.0
    arrow_raw_x: float = 0.0
    arrow_raw_y: float = 0.0

    # Сглаженные (идеальные) центры (в %)
    circle_smoothed_x: float = 0.0
    circle_smoothed_y: float = 0.0
    arrow_smoothed_x: float = 0.0
    arrow_smoothed_y: float = 0.0

    # Кинематика круга (игрока)
    circle_vx: float = 0.0
    circle_vy: float = 0.0
    circle_ax: float = 0.0
    circle_ay: float = 0.0
    circle_v_total: float = 0.0 # Скорость 
    circle_a_total: float = 0.0 # Ускорение

    # Кинематика стрелки
    arrow_vx: float = 0.0
    arrow_vy: float = 0.0
    arrow_ax: float = 0.0
    arrow_ay: float = 0.0

    # Угол поворота (сглаженный)
    angle: float = 0.0

    # Предсказанные координаты на следующий кадр (в %)
    circle_next_x: float = -1.0
    circle_next_y: float = -1.0
    arrow_next_x: float = -1.0
    arrow_next_y: float = -1.0

    # Предсказанные координаты с прошлого кадра (для текущего)
    circle_prev_x: float = -1.0
    circle_prev_y: float = -1.0
    arrow_prev_x: float = -1.0
    arrow_prev_y: float = -1.0

    # Коэффициенты доверия к скрину
    K_circle: float = 1.0  # Для круга (на основе площади)
    K_arrow: float = 1.0  # Для стрелки (на основе стабильности)
    circle_area: float = 0.0  # Текущая площадь круга в пикселях

    circle_hits: int = 0  # Счетчик стабильных кадров круга
    circle_instability: int = 0  # Счетчик не стабильных кадров круга
    arrow_hits: int = 0 # Счетчик стабильных кадров стрелки
    arrow_instability: int = 0 # Счетчик не стабильных кадров стрелки

    # Внутренние переменные для сглаживания (предыдущие значения)
    _circle_prev_smoothed_x: float = 0.0
    _circle_prev_smoothed_y: float = 0.0
    _circle_prev_vx: float = 0.0
    _circle_prev_vy: float = 0.0

    _arrow_prev_smoothed_x: float = 0.0
    _arrow_prev_smoothed_y: float = 0.0
    _arrow_prev_vx: float = 0.0
    _arrow_prev_vy: float = 0.0

    _is_initialized: bool = False

    def update(self,
               raw_circle_x: float,
               raw_circle_y: float,
               area: int,
               raw_arrow_x: float = -1.0,
               raw_arrow_y: float = -1.0):
        """Обновляет состояние, рассчитывает K_circle, сглаживает и предсказывает"""

        # 1. Перевод сырых пиксельных координат круга в проценты
        new_circle_x = (raw_circle_x / self.map_w) * 100.0
        new_circle_y = (raw_circle_y / self.map_h) * 100.0
        self.circle_area = float(area)  # Запоминаем площадь для логов

        if not self._is_initialized:
            # Первый кадр — просто запоминаем позиции без физики
            self.circle_smoothed_x = new_circle_x
            self.circle_smoothed_y = new_circle_y

            # Если на первом кадре нашли стрелку, запоминаем её
            if raw_arrow_x >= 0 and raw_arrow_y >= 0:
                self.arrow_smoothed_x = (raw_arrow_x / self.map_w) * 100.0
                self.arrow_smoothed_y = (raw_arrow_y / self.map_h) * 100.0
                self.angle = math.degrees(math.atan2(self.arrow_smoothed_y - self.circle_smoothed_y, self.arrow_smoothed_x - self.circle_smoothed_x))

            self._is_initialized = True
        else:
            
            # 2. Gating: Проверка на телепортацию КРУГА
            dist_p = math.hypot(new_circle_x - self.circle_smoothed_x, new_circle_y - self.circle_smoothed_y) # Дистанция по Пифагору
            area_ratio = min(1.0, self.circle_area / config.BASE_PLAYER_AREA)  # Отношение площади к идеальной (0..1)

            if dist_p > config.MAX_JUMP_DIST:  # Если прыжок больше лимита
                self.circle_hits = 0 # Обнуляем число стабильных кадров
                self.circle_instability += 1 # Увеличиваем счетчик не стабильных кадров
                if(self.circle_instability >= 3 and area_ratio >= 0.7):
                    self.circle_instability = 0  # Обнуляем число не стабильных кадров
                    K_circle = 1 # Даём возможность реабилитироваться
                else:
                    K_circle = 0.0  # Полностью отвергаем скрин, верим предсказанию
                print(f"[GATE] Circle {self.id} jumped! Dist: {dist_p:.3f}%")  # Логируем
            else: # 3. Расчёт коэффициента доверия (K_circle) для КРУГА на основе площади
                self.circle_instability = 0 # Обнуляем число не стабильных кадров
                self.circle_hits += 1 # Увеличиваем счетчик стабильных кадров
                if(self.circle_hits >= 5):
                    self.circle_hits = 0 # Обнуляем число стабильных кадров
                    K_circle = 1 # Центрируем
                elif (area_ratio >= 0.7):
                    K_circle = area_ratio ** 0.33 # Увеличиваем долю влияния скрина
                else:
                    K_circle = area_ratio ** 2 # Уменьшаем долю влияния скрина

            
            self.K_circle = K_circle  # Сохраняем K_circle для логов
            self.circle_smoothed_x = new_circle_x * K_circle + self.circle_prev_x * (1.0 - K_circle)  # Смешиваем скрин и предсказание
            self.circle_smoothed_y = new_circle_y * K_circle + self.circle_prev_y * (1.0 - K_circle)  # Смешиваем скрин и предсказание

            # 4. Обработка СТРЕЛКИ
            if raw_arrow_x >= 0 and raw_arrow_y >= 0:  # Если детектор нашел стрелку в радиусе
                new_arrow_x = (raw_arrow_x / self.map_w) * 100.0  # Перевод в %
                new_arrow_y = (raw_arrow_y / self.map_h) * 100.0  # Перевод в %

                # Дистанция от предсказания стрелки до найденной на скрине
                dist_a = math.hypot(new_arrow_x - self.arrow_smoothed_x, new_arrow_y - self.arrow_smoothed_y) # Дистанция по Пифагору

                if dist_a <= config.MAX_ARROW_JUMP:  # Если стрелка не сделала огромный прыжок
                    self.arrow_instability = 0  # Сбрасываем счетчик нестабильности
                    self.arrow_hits += 1  # Увеличиваем счетчик стабильных кадров

                    if self.arrow_hits >= 5:  # Если 5 кадра подряд стрелка на месте
                        self.arrow_hits = 0 # Сбрасываем счётчик стабильности
                        self.K_arrow = 1.0  # На 100% верим скрину
                    else:
                        self.K_arrow = 0.90  # Иначе на 90% верим скрину, на 10% предсказанию
                else:
                    self.arrow_hits = 0  # Сбрасываем счетчик стабильности
                    self.arrow_instability += 1 # Увеличиваем счетчик нестабильных кадров
                    
                    if self.arrow_instability >= 5: # НЕПРОПИСАННАЯ КОНСТАНТА
                        self.arrow_instability = 0 # Сбрасываем счетчик нестабильности
                        self.K_arrow = 1.0 # Даём возможность реабилитироваться
                    else:
                        self.K_arrow = 0.0  # На 100% верим предсказанию

                    # Если стрелка прыгнула слишком сильно
                    print(f"[GATE] Arrow {self.id} jumped! Dist: {dist_a:.3f}%")  # Логируем

                # Смешиваем скрин и предсказание для стрелки
                self.arrow_smoothed_x = new_arrow_x * self.K_arrow + self.arrow_prev_x * (1.0 - self.K_arrow)
                self.arrow_smoothed_y = new_arrow_y * self.K_arrow + self.arrow_prev_y * (1.0 - self.K_arrow)
            else:
                # Если стрелка ПОТЕРЯНА (вовсе не найдена в радиусе)
                self.arrow_hits = 0  # Сбрасываем счетчик стабильности
                self.arrow_instability = 0  # Сбрасываем счетчик нестабильности
                self.K_arrow = 0.0  # На 100% верим предсказанию
                # Берем координаты строго из предсказания прошлого кадра
                self.arrow_smoothed_x = self.arrow_prev_x
                self.arrow_smoothed_y = self.arrow_prev_y
                print(f"[GATE] Arrow {self.id} lost! Using prediction.")  # Логируем

            # 5. Сглаживание скорости и расчёт ускорения для КРУГА (EMA - экспоненциальное скользящее среднее)
            K_circle_smoothed = 0.7 # Слабое сглаживание
            raw_vx = self.circle_smoothed_x - self._circle_prev_smoothed_x  # Сырая скорость
            raw_vy = self.circle_smoothed_y - self._circle_prev_smoothed_y
            self.circle_vx = (K_circle_smoothed * raw_vx) + ((1-K_circle_smoothed) * self._circle_prev_vx)  # Сглаженная скорость
            self.circle_vy = (K_circle_smoothed * raw_vy) + ((1-K_circle_smoothed) * self._circle_prev_vy)
            self.circle_ax = self.circle_vx - self._circle_prev_vx  # Ускорение (разница скоростей)
            self.circle_ay = self.circle_vy - self._circle_prev_vy
            self.circle_v_total = math.hypot(self.circle_vx, self.circle_vy)  # Общая скорость по диагонали
            self.circle_a_total = math.hypot(self.circle_ax, self.circle_ay)  # Общее ускорение

            # 5.1. Сглаживание скорости и расчёт ускорения для СТРЕЛКИ (с более сильным демпфированием 0.3/0.7)
            K_arrow_smoothed = 0.7 # Слабое сглаживание
            raw_avx = self.arrow_smoothed_x - self._arrow_prev_smoothed_x
            raw_avy = self.arrow_smoothed_y - self._arrow_prev_smoothed_y
            self.arrow_vx = (K_arrow_smoothed * raw_avx) + ((1-K_arrow_smoothed) * self._arrow_prev_vx)
            self.arrow_vy = (K_arrow_smoothed * raw_avy) + ((1-K_arrow_smoothed) * self._arrow_prev_vy)
            self.arrow_ax = self.arrow_vx - self._arrow_prev_vx
            self.arrow_ay = self.arrow_vy - self._arrow_prev_vy

            # 6. Angle Limiter (Ограничение скорости поворота)
            # Вычисляем угол от сглаженного круга к сглаженной стрелке
            raw_angle = math.degrees(math.atan2(self.arrow_smoothed_y - self.circle_smoothed_y, self.arrow_smoothed_x - self.circle_smoothed_x))
            diff = (raw_angle - self.angle + 180) % 360 - 180  # Вычисляем разницу, учитывая переход через 0/360
            if abs(diff) > config.MAX_ANGLE_DELTA:  # Если поворот за кадр превышает лимит (напр. 20 градусов)
                print(f"[GATE] Angle {self.id} spiked! Old: {self.angle:.2f}° | Raw: {raw_angle:.2f}° | Delta: {abs(diff):.2f}°")
                self.angle += math.copysign(config.MAX_ANGLE_DELTA, diff)  # Поворачиваем ровно на лимит в нужную сторону
            else:
                self.angle = raw_angle  # Если повернулся нормально, берем новый угол

        # 7. Предсказание следующей позиции (Физика: X + V*t + 0.5*A*t^2)
        # Для круга используем скорость и ускорение
        self.circle_next_x = max(0.0, min(100.0, self.circle_smoothed_x + self.circle_vx + 0.5 * self.circle_ax))
        self.circle_next_y = max(0.0, min(100.0, self.circle_smoothed_y + self.circle_vy + 0.5 * self.circle_ay))
        # Для стрелки используем только скорость (без ускорения, чтобы она не дрейфовала)
        self.arrow_next_x = max(0.0, min(100.0, self.arrow_smoothed_x + self.arrow_vx))
        self.arrow_next_y = max(0.0, min(100.0, self.arrow_smoothed_y + self.arrow_vy))

        # 8. Обновляем предыдущие значения для следующего кадра (КРУГ)
        self._circle_prev_smoothed_x = self.circle_smoothed_x
        self._circle_prev_smoothed_y = self.circle_smoothed_y
        self._circle_prev_vx = self.circle_vx
        self._circle_prev_vy = self.circle_vy
        self.circle_prev_x = self.circle_next_x
        self.circle_prev_y = self.circle_next_y

        # 8.1. Обновляем предыдущие значения для следующего кадра (СТРЕЛКА)
        self._arrow_prev_smoothed_x = self.arrow_smoothed_x
        self._arrow_prev_smoothed_y = self.arrow_smoothed_y
        self._arrow_prev_vx = self.arrow_vx
        self._arrow_prev_vy = self.arrow_vy
        self.arrow_prev_x = self.arrow_next_x
        self.arrow_prev_y = self.arrow_next_y

        # 9. Сохраняем сырые данные для отладки (в %)
        self.circle_raw_x = new_circle_x
        self.circle_raw_y = new_circle_y
        if raw_arrow_x >= 0 and raw_arrow_y >= 0:
            self.arrow_raw_x = (raw_arrow_x / self.map_w) * 100.0
            self.arrow_raw_y = (raw_arrow_y / self.map_h) * 100.0

    def __str__(self):
        """Красивый вывод в одну строку для консоли"""
        return (f"ID: {self.id} | SmoothX: {self.circle_smoothed_x:6.3f}% | SmoothY: {self.circle_smoothed_y:6.3f}% | "
                f"Angle: {self.angle:7.3f}° | Area: {int(self.circle_area)}px (K_circle={self.K_circle:.2f}) | (K_circle={self.K_arrow:.2f}) |"
                f"K_Arr: {self.K_arrow:.2f} | V: {self.circle_v_total:6.3f}% | A: {self.circle_a_total:6.3f}% | "
                f"PredX: {self.circle_next_x:6.3f}% | PredY: {self.circle_next_y:6.3f}%")