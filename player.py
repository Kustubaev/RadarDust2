import math
from dataclasses import dataclass
import config as cf


@dataclass
class Player:
    """Класс состояния игрока на миникарте с предсказанием и сглаживанием"""
    id: int
    map_w: float = cf.CROP_WIDTH
    map_h: float = cf.CROP_HEIGHT

    # Сглаженные (идеальные) центры (в пикселях)
    circle_ideal_x: float = 0.0
    circle_ideal_y: float = 0.0
    # Предсказанные координаты на следующий кадр (в пикселях)
    circle_next_x: float = 0.0
    circle_next_y: float = 0.0
    # Кинематика игрока (в пикселях за кадр)
    circle_speed_x: float = 0.0
    circle_speed_y: float = 0.0
    circle_speed_total: float = 0.0  # Скорость

    circle_area: int = 0  # Текущая площадь круга в пикселях
    circle_counter: int = 0  # Счетчик кадров если >0, то удачные кадры, если <0, то неудачные 0 это переход (сбрасываем)

    # Последняя найденная точка конца стрелки (в пикселях)
    arrow_ideal_x: float = 0.0
    arrow_ideal_y: float = 0.0

    angle: float = 0.0  # Угол поворота стрелки (сглаженный, градусы)
    angle_speed: float = 0.0  # Угловая скорость (град/кадр), для справки/будущего предсказания
    arrow_counter: int = 0  # Тот же смысл, что circle_counter, но отдельно для стрелки (она теряется независимо от круга)

    has_bomb: bool = False  # Есть ли у игрока бомба
    is_alive: bool = True  # Жив ли игрок (False = убит/не должен искаться на карте)

    _is_initialized: bool = False  # Круг хоть раз найден и инициализирован
    _arrow_is_initialized: bool = False  # Стрелка хоть раз найдена и инициализирована

    def update(self,
               c_raw_x: float = None,
               c_raw_y: float = None,
               area: int = 0,
               has_bomb: bool = False,
               ):

        if c_raw_x is None or c_raw_y is None:
            self.circle_area = 0
            self.has_bomb = False

            # Двигаем по инерции (в пикселях)
            self.circle_ideal_x += self.circle_speed_x
            self.circle_ideal_y += self.circle_speed_y

            # ОГРАНИЧЕНИЕ: Не даем координатам улететь за пределы карты (0..map_w/h)
            self.circle_ideal_x = max(0.0, min(self.map_w, self.circle_ideal_x))
            self.circle_ideal_y = max(0.0, min(self.map_h, self.circle_ideal_y))

            if self.circle_counter > 0:
                self.circle_counter = 0
            self.circle_counter -= 1  # Считаем кадры, сколько игрока нет на радаре
            return

        self.circle_area = area  # площадь
        self.has_bomb = has_bomb  # есть ли бомба

        if not self._is_initialized and self.circle_area >= cf.PLAYER_AREA["min"]:
            self._is_initialized = True
        else:
            self.circle_speed_x = c_raw_x - self.circle_ideal_x
            self.circle_speed_y = c_raw_y - self.circle_ideal_y
            self.circle_speed_total = math.hypot(self.circle_speed_x, self.circle_speed_y)  # Дистанция по Пифагору

            self.circle_next_x = c_raw_x + self.circle_speed_x
            self.circle_next_y = c_raw_y + self.circle_speed_y

        self.circle_ideal_x = c_raw_x
        self.circle_ideal_y = c_raw_y

        if self.circle_counter < 0:
            self.circle_counter = 0
        self.circle_counter += 1

    @staticmethod
    def _normalize_angle(angle):
        """Приводит угол к диапазону (-180, 180], чтобы разница 350° -> 10° считалась как +20°, а не -340°."""
        return (angle + 180) % 360 - 180

    def update_arrow(self, a_raw_x: float = None, a_raw_y: float = None):
        """
        Обновляет сглаженный угол поворота на основе сырых координат конца стрелки.
        Вызывать ПОСЛЕ update() круга в этом же кадре — угол считается
        от актуального (уже обновлённого) circle_ideal_x/y.

        Если стрелка не найдена — угол ЗАМОРАЖИВАЕТСЯ (не экстраполируется),
        а допустимый шаг поворота на следующих кадрах растёт, т.к. игрок мог
        успеть повернуться сильнее, пока стрелку не видно.
        """
        if a_raw_x is None or a_raw_y is None:
            if self.arrow_counter > 0:
                self.arrow_counter = 0
            self.arrow_counter -= 1
            return

        self.arrow_ideal_x = a_raw_x
        self.arrow_ideal_y = a_raw_y

        raw_angle = math.degrees(
            math.atan2(a_raw_y - self.circle_ideal_y, a_raw_x - self.circle_ideal_x)
        )

        if not self._arrow_is_initialized:
            self.angle = raw_angle
            self._arrow_is_initialized = True
        else:
            missed_frames = -self.arrow_counter if self.arrow_counter < 0 else 0
            max_step = cf.ARROW_MAX_ANGLE_STEP * (1 + missed_frames)  # чем дольше не видели стрелку, тем больше допуск

            diff = self._normalize_angle(raw_angle - self.angle)
            diff = max(-max_step, min(max_step, diff))  # ограничиваем скорость поворота

            self.angle_speed = diff
            self.angle = self._normalize_angle(self.angle + diff)

        if self.arrow_counter < 0:
            self.arrow_counter = 0
        self.arrow_counter += 1

    def get_percent_coords(self):
        """Возвращает координаты в процентах от размера радара"""
        x_pct = (self.circle_ideal_x / self.map_w) * 100.0 if self.map_w > 0 else 0.0
        y_pct = (self.circle_ideal_y / self.map_h) * 100.0 if self.map_h > 0 else 0.0
        return round(x_pct, 3), round(y_pct, 3)

    def get_search_radius(self):
        """Возвращает радиус поиска (px) вокруг текущего circle_ideal_x/y, либо None, если нужно искать по всей карте (игрок ещё не инициализирован, мёртв, либо потерян слишком много кадров подряд)."""
        if not self._is_initialized or not self.is_alive:
            return None

        failed_frames = -self.circle_counter if self.circle_counter < 0 else 0
        if failed_frames >= cf.MAX_LOST_FRAMES_BEFORE_FULL_SEARCH:
            return None

        return cf.BASE_SEARCH_RADIUS + failed_frames * math.ceil(cf.SPEED_MAX_ONE_MS * cf.TIME_MS_ONE_PICTURE)

    def kill(self):
        """Помечает игрока мёртвым. Останавливаем поиск, обнуляем сиюминутные данные о позиции детекта."""
        self.init()
        self.is_alive = False

    def revive(self):
        """Оживляет игрока (новый раунд — новая точка спавна). Сбрасываем инициализацию, чтобы следующий поиск шёл по всей карте, а не в радиусе вокруг старых (уже неактуальных) координат."""
        self.init()
        self.is_alive = True

    def init(self):
        self.circle_ideal_x = self.circle_ideal_y = 0.0
        self.circle_next_x = self.circle_next_y = 0.0
        self.circle_speed_x = self.circle_speed_y = 0.0
        self.circle_speed_total = 0.0
        self.circle_counter = 0
        self.circle_area = 0
        self.has_bomb = False
        self._is_initialized = False

        self.arrow_ideal_x = self.arrow_ideal_y = 0.0
        self.angle = 0.0
        self.angle_speed = 0.0
        self.arrow_counter = 0
        self._arrow_is_initialized = False

    def __str__(self):
        """Красивый вывод в одну строку для консоли"""
        return (f"ID: {self.id} | SmoothX: {self.circle_ideal_x:6.3f}px | SmoothY: {self.circle_ideal_y:6.3f}px | "
                f"Speed_x: {self.circle_speed_x:6.3f}px | Speed_y: {self.circle_speed_y:6.3f}px | Speed_all: {self.circle_speed_total:6.3f}px | "
                f"Area: {self.circle_area}px | PredX: {self.circle_next_x:6.3f}px | PredY: {self.circle_next_y:6.3f}px | "
                f"Angle: {self.angle:6.1f}° | Counter: {self.circle_counter}")