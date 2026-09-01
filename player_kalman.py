# -*- coding: utf-8 -*-
"""
player_kalman.py

Класс Player для сглаживания и предсказания координат игрока на радаре
с использованием фильтра Калмана (cv2.KalmanFilter).
"""

import cv2
import numpy as np


class Player:
    def __init__(self, color_name):
        self.color_name = color_name

        # 4 параметра состояния: [x, y, v_x, v_y]
        # 2 параметра измерения: [x, y]
        self.kf = cv2.KalmanFilter(4, 2)

        # Матрица перехода (динамика): x_new = x + v_x * dt (dt=1)
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        # Матрица измерений (мы видим только x и y)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)

        # Ковариация процесса (шум самой модели движения)
        # Чем меньше значение, тем больше фильтр доверяет предсказанию физики
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2

        # Ковариация измерений (шум камеры/алгоритма)
        # Чем меньше значение, тем сильнее фильтр прижимается к сырой координате из кадра
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1

        # Начальная ошибка (ставим высокую, т.к. мы ничего не знаем в начале)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 1.0

        self.history = []  # Траектория для отрисовки
        self.missed_frames = 0  # Счетчик потерянных кадров

    def update(self, measured_cx=None, measured_cy=None):
        """
        Обновляет состояние фильтра.
        Если координаты переданы — корректирует фильтр.
        Если переданы None — делает чистое предсказание (движение по инерции).
        """
        if measured_cx is not None and measured_cy is not None:
            # Игрока видим: делаем предсказание, затем корректировку
            self.kf.predict()
            measurement = np.array([[np.float32(measured_cx)], [np.float32(measured_cy)]], dtype=np.float32)
            estimate = self.kf.correct(measurement)
            self.missed_frames = 0
        else:
            # Игрока не видим: делаем только предсказание (ехали по инерции)
            estimate = self.kf.predict()
            self.missed_frames += 1

        # estimate в OpenCV возвращает матрицу-столбец (4, 1).
        # Поэтому берем элементы по двум индексам [строка, столбец].
        smooth_cx = float(estimate[0, 0])
        smooth_cy = float(estimate[1, 0])

        # Добавляем точку в историю (для отрисовки хвоста)
        self.history.append((smooth_cx, smooth_cy))
        # Ограничиваем длину хвоста (например, 1 секунда = 30 кадров)
        if len(self.history) > 30:
            self.history.pop(0)

        return smooth_cx, smooth_cy