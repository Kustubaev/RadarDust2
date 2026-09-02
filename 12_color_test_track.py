# -*- coding: utf-8 -*-
"""
12_color_test_track.py

Находит в каждом кадре объекты 5 игроков по их HSV диапазонам.
Передает координаты в класс Player для сглаживания и предсказания.
Рисует окружности по координатам из Player.

Вход:
    cf.INPUT_COLOR_TEST_FOLDER  — вычтенные кадры, чёрный фон
Выход:
    cf.OUTPUT_COLOR_TEST_FOLDER — те же кадры + окружности маркера
    color_analysis/color_test_log.csv — FILE,COLOR,AREA,BOMB,CX,CY,CLASS
"""

import os
import glob
import csv
import cv2
import numpy as np

import config as cf
from player import Player

# ==================== НАСТРОЙКИ ====================

LOG_FILE = "color_test_log.csv"

CIRCLE_RADIUS = 7  # Обводка игрока, px
CIRCLE_RADIUS_BOMB = 9  # Вторая (внешняя) окружность у игрока с бомбой, px

# Максимально допустимые площади для классов (берем из конфига)
AREA_LIMITS = {
    "PLAYER": cf.PLAYER_AREA["max"],
    "BOMB": cf.BOMB_AREA["max"]
}

# Диапазон пикселей бомбы, при котором объект считается бомбоносцем
BOMB_PX_MIN = cf.BOMB_PIXELS_COUNT["min"]


# ==================== ОБРАБОТКА ====================

def find_player_blob(hsv, p_lo, p_hi, area_max):
    """Находит крупнейший плотный блоб указанного цвета площадью <= area_max."""
    raw = cv2.inRange(hsv, p_lo, p_hi) > 0

    if not raw.any():
        return raw, 0

    # Склейка близко лежащих пикселей (убираем шум)
    r = (cf.AREA_MAX_DISTANCE + 2) // 2
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    dil = cv2.dilate(raw.view(np.uint8), kernel)
    n, labels = cv2.connectedComponents(dil, 8)

    # Честные площади блобов (считаем только по исходным пикселям)
    counts = np.bincount(labels[raw], minlength=n)

    fit = counts <= area_max  # 1) Кто вписался в потолок площади
    fit[0] = False  # 2) Фон (label 0) — не кандидат

    if not fit.any():  # 3) Есть блобы, но все переростки
        return raw, 0

    counts[~fit] = 0  # 4) Переростки выбывают
    best = int(np.argmax(counts))  # 5) Крупнейший из допущенных

    if counts[best] < cf.AREA_MIN:  # 6) Лучший кандидат — шум
        return raw, 0

    return raw & (labels == best), int(counts[best])


def get_weighted_center(hsv, mask):
    """Центр масс маски, вес пикселя = яркость V."""
    ys, xs = np.nonzero(mask)
    w = hsv[ys, xs, 2].astype(float)
    return (round(float(np.dot(xs, w) / w.sum()), 2),
            round(float(np.dot(ys, w) / w.sum()), 2))


def process_frame(hsv, trackers):
    """
    Ищет все 5 цветов на одном кадре.
    Если трекер уже инициализирован и недавно терял игрока — ищем только
    в области вокруг его прошлой позиции (ROI), иначе — по всему кадру.
    Возвращает (raw_detections, roi_by_color) — roi_by_color нужен только
    для отладочной отрисовки (cf.DRAW_SEARCH_ROI), для локального поиска.
    """
    raw_detections = {}
    roi_by_color = {}
    max_allowed_area = max(AREA_LIMITS["PLAYER"], AREA_LIMITS["BOMB"])
    frame_h, frame_w = hsv.shape[:2]

    for color_name, bnd in cf.PLAYER_COLORS.items():
        tracker = trackers[color_name]
        radius = tracker.get_search_radius()

        if radius is None:
            roi_hsv, offset_x, offset_y = hsv, 0, 0
        else:
            x0, y0, x1, y1 = get_roi_bounds(
                tracker.circle_ideal_x, tracker.circle_ideal_y, radius, frame_w, frame_h
            )
            roi_hsv, offset_x, offset_y = hsv[y0:y1, x0:x1], x0, y0
            roi_by_color[color_name] = (x0, y0, x1, y1)  # для отладочной отрисовки

        obj_mask, obj_size = find_player_blob(roi_hsv, bnd["player_lo"], bnd["player_hi"], max_allowed_area)

        if obj_size == 0:
            continue

        # Считаем пиксели бомбы внутри найденного блоба
        bomb_pixels = int(np.count_nonzero(cv2.inRange(roi_hsv, bnd["bomb_lo"], bnd["bomb_hi"]) & obj_mask))

        # Классификация
        if BOMB_PX_MIN <= bomb_pixels:
            cls = "BOMB"
            has_bomb = True
        else:
            cls = "PLAYER"
            has_bomb = False

        # Проверяем размер на соответствие конкретному классу
        if obj_size > max_allowed_area:
            continue

        # Считаем центр (в координатах ROI), сдвигаем обратно в координаты полного кадра
        cx_local, cy_local = get_weighted_center(roi_hsv, obj_mask)
        cx, cy = cx_local + offset_x, cy_local + offset_y

        raw_detections[color_name] = {
            "cx": cx,
            "cy": cy,
            "size": obj_size,
            "cls": cls,
            "has_bomb": has_bomb
        }

    return raw_detections, roi_by_color

def get_roi_bounds(cx, cy, radius, width, height):
    """Переводит (центр, радиус) в целочисленный bbox, обрезанный по границам кадра."""
    x0 = max(0, int(cx - radius))
    y0 = max(0, int(cy - radius))
    x1 = min(width, int(cx + radius) + 1)
    y1 = min(height, int(cy + radius) + 1)
    return x0, y0, x1, y1


# ==================== MAIN ====================

def main():
    paths = sorted(glob.glob(os.path.join(cf.INPUT_COLOR_TEST_FOLDER, "*.png")))

    if not paths:
        print(f"Входная папка пуста — проверь cf.INPUT_COLOR_TEST_FOLDER.")
        return

    os.makedirs(cf.OUTPUT_COLOR_TEST_FOLDER, exist_ok=True)
    os.makedirs(cf.ANALYSIS_COLOR_PLAYER, exist_ok=True)

    print(
        f"12_color_test_track: {len(paths)} кадров | Мин. площадь: {cf.AREA_MIN} px | Склейка: {cf.AREA_MAX_DISTANCE} px")
    print("-" * 80)

    # Создаем объекты Player для каждого цвета (id = индекс цвета)
    trackers = {color_name: Player(id=i) for i, color_name in enumerate(cf.PLAYER_COLORS.keys())}

    counts = {color: 0 for color in cf.PLAYER_COLORS.keys()}
    all_rows = []

    # trackers['BLUE'].kill()

    for path in paths:
        bgr = cv2.imread(path)
        if bgr is None:
            print(f"Ошибка чтения: {path}")
            continue

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # 1. Получаем сырые координаты с кадра
        raw_detections, roi_by_color = process_frame(hsv, trackers)

        print(f"\n--- Кадр: {os.path.basename(path)} ---")

        # 2. Обновляем трекеры и рисуем
        for color_name, bnd in cf.PLAYER_COLORS.items():
            det = raw_detections.get(color_name)
            tracker = trackers[color_name]

            if not tracker.is_alive:
                continue # мёртвого игрока не ищем на карте

            # Обновляем класс Player (передаем None, если нет обнаружения)
            if det:
                tracker.update(det["cx"], det["cy"], det["size"], det["has_bomb"])

                # Пишем в лог только реальные обнаружения
                counts[color_name] += 1
                all_rows.append(
                    [os.path.basename(path), color_name, det["size"], int(det["has_bomb"]), det["cx"], det["cy"],
                     det["cls"]])
            else:
                tracker.update(None, None, 0, False)

            # Вывод __str__ для каждого игрока
            print(tracker)

            # 3. Отрисовка на основе сглаженных координат из Player
            # Рисуем только если игрок был хоть раз инициализирован
            if tracker._is_initialized:
                # Координаты в Player уже хранятся в пикселях!
                px = int(tracker.circle_ideal_x)
                py = int(tracker.circle_ideal_y)

                # Проверка, что координаты в пределах изображения
                if 0 <= px < cf.CROP_WIDTH and 0 <= py < cf.CROP_HEIGHT:
                    c_round = (px, py)

                    cv2.circle(bgr, c_round, CIRCLE_RADIUS, bnd["bgr"], 1)

                    # Рисуем внешнее кольцо, если у игрока есть бомба (статус берется из объекта Player)
                    if tracker.has_bomb:
                        cv2.circle(bgr, c_round, CIRCLE_RADIUS_BOMB, bnd["bgr"], 1)

            # Отладочная отрисовка области поиска (ROI), если она использовалась в этом кадре
            if cf.DRAW_SEARCH_ROI and color_name in roi_by_color:
                x0, y0, x1, y1 = roi_by_color[color_name]
                cv2.rectangle(bgr, (x0, y0), (x1 - 1, y1 - 1), bnd["bgr"], 1)

        # Сохраняем кадр
        cv2.imwrite(os.path.join(cf.OUTPUT_COLOR_TEST_FOLDER, os.path.basename(path)),
                    bgr,
                    [cv2.IMWRITE_PNG_COMPRESSION, cf.PNG_COMPRESS_LEVEL])

    # ---------- Запись логов в CSV ----------
    csv_path = os.path.join(cf.ANALYSIS_COLOR_PLAYER, LOG_FILE)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["FILE", "COLOR", "AREA", "BOMB", "CX", "CY", "CLASS"])
        writer.writerows(all_rows)

    # ---------- Сводка в консоли ----------
    for c_name, cnt in counts.items():
        print(f"  {c_name:<7}: {cnt} маркеров")

    total_markers = sum(counts.values())
    print("-" * 80)
    print(
        f"  Всего маркеров поставлено: {total_markers} (игрок r={CIRCLE_RADIUS} | бомба r={CIRCLE_RADIUS}+{CIRCLE_RADIUS_BOMB})")
    print(f"  Лог сохранен в: {csv_path}")


if __name__ == "__main__":
    main()