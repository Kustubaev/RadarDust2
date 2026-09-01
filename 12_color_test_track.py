# -*- coding: utf-8 -*-
"""
12_color_test_track.py

Находит в каждом кадре объекты 5 игроков по их HSV диапазонам.
Классифицирует (игрок / игрок с бомбой), считает взвешенный центр и рисует окружности.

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

# ==================== НАСТРОЙКИ ====================

LOG_FOLDER = "color_analysis"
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


def process_frame(hsv, bgr):
    """Ищет все 5 цветов на одном кадре и рисует маркеры."""
    frame_log = []

    # Берем максимальный порог площади из двух классов, чтобы не отбросить бомбоносца заранее
    max_allowed_area = max(AREA_LIMITS["PLAYER"], AREA_LIMITS["BOMB"])

    for color_name, bnd in cf.PLAYER_COLORS.items():
        obj_mask, obj_size = find_player_blob(hsv, bnd["player_lo"], bnd["player_hi"], max_allowed_area)

        if obj_size == 0:
            continue

        # Считаем пиксели бомбы внутри найденного блоба
        bomb_pixels = int(np.count_nonzero(cv2.inRange(hsv, bnd["bomb_lo"], bnd["bomb_hi"]) & obj_mask))

        # Классификация: бомба только если пиксели в нужном диапазоне [min, max]
        if BOMB_PX_MIN <= bomb_pixels:
            cls = "BOMB"
        else:
            cls = "PLAYER"

        # Проверяем размер на соответствие конкретному классу
        if obj_size > max_allowed_area:
            continue

        # Считаем центр и рисуем
        cx, cy = get_weighted_center(hsv, obj_mask)

        c_round = (round(cx), round(cy))
        cv2.circle(bgr, c_round, CIRCLE_RADIUS, bnd["bgr"], 1)

        if cls == "BOMB":
            cv2.circle(bgr, c_round, CIRCLE_RADIUS_BOMB, bnd["bgr"], 1)

        frame_log.append((color_name, obj_size, bomb_pixels, cx, cy, cls))

    return frame_log


# ==================== MAIN ====================

def main():
    paths = sorted(glob.glob(os.path.join(cf.INPUT_COLOR_TEST_FOLDER, "*.png")))

    if not paths:
        print(f"Входная папка пуста — проверь cf.INPUT_COLOR_TEST_FOLDER.")
        return

    os.makedirs(cf.OUTPUT_COLOR_TEST_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER, exist_ok=True)

    print(
        f"12_color_test_track: {len(paths)} кадров | Мин. площадь: {cf.AREA_MIN} px | Склейка: {cf.AREA_MAX_DISTANCE} px")
    print("-" * 80)

    counts = {color: 0 for color in cf.PLAYER_COLORS.keys()}
    all_rows = []

    for path in paths:
        bgr = cv2.imread(path)
        if bgr is None:
            print(f"Ошибка чтения: {path}")
            continue

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # Обрабатываем кадр (функция сама нарисует кружочки и вернет логи)
        frame_results = process_frame(hsv, bgr)

        # Собираем статистику
        for color_name, size, bomb_px, cx, cy, cls in frame_results:
            counts[color_name] += 1
            all_rows.append([os.path.basename(path), color_name, size, bomb_px, cx, cy, cls])

        cv2.imwrite(os.path.join(cf.OUTPUT_COLOR_TEST_FOLDER, os.path.basename(path)),
                    bgr,
                    [cv2.IMWRITE_PNG_COMPRESSION, cf.PNG_COMPRESS_LEVEL])

    # ---------- Запись логов в CSV ----------
    csv_path = os.path.join(LOG_FOLDER, LOG_FILE)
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