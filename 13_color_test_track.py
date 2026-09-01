# -*- coding: utf-8 -*-
"""
12_color_test_track.py

Находит в каждом кадре объекты 5 игроков по их HSV диапазонам.
Сглаживает координаты с помощью Фильтра Калмана, рисует окружности и хвосты (трейлы).

Вход:
    cf.INPUT_COLOR_TEST_FOLDER  — вычтенные кадры, чёрный фон
Выход:
    cf.OUTPUT_COLOR_TEST_FOLDER — те же кадры + окружности маркера + трейлы
    color_analysis/color_test_log.csv — FILE,COLOR,AREA,BOMB,CX,CY,CLASS
"""

import os
import glob
import csv
import cv2
import numpy as np

import config as cf
from player_kalman import Player

# ==================== НАСТРОЙКИ ====================

LOG_FOLDER = "color_analysis"
LOG_FILE = "color_test_log.csv"

CIRCLE_RADIUS = 7  # Обводка игрока, px
CIRCLE_RADIUS_BOMB = 9  # Внешняя окружность у игрока с бомбой, px
MAX_MISSED_FRAMES = 15  # Сколько кадров игрока может не быть видно, прежде чем мы перестанем рисовать его инерционный маркер

AREA_LIMITS = {
    "PLAYER": cf.PLAYER_AREA["max"],
    "BOMB": cf.BOMB_AREA["max"]
}
BOMB_PX_MIN = cf.BOMB_PIXELS_COUNT["min"]
BOMB_PX_MAX = cf.BOMB_PIXELS_COUNT["max"]


# ==================== ОБРАБОТКА ====================

def find_player_blob(hsv, p_lo, p_hi, area_max):
    """Находит крупнейший плотный блоб указанного цвета площадью <= area_max."""
    raw = cv2.inRange(hsv, p_lo, p_hi) > 0
    if not raw.any():
        return raw, 0

    r = (cf.AREA_MAX_DISTANCE + 2) // 2
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    dil = cv2.dilate(raw.view(np.uint8), kernel)
    n, labels = cv2.connectedComponents(dil, 8)

    counts = np.bincount(labels[raw], minlength=n)
    fit = counts <= area_max
    fit[0] = False

    if not fit.any():
        return raw, 0

    counts[~fit] = 0
    best = int(np.argmax(counts))

    if counts[best] < cf.AREA_MIN:
        return raw, 0

    return raw & (labels == best), int(counts[best])


def get_weighted_center(hsv, mask):
    """Центр масс маски, вес пикселя = яркость V."""
    ys, xs = np.nonzero(mask)
    w = hsv[ys, xs, 2].astype(float)
    return (round(float(np.dot(xs, w) / w.sum()), 2),
            round(float(np.dot(ys, w) / w.sum()), 2))


def process_frame(hsv, bgr):
    """Ищет все 5 цветов на одном кадре. Возвращает словарь с найденными данными."""
    raw_detections = {}
    max_allowed_area = max(AREA_LIMITS["PLAYER"], AREA_LIMITS["BOMB"])

    for color_name, bnd in cf.PLAYER_COLORS.items():
        obj_mask, obj_size = find_player_blob(hsv, bnd["player_lo"], bnd["player_hi"], max_allowed_area)

        if obj_size == 0:
            continue

        bomb_pixels = int(np.count_nonzero(cv2.inRange(hsv, bnd["bomb_lo"], bnd["bomb_hi"]) & obj_mask))

        if BOMB_PX_MIN <= bomb_pixels <= BOMB_PX_MAX:
            cls = "BOMB"
        else:
            cls = "PLAYER"

        if obj_size > AREA_LIMITS[cls]:
            continue

        cx, cy = get_weighted_center(hsv, obj_mask)

        raw_detections[color_name] = {
            "size": obj_size,
            "bomb_px": bomb_pixels,
            "cx": cx,
            "cy": cy,
            "cls": cls
        }

    return raw_detections


# ==================== MAIN ====================

def main():
    paths = sorted(glob.glob(os.path.join(cf.INPUT_COLOR_TEST_FOLDER, "*.png")))

    if not paths:
        print(f"Входная папка пуста — проверь cf.INPUT_COLOR_TEST_FOLDER.")
        return

    os.makedirs(cf.OUTPUT_COLOR_TEST_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER, exist_ok=True)

    # Создаем объекты трекеров для каждого цвета
    trackers = {color: Player(color) for color in cf.PLAYER_COLORS.keys()}

    print(
        f"12_color_test_track: {len(paths)} кадров | Мин. площадь: {cf.AREA_MIN} px | Склейка: {cf.AREA_MAX_DISTANCE} px")
    print("-" * 80)

    all_rows = []

    for path in paths:
        bgr = cv2.imread(path)
        if bgr is None:
            print(f"Ошибка чтения: {path}")
            continue

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # 1. Получаем сырые данные с кадра
        raw_detections = process_frame(hsv, bgr)

        # 2. Обновляем фильтры Калмана для каждого игрока
        for color_name, tracker in trackers.items():
            det = raw_detections.get(color_name)

            # Если игрок найден — берем его координаты, иначе None (для предсказания)
            raw_cx = det["cx"] if det else None
            raw_cy = det["cy"] if det else None

            # Обновляем фильтр (он вернет сглаженные координаты)
            smooth_cx, smooth_cy = tracker.update(raw_cx, raw_cy)

            # Если игрок пропал слишком давно — не рисуем его вообще
            if tracker.missed_frames > MAX_MISSED_FRAMES:
                continue

            bgr_color = cf.PLAYER_COLORS[color_name]["bgr"]
            c_round = (round(smooth_cx), round(smooth_cy))

            # Рисуем хвост (трейл)
            if len(tracker.history) > 1:
                points = np.array(tracker.history, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(bgr, [points], False, bgr_color, 1, cv2.LINE_AA)

            # Рисуем сам маркер
            cv2.circle(bgr, c_round, CIRCLE_RADIUS, bgr_color, 1)

            # Если игрок был реально обнаружен в этом кадре (не предсказание) и он с бомбой
            if det and det["cls"] == "BOMB":
                cv2.circle(bgr, c_round, CIRCLE_RADIUS_BOMB, bgr_color, 1)

            # Логируем только если это реальное обнаружение (а не инерция)
            if det:
                all_rows.append([
                    os.path.basename(path), color_name, det["size"], det["bomb_px"],
                    smooth_cx, smooth_cy, det["cls"]
                ])

        # Сохраняем кадр
        cv2.imwrite(os.path.join(cf.OUTPUT_COLOR_TEST_FOLDER, os.path.basename(path)),
                    bgr,
                    [cv2.IMWRITE_PNG_COMPRESSION, cf.PNG_COMPRESS_LEVEL])

    # ---------- Запись логов в CSV ----------
    csv_path = os.path.join(LOG_FOLDER, LOG_FILE)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["FILE", "COLOR", "AREA", "BOMB", "CX", "CY", "CLASS"])
        writer.writerows(all_rows)

    print("-" * 80)
    print(f"  Готово! Лог сохранен в: {csv_path}")


if __name__ == "__main__":
    main()