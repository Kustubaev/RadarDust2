# -*- coding: utf-8 -*-
"""
12_color_test_track.py

Находит в каждом кадре объект игрока по PURPLE (крупнейший плотный блоб
без шума), классифицирует его по BOMB (игрок / игрок с бомбой), считает
взвешенный центр и рисует окружности-маркеры.

Вход:
    cf.INPUT_COLOR_TEST_FOLDER  — вычтенные кадры, чёрный фон

Выход:
    cf.OUTPUT_COLOR_TEST_FOLDER — те же кадры + окружности маркера
    color_analysis/color_test_log.csv — FILE,AREA,BOMB,CX,CY,CLASS
"""

import os
import glob

import cv2
import numpy as np

import config as cf

# ==================== НАСТРОЙКИ ====================

LOG_FILE = "color_test_log.csv"

# Минимальное количество пикселей бомбы в объекте -> игрок с бомбой
BOMB_PIXELS_MIN = int(cf.BOMB_PIXELS_COUNT["min"])

CIRCLE_RADIUS = 7  # Обводка игрока, px
CIRCLE_RADIUS_BOMB = 9  # Вторая (внешняя) окружность у игрока с бомбой, px
ACCENT_COLOR_BGR = cf.PLAYER_COLORS["PURPLE"]["bgr"]  # Цвет акцента для PURPLE



# ==================== ОБЪЕКТ ====================

def player_object(hsv, player_bounds, area_max):
    """Крупнейший блоб игрока площадью <= area_max."""
    raw = cv2.inRange(hsv, player_bounds[0], player_bounds[1]) > 0

    if not raw.any():
        return raw, 0

    r = (cf.AREA_MAX_DISTANCE + 2) // 2
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    dil = cv2.dilate(raw.view(np.uint8), kernel)
    n, labels = cv2.connectedComponents(dil, 8)

    counts = np.bincount(labels[raw], minlength=n)  # честные площади блобов

    fit = counts <= area_max  # 1) кто вписался в потолок
    fit[0] = False  # 2) фон — не кандидат

    if not fit.any():  # 3) есть блобы, но все переростки
        return raw, 0

    counts[~fit] = 0  # 4) переростки выбывают
    best = int(np.argmax(counts))  # 5) крупнейший ИЗ ДОПУЩЕННЫХ

    if counts[best] < cf.AREA_MIN:  # 6) лучший кандидат — шум
        return raw, 0

    return raw & (labels == best), int(counts[best])


def weighted_center(hsv, mask):
    """Центр масс маски, вес пикселя = яркость V -> (cx, cy), 2 знака."""
    ys, xs = np.nonzero(mask)
    w = hsv[ys, xs, 2].astype(float)  # Яркая сердцевина тянет центр

    return (round(float(np.dot(xs, w) / w.sum()), 2),
            round(float(np.dot(ys, w) / w.sum()), 2))


# ==================== МАРКЕР ====================

def draw_marker(canvas, center, cls):
    """Окружности вокруг центра: игрок — одна r=7, с бомбой — r=7 и r=9."""
    c = (round(center[0]), round(center[1]))

    cv2.circle(canvas, c, CIRCLE_RADIUS, ACCENT_COLOR_BGR, 1)

    if cls == "BOMB":  # Внешнее кольцо у бомбоносца
        cv2.circle(canvas, c, CIRCLE_RADIUS_BOMB, ACCENT_COLOR_BGR, 1)


# ==================== MAIN ====================

def main():
    speed_max = (0.0, 0.0)
    speed = (0.0, 0.0)
    center_old = (0.0, 0.0)
    counter = 0

    paths = sorted(glob.glob(os.path.join(cf.INPUT_COLOR_TEST_FOLDER, "*.png")))

    if not paths:
        print("Входная папка пуста — проверь cf.INPUT_COLOR_TEST_FOLDER.")
        return

    os.makedirs(cf.OUTPUT_COLOR_TEST_FOLDER, exist_ok=True)
    os.makedirs(cf.ANALYSIS_COLOR_PLAYER, exist_ok=True)

    # Границы цветов берём напрямую из numpy-массивов конфига
    player_bounds = (cf.PLAYER_COLORS["PURPLE"]["player_lo"], cf.PLAYER_COLORS["PURPLE"]["player_hi"])
    bomb_bounds = (cf.PLAYER_COLORS["PURPLE"]["bomb_lo"], cf.PLAYER_COLORS["PURPLE"]["bomb_hi"])

    # Используем BOMB_AREA для макс. площади при поиске (чтобы гарантированно захватить и игрока с бомбой),
    # а для финальной проверки используем соответствующие классу границы.
    area_max_search = int(cf.BOMB_AREA["max"])
    area_max = {
        "BOMB": int(cf.BOMB_AREA["max"]),
        "PLAYER": int(cf.PLAYER_AREA["max"])
    }

    print(
        f"12_color_test_track: {len(paths)} кадров | блоб >= {cf.AREA_MIN} px | склейка <= {cf.AREA_MAX_DISTANCE} px | BOMB если bomb >= {BOMB_PIXELS_MIN} px")
    print("-" * 68)

    counts = {"PLAYER": 0, "BOMB": 0, "OVER": 0, "EMPTY": 0}
    rows = []

    for path in paths:
        bgr = cv2.imread(path)

        if bgr is None:
            print(f"Ошибка чтения: {path}")
            continue

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        obj, size = player_object(hsv, player_bounds, area_max_search)
        bomb = 0

        if size == 0:  # Объекта нет — кадр без маркера
            cls, center = "EMPTY", (0.0, 0.0)
        else:
            bomb = int(np.count_nonzero(cv2.inRange(hsv, bomb_bounds[0], bomb_bounds[1]) & obj))
            cls = "BOMB" if bomb >= BOMB_PIXELS_MIN else "PLAYER"

            if size > area_max[cls]:  # Слишком большой — не наш объект
                cls, center = "OVER", (0.0, 0.0)
            else:
                center = weighted_center(hsv, obj)
                draw_marker(bgr, center, cls)

        counts[cls] += 1
        rows.append((os.path.basename(path), size, bomb, center, cls))

        counter +=1
        if (center_old[0] == 0):
            center_old = center
        else:
            speed = ( abs(center_old[0]-center[0]), abs(center_old[1]-center[1]))
            speed_max = (max(speed_max[0], speed[0]), max(speed_max[1], speed[1]))
            center_old = center
            print(f'{counter}. speed: ({speed[0]:.2f}, {speed[1]:.2f}) speed_max: ({speed_max[0]:.2f}, {speed_max[1]:.2f})')

        cv2.imwrite(
            os.path.join(cf.OUTPUT_COLOR_TEST_FOLDER, os.path.basename(path)),
            bgr,
            [cv2.IMWRITE_PNG_COMPRESSION, cf.PNG_COMPRESS_LEVEL]
        )

    # ---------- Сводка ----------
    for cls in ("PLAYER", "BOMB"):
        sel = [row for row in rows if row[4] == cls]
        a = f"{min(r[1] for r in sel)}-{max(r[1] for r in sel)}" if sel else "-"
        b = f"{min(r[2] for r in sel)}-{max(r[2] for r in sel)}" if sel else "-"
        print(f"  {cls:<6}: {counts[cls]:5}  (area {a}, bomb px {b})")

    for cls in ("OVER", "EMPTY"):
        print(f"  {cls:<6}: {counts[cls]:5}")

    print("-" * 68)
    print(f"  Маркеров поставлено: {counts['PLAYER'] + counts['BOMB']} "
          f"(игрок r={CIRCLE_RADIUS} | бомба r={CIRCLE_RADIUS}+{CIRCLE_RADIUS_BOMB})")


if __name__ == "__main__":
    main()