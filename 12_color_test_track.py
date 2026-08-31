# -*- coding: utf-8 -*-
"""
12_color_test_track.py

Находит в каждом кадре объект игрока по PURPLE_PLAYER (крупнейший плотный блоб
без шума), классифицирует его по PURPLE_BOMB (игрок / игрок с бомбой), считает
взвешенный центр и рисует окружности-маркеры.

Вход:
    config.INPUT_COLOR_TEST_FOLDER  — вычтенные кадры, чёрный фон

Выход:
    config.OUTPUT_COLOR_TEST_FOLDER — те же кадры + окружности маркера
    color_analysis/color_test_log.csv — FILE,AREA,BOMB,CX,CY,CLASS
"""

import math
import os
import glob

import cv2
import numpy as np

from config import (
    INPUT_COLOR_TEST_FOLDER, OUTPUT_COLOR_TEST_FOLDER, PNG_COMPRESS_LEVEL,
    PURPLE_PLAYER, PURPLE_BOMB,
    PLAYER_AREA_WITH_BOMB, PLAYER_AREA_WITHOUT_BOMB,
    PLAYER_AREA_MIN, PLAYER_MAX_DISTANCE, PLAYER_BOMB_PIXELS,
)

# ==================== НАСТРОЙКИ ====================

LOG_FOLDER = "color_analysis"        # Папка для CSV-лога
LOG_FILE = "color_test_log.csv"

BOMB_PIXELS_MIN = PLAYER_BOMB_PIXELS["min"]        # Столько пикселей PURPLE_BOMB в объекте -> игрок с бомбой

CIRCLE_RADIUS = 7          # Обводка игрока, px
CIRCLE_RADIUS_BOMB = 9     # Вторая (внешняя) окружность у игрока с бомбой, px
ACCENT_COLOR_BGR = PURPLE_PLAYER["track_color"] # Коричневый (RGB 165, 42, 42 -> BGR)


# ==================== ОБЪЕКТ ====================

def bounds(rng):
    """dict диапазона из config -> (lower, upper) для cv2.inRange."""
    lo = np.array([rng[c]["min"] for c in "hsv"], dtype=np.uint8)
    hi = np.array([rng[c]["max"] for c in "hsv"], dtype=np.uint8)

    return lo, hi


def player_object(hsv, player_bounds, area_max):
    """ Крупнейший блоб PURPLE_PLAYER площадью <= area_max. """
    raw = cv2.inRange(hsv, *player_bounds) > 0

    if not raw.any():
        return raw, 0

    r = (PLAYER_MAX_DISTANCE + 2) // 2
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    dil = cv2.dilate(raw.view(np.uint8), kernel)
    n, labels = cv2.connectedComponents(dil, 8)

    counts = np.bincount(labels[raw], minlength=n)   # честные площади блобов

    fit = counts <= area_max                         # 1) кто вписался в потолок
    fit[0] = False                                   # 2) фон — не кандидат

    if not fit.any():                                # 3) есть блобы, но все переростки
        return raw, 0

    counts[~fit] = 0                                 # 4) переростки выбывают
    best = int(np.argmax(counts))                    # 5) крупнейший ИЗ ДОПУЩЕННЫХ

    if counts[best] < PLAYER_AREA_MIN:               # 6) лучший кандидат — шум
        return raw, 0

    return raw & (labels == best), int(counts[best])


def weighted_center(hsv, mask):
    """Центр масс маски, вес пикселя = яркость V -> (cx, cy), 2 знака."""
    ys, xs = np.nonzero(mask)
    w = hsv[ys, xs, 2].astype(float)                 # Яркая сердцевина тянет центр

    return (round(float(np.dot(xs, w) / w.sum()), 2),
            round(float(np.dot(ys, w) / w.sum()), 2))


# ==================== МАРКЕР ====================

def draw_marker(canvas, center, cls):
    """Окружности вокруг центра: игрок — одна r=7, с бомбой — r=7 и r=9."""
    c = (round(center[0]), round(center[1]))

    cv2.circle(canvas, c, CIRCLE_RADIUS, ACCENT_COLOR_BGR, 1)

    if cls == "BOMB":                                # Внешнее кольцо у бомбоносца
        cv2.circle(canvas, c, CIRCLE_RADIUS_BOMB, ACCENT_COLOR_BGR, 1)


# ==================== CSV ====================

def save_log(rows, path):
    """CSV-лог: FILE,AREA,BOMB,CX,CY,CLASS — числовая проверка порогов."""
    content = "FILE,AREA,BOMB,CX,CY,CLASS\n" + "\n".join(
        f"{f},{a},{b},{cx:.2f},{cy:.2f},{c}" for f, a, b, (cx, cy), c in rows
    )

    try:
        with open(path, "w", encoding="utf-8-sig") as f:
            f.write(content)
    except PermissionError:
        path = os.path.splitext(path)[0] + "_new.csv"
        with open(path, "w", encoding="utf-8-sig") as f:
            f.write(content)
        print(f"Файл занят другой программой — сохранено как: {path}")

    print(f"Лог сохранён: {path} ({len(rows)} кадров)")


# ==================== MAIN ====================

def main():
    paths = sorted(glob.glob(os.path.join(INPUT_COLOR_TEST_FOLDER, "*.png")))

    if not paths:
        print("Входная папка пуста — проверь INPUT_COLOR_TEST_FOLDER.")
        return

    os.makedirs(OUTPUT_COLOR_TEST_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER, exist_ok=True)

    player_bounds = bounds(PURPLE_PLAYER)
    bomb_bounds = bounds(PURPLE_BOMB)
    area_max = {"BOMB": PLAYER_AREA_WITH_BOMB["max"],        # Верхние границы площади
                "PLAYER": PLAYER_AREA_WITHOUT_BOMB["max"]}

    print(f"12_color_test_track: {len(paths)} кадров | блоб >= {PLAYER_AREA_MIN} px "
          f"| склейка <= {PLAYER_MAX_DISTANCE} px | BOMB если bomb >= {BOMB_PIXELS_MIN} px")
    print("-" * 68)

    counts = {"PLAYER": 0, "BOMB": 0, "OVER": 0, "EMPTY": 0}
    rows = []

    for path in paths:
        bgr = cv2.imread(path)

        if bgr is None:
            print(f"Ошибка чтения: {path}")
            continue

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        obj, size = player_object(hsv, player_bounds, PLAYER_AREA_WITH_BOMB["max"])
        bomb = 0

        if size == 0:                            # Объекта нет — кадр без маркера
            cls, center = "EMPTY", (0.0, 0.0)
        else:
            bomb = int(np.count_nonzero(cv2.inRange(hsv, *bomb_bounds) & obj))
            cls = "BOMB" if bomb >= BOMB_PIXELS_MIN else "PLAYER"

            if size > area_max[cls]:             # Слишком большой — не наш объект
                cls, center = "OVER", (0.0, 0.0)
            else:
                center = weighted_center(hsv, obj)
                draw_marker(bgr, center, cls)

        counts[cls] += 1
        rows.append((os.path.basename(path), size, bomb, center, cls))

        cv2.imwrite(os.path.join(OUTPUT_COLOR_TEST_FOLDER, os.path.basename(path)),
                    bgr, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESS_LEVEL])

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

    save_log(rows, os.path.join(LOG_FOLDER, LOG_FILE))


if __name__ == "__main__":
    main()