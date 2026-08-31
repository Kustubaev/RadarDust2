# -*- coding: utf-8 -*-
"""
11_color_profile.py

Строит цветовой профиль игрока и игрока с бомбой из чистых кропов
и печатает готовый блок для config.py.

Вход:
    10_player/*.png — игрок без бомбы (круг)
    10_bom/*.png    — игрок с бомбой (прямоугольник)

Выход:
    config-блок в консоль (копируй целиком)
    color_analysis/player_hsv_colors.csv
    color_analysis/bomb_hsv_colors.csv
"""

import os
import glob

import cv2
import numpy as np


# ==================== НАСТРОЙКИ ====================

PLAYER_FOLDER = "color_analysis/10_player"            # Кропы чистого игрока
BOM_FOLDER = "color_analysis/10_bom"                  # Кропы игрока с бомбой

COLORS_DIR = "color_analysis"          # Папка для CSV с цветами
CSV_PLAYER = "player_hsv_colors.csv"   # Все цвета игрока
CSV_BOMB = "bomb_hsv_colors.csv"       # Все цвета игрока с бомбой

CORE_MASS = 0.50       # Доля данных для узкого "ядра"
EXPANDED_MASS = 0.95   # Доля данных для расширенного диапазона
EXPAND_SHARE = 0.10    # Расширение S и V: 10% номинала с каждой стороны

CHANNELS = ("h", "s", "v")                # Порядок каналов в выводе
CHANNEL_INDEX = {"h": 0, "s": 1, "v": 2}   # Индексы каналов в массиве пикселей
HSV_LIMITS = {"h": (0, 179), "s": (0, 255), "v": (0, 255)}  # Пределы каналов

EXPAND_CHANNELS = ("s", "v")           # Какие каналы расширяем (H не трогаем)


# ==================== ЗАГРУЗКА ====================

def load_frames(folder):
    """PNG папки -> кадры с маской объекта и его HSV-пикселями."""
    frames = []

    for path in sorted(glob.glob(os.path.join(folder, "*.png"))):
        image = cv2.imread(path)

        if image is None:
            print(f"Ошибка чтения: {path}")
            continue

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = np.any(image != 0, axis=2)  # Объект = всё, что не чёрный фон

        frames.append({"mask": mask, "pixels": hsv[mask]})

    return frames


# ==================== ДИАПАЗОНЫ ====================

def dense_core(values, mass):
    """Самый узкий интервал, содержащий долю mass значений."""
    x = np.sort(np.asarray(values, dtype=float))
    k = max(1, int(len(x) * mass))  # Сколько точек должно войти в окно

    if k >= len(x):
        return x[0], x[-1]

    # Ширина всех окон из k подряд идущих (отсортированных) точек
    widths = x[k - 1:] - x[: len(x) - k + 1]
    i = int(np.argmin(widths))  # Самое узкое окно = самое плотное скопление

    return x[i], x[i + k - 1]


def channel_range(pixels, mass):
    """Плотное ядро по каждому каналу HSV -> dict для config."""
    rng = {}

    for ch in CHANNELS:
        lo, hi = dense_core(pixels[:, CHANNEL_INDEX[ch]], mass)
        rng[ch] = {"min": int(round(lo)), "max": int(round(hi))}

    return rng


def in_range(pixels, rng):
    """Маска пикселей, попавших во все три канала диапазона."""
    mask = np.ones(len(pixels), dtype=bool)

    for ch in CHANNELS:
        i = CHANNEL_INDEX[ch]
        mask &= (pixels[:, i] >= rng[ch]["min"]) & (pixels[:, i] <= rng[ch]["max"])

    return mask


def expand_range(rng, pixels):
    """Расширяет S и V на EXPAND_SHARE от номинала (среднего канала)."""
    result = {ch: dict(bounds) for ch, bounds in rng.items()}

    for ch in EXPAND_CHANNELS:
        nominal = pixels[:, CHANNEL_INDEX[ch]].mean()  # Номинал канала
        pad = nominal * EXPAND_SHARE                   # Запас с каждой стороны

        lo = round(rng[ch]["min"] - pad)
        hi = round(rng[ch]["max"] + pad)

        result[ch]["min"] = max(lo, HSV_LIMITS[ch][0])  # Кламп в пределы
        result[ch]["max"] = min(hi, HSV_LIMITS[ch][1])

    return result


# ==================== СТАТИСТИКА КАДРОВ ====================

def frame_stats(frames, bomb_rng):
    """Площадь, заполненность bbox и доля BOM-пикселей по кадрам."""
    rows = []

    for frame in frames:
        ys, xs = np.where(frame["mask"])

        if len(xs) == 0:
            continue

        area = len(xs)
        bbox_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        bomb_pixels = int(np.count_nonzero(in_range(frame["pixels"], bomb_rng)))

        rows.append({
            "area": area,
            "fill": area / bbox_area,
            "bomb_pixels": bomb_pixels,
        })

    return rows


# ==================== CSV ====================

def save_colors_csv(pixels, path):
    """CSV: каждый уникальный HSV-цвет и сколько раз встречается."""
    values, counts = np.unique(pixels, axis=0, return_counts=True)

    content = "H,S,V,COUNT\n" + "\n".join(
        f"{h},{s},{v},{n}" for (h, s, v), n in zip(values, counts)
    )

    try:
        with open(path, "w", encoding="utf-8-sig") as f:
            f.write(content)
    except PermissionError:
        path = os.path.splitext(path)[0] + "_new.csv"
        with open(path, "w", encoding="utf-8-sig") as f:
            f.write(content)
        print(f"Файл занят другой программой — сохранено как: {path}")

    print(f"CSV сохранён: {path} ({len(values)} цветов)")


# ==================== ВЫВОД В КОНСОЛЬ ====================

def print_color(name, title, rng):
    """Печатает цветовой диапазон в формате config.py."""
    print(f"\n# {title}")
    print(f"{name} = {{")

    for ch in CHANNELS:
        print(f"    '{ch}': {{'min': {rng[ch]['min']}, 'max': {rng[ch]['max']}}},")

    print("}")


def print_stats(name, title, rows):
    """Печатает диапазоны area / fill / bomb_pixels в формате config.py."""
    print(f"\n# {title}")
    print(f"{name} = {{")

    for key, digits in (("area", 1), ("fill", 3), ("bomb_pixels", 3)):
        values = [row[key] for row in rows]
        print(f"    '{key}': {{'min': {round(min(values), digits)}, "
              f"'max': {round(max(values), digits)}}},")

    print("}")


# ==================== MAIN ====================

def main():
    # ---------- Загрузка ----------
    player_frames = load_frames(PLAYER_FOLDER)
    bom_frames = load_frames(BOM_FOLDER)

    if not player_frames or not bom_frames:
        print("В одной из папок нет кадров — проверь пути.")
        return

    player_pixels = np.vstack([f["pixels"] for f in player_frames])
    bom_pixels = np.vstack([f["pixels"] for f in bom_frames])

    print(f"PLAYER: {len(player_frames)} кадров, {len(player_pixels)} пикселей")
    print(f"BOM:    {len(bom_frames)} кадров, {len(bom_pixels)} пикселей")

    # ---------- CSV всех цветов ----------
    os.makedirs(COLORS_DIR, exist_ok=True)
    save_colors_csv(player_pixels, os.path.join(COLORS_DIR, CSV_PLAYER))
    save_colors_csv(bom_pixels, os.path.join(COLORS_DIR, CSV_BOMB))

    # ---------- 1. Ядро игрока ----------
    player_core = channel_range(player_pixels, CORE_MASS)

    # ---------- 2-3. Делим 10_bom по яркости V ----------
    # Всё, что темнее ядра игрока — кандидаты в бомбу
    v_split = player_core["v"]["min"]

    light = bom_pixels[bom_pixels[:, 2] >= v_split]  # Светлые = игрок
    dark = bom_pixels[bom_pixels[:, 2] < v_split]    # Тёмные = бомба

    if len(light) == 0 or len(dark) == 0:
        print("Не удалось разделить светлый/тёмный кластеры в 10_bom.")
        return

    player_bom_core = channel_range(light, CORE_MASS)
    bomb_core = channel_range(dark, CORE_MASS)  # Плотность сама отсечёт антиалиасинг

    # ---------- 4-5. Расширенные диапазоны ----------
    player_expanded = expand_range(
        channel_range(player_pixels, EXPANDED_MASS), player_pixels
    )
    player_bom_expanded = expand_range(
        channel_range(bom_pixels, EXPANDED_MASS), bom_pixels
    )

    # ---------- Проверка разделения ----------
    n_player = int(np.count_nonzero(in_range(player_pixels, bomb_core)))
    n_bom = int(np.count_nonzero(in_range(bom_pixels, bomb_core)))
    gap = player_core["v"]["min"] - bomb_core["v"]["max"]

    print(f"\nПРОВЕРКА BOMB_CORE: "
          f"h {bomb_core['h']['min']}..{bomb_core['h']['max']}, "
          f"s {bomb_core['s']['min']}..{bomb_core['s']['max']}, "
          f"v {bomb_core['v']['min']}..{bomb_core['v']['max']}")
    print(f"  10_player: {n_player}/{len(player_pixels)} пикселей "
          f"({n_player / len(player_pixels) * 100:.1f}%)")
    print(f"  10_bom:    {n_bom}/{len(bom_pixels)} пикселей "
          f"({n_bom / len(bom_pixels) * 100:.1f}%)")
    print(f"  Зазор по V между ядрами: {gap}" + ("" if gap > 0 else "  <-- ЯДРА ПЕРЕСЕКАЮТСЯ!"))

    # ---------- Статистика кадров ----------
    player_rows = frame_stats(player_frames, bomb_core)
    bom_rows = frame_stats(bom_frames, bomb_core)

    # ---------- Готовый блок для config.py ----------
    print("\n" + "=" * 68)
    print("  СКОПИРУЙ В config.py")
    print("=" * 68)

    print_color("PLAYER_CORE", "Ядро цвета игрока (10_player)", player_core)
    print_color("PLAYER_BOM_CORE", "Ядро цвета игрока в кадрах с бомбой (10_bom)",
                player_bom_core)
    print_color("BOMB_CORE", "Ядро цвета самой бомбы (тёмный кластер из 10_bom)",
                bomb_core)
    print_color("PLAYER_EXPANDED", "Расширенный диапазон игрока (95% + запас)",
                player_expanded)
    print_color("PLAYER_BOM_EXPANDED", "Расширенный диапазон игрока с бомбой (95% + запас)",
                player_bom_expanded)
    print_stats("PLAYER_STATS", "Статистика игрока по кадрам (10_player)", player_rows)
    print_stats("PLAYER_BOM_STATS", "Статистика игрока с бомбой (10_bom)", bom_rows)

    print("\n" + "=" * 68)


if __name__ == "__main__":
    main()