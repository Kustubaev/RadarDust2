# -*- coding: utf-8 -*-
"""
11_color_profile.py

Строит цветовой профиль игрока и игрока с бомбой из чистых кропов
и печатает готовый блок для config.py.

Вход:
    ANALYSIS_COLOR_PLAYER/{color}/{TYPE_PLAYER[0]}/*.png — игрок без бомбы (круг)
    ANALYSIS_COLOR_PLAYER/{color}/{TYPE_PLAYER[1]}/*.png — игрок с бомбой (прямоугольник)

Выход:
    config-блок в консоль (копируй целиком)
    ANALYSIS_COLOR_PLAYER/{color}/player_hsv_colors.csv
    ANALYSIS_COLOR_PLAYER/{color}/bomb_hsv_colors.csv
"""

import os
import glob

import cv2
import numpy as np
import config as cf

# ==================== НАСТРОЙКИ ====================

CORE_MASS = 0.50  # Доля данных для узкого "ядра"
EXPANDED_MASS = 0.95  # Доля данных для расширенного диапазона
EXPAND_SHARE = 0.10  # Расширение S и V: 10% номинала с каждой стороны

CHANNELS = ("h", "s", "v")  # Порядок каналов в выводе
CHANNEL_INDEX = {"h": 0, "s": 1, "v": 2}  # Индексы каналов в массиве пикселей
HSV_LIMITS = {"h": (0, 255), "s": (0, 255), "v": (0, 255)}  # Пределы каналов

EXPAND_CHANNELS = ("s", "v")  # Какие каналы расширяем (H не трогаем)

# Имена папок для кадров и CSV
PLAYER_TYPE = cf.TYPE_PLAYER[0]  # "player"
BOMB_TYPE = cf.TYPE_PLAYER[1]  # "bomb"

CSV_PLAYER = "player_hsv_colors.csv"  # Все цвета игрока
CSV_BOMB = "bomb_hsv_colors.csv"  # Все цвета игрока с бомбой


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
        pad = nominal * EXPAND_SHARE  # Запас с каждой стороны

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


# ==================== ОБРАБОТКА ОДНОГО ЦВЕТА ====================

def process_color(color_name):
    """Собирает и выводит статистику по конкретному цвету из PLAYERS_COLOR."""
    print(f"\n{'#' * 68}")
    print(f"# ОБРАБОТКА ЦВЕТА: {color_name.upper()}")
    print(f"{'#' * 68}")

    # Формируем пути динамически
    color_dir = os.path.join(cf.ANALYSIS_COLOR_PLAYER, color_name)
    player_folder = os.path.join(color_dir, PLAYER_TYPE)
    bom_folder = os.path.join(color_dir, BOMB_TYPE)

    # Проверяем наличие папок
    if not os.path.exists(player_folder) or not os.path.exists(bom_folder):
        print(f"Папки для цвета '{color_name}' не найдены. Пропуск...")
        print(f"Ожидаемые пути:\n  {player_folder}\n  {bom_folder}")
        return

    # ---------- Загрузка ----------
    player_frames = load_frames(player_folder)
    bom_frames = load_frames(bom_folder)

    if not player_frames or not bom_frames:
        print(f"В одной из папок цвета '{color_name}' нет кадров — пропуск.")
        return

    player_pixels = np.vstack([f["pixels"] for f in player_frames])
    bom_pixels = np.vstack([f["pixels"] for f in bom_frames])

    print(f"PLAYER: {len(player_frames)} кадров, {len(player_pixels)} пикселей")
    print(f"BOM:    {len(bom_frames)} кадров, {len(bom_pixels)} пикселей")

    # ---------- CSV всех цветов ----------
    os.makedirs(color_dir, exist_ok=True)
    save_colors_csv(player_pixels, os.path.join(color_dir, CSV_PLAYER))
    save_colors_csv(bom_pixels, os.path.join(color_dir, CSV_BOMB))

    # ---------- 1. Ядро игрока ----------
    player_core = channel_range(player_pixels, CORE_MASS)

    # ---------- 2-3. Делим 10_bom по яркости V ----------
    # Всё, что темнее ядра игрока — кандидаты в бомбу
    v_split = player_core["v"]["min"]

    light = bom_pixels[bom_pixels[:, 2] >= v_split]  # Светлые = игрок
    dark = bom_pixels[bom_pixels[:, 2] < v_split]  # Тёмные = бомба

    if len(light) == 0 or len(dark) == 0:
        print(f"Не удалось разделить светлый/тёмный кластеры в {color_name}.")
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
    print(f"  {PLAYER_TYPE}: {n_player}/{len(player_pixels)} пикселей "
          f"({n_player / len(player_pixels) * 100:.1f}%)")
    print(f"  {BOMB_TYPE}:    {n_bom}/{len(bom_pixels)} пикселей "
          f"({n_bom / len(bom_pixels) * 100:.1f}%)")
    print(f"  Зазор по V между ядрами: {gap}" + ("" if gap > 0 else "  <-- ЯДРА ПЕРЕСЕКАЮТСЯ!"))

    # ---------- Статистика кадров ----------
    player_rows = frame_stats(player_frames, bomb_core)
    bom_rows = frame_stats(bom_frames, bomb_core)

    # ---------- Готовый блок для config.py ----------
    print("\n" + "=" * 68)
    print(f"  СКОПИРУЙ В config.py ДЛЯ ЦВЕТА: {color_name.upper()}")
    print("=" * 68)

    # Добавляем префикс цвета, чтобы переменные в конфиге не перезаписывали друг друга
    upper_color = color_name.upper()

    print_color(f"{upper_color}_PLAYER_CORE", f"Ядро цвета игрока ({color_name})", player_core)
    print_color(f"{upper_color}_PLAYER_BOM_CORE", f"Ядро цвета игрока в кадрах с бомбой ({color_name})",
                player_bom_core)
    print_color(f"{upper_color}_BOMB_CORE", f"Ядро цвета самой бомбы ({color_name})", bomb_core)
    print_color(f"{upper_color}_PLAYER_EXPANDED", f"Расширенный диапазон игрока ({color_name})", player_expanded)
    print_color(f"{upper_color}_PLAYER_BOM_EXPANDED", f"Расширенный диапазон игрока с бомбой ({color_name})",
                player_bom_expanded)
    print_stats(f"{upper_color}_PLAYER_STATS", f"Статистика игрока по кадрам ({color_name})", player_rows)
    print_stats(f"{upper_color}_PLAYER_BOM_STATS", f"Статистика игрока с бомбой ({color_name})", bom_rows)

    print("\n" + "=" * 68)


# ==================== MAIN ====================

def main():
    # Проходимся циклом по всем цветам игроков из config.py
    for color in cf.PLAYERS_COLOR:
        process_color(color)


if __name__ == "__main__":
    main()