import os
import glob
import cv2
import numpy as np


# ==============================================================
# НАСТРОЙКИ
# ==============================================================

PLAYER_FOLDER = "10_player"
BOM_FOLDER = "10_bom"

# Насколько агрессивно отрезаем хвосты распределения.
# 2.5 = примерно оставляем центральные 95% данных.
TRIM_PERCENT = 2.5

# Насколько расширяем очищенный диапазон.
# 0.15 = +15% с каждой стороны.
EXPAND_PERCENT = 0.15

# Для ядра берём самые плотные значения вокруг медианы.
CORE_PERCENT = 0.80

# Для BOM ищем характерный цвет отдельно.
BOMB_H_MIN = 157
BOMB_H_MAX = 161
BOMB_S_MIN = 198
BOMB_S_MAX = 205
BOMB_V_MIN = 110
BOMB_V_MAX = 145


# ==============================================================
# ЗАГРУЗКА
# ==============================================================

def load_pixels(folder):
    pixels = []
    images = []

    files = sorted(glob.glob(os.path.join(folder, "*.png")))

    for path in files:
        image = cv2.imread(path)

        if image is None:
            continue

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Чёрные пиксели не считаем
        mask = np.any(image != 0, axis=2)

        values = hsv[mask]

        if len(values) == 0:
            continue

        pixels.append(values)
        images.append({
            "path": path,
            "hsv": hsv,
            "mask": mask,
        })

    if pixels:
        pixels = np.vstack(pixels)
    else:
        pixels = np.empty((0, 3), dtype=np.uint8)

    return pixels, images


# ==============================================================
# СТАТИСТИКА
# ==============================================================

def clean_distribution(values, trim=TRIM_PERCENT):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return values

    low = np.percentile(values, trim)
    high = np.percentile(values, 100 - trim)

    return values[(values >= low) & (values <= high)]


def expanded_range(values, trim=TRIM_PERCENT, expand=EXPAND_PERCENT):
    values = clean_distribution(values, trim)

    if len(values) == 0:
        return 0.0, 0.0

    low = float(np.min(values))
    high = float(np.max(values))

    center = (low + high) / 2
    half = (high - low) / 2

    half *= 1.0 + expand

    return center - half, center + half


def core_range(values, core_percent=CORE_PERCENT):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return 0.0, 0.0, 0.0

    median = float(np.median(values))

    distance = np.abs(values - median)
    limit = np.percentile(distance, core_percent * 100)

    selected = values[distance <= limit]

    return (
        float(np.min(selected)),
        float(np.max(selected)),
        median
    )


def robust_range(values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return 0.0, 0.0

    cleaned = clean_distribution(values)

    if len(cleaned) == 0:
        return float(np.min(values)), float(np.max(values))

    return float(np.min(cleaned)), float(np.max(cleaned))


def fmt(value):
    return f"{value:.1f}"


# ==============================================================
# HSV
# ==============================================================

def analyze_hsv(name, pixels):
    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    names = ["H", "S", "V"]

    result = {}

    for i, channel in enumerate(names):
        values = pixels[:, i].astype(float)

        core_min, core_max, median = core_range(values)

        exp_min, exp_max = expanded_range(values)

        cleaned = clean_distribution(values)

        mean = float(np.mean(cleaned))
        std = float(np.std(cleaned))

        result[channel] = {
            "core_min": core_min,
            "core_max": core_max,
            "median": median,
            "expanded_min": exp_min,
            "expanded_max": exp_max,
            "mean": mean,
            "std": std,
            "cleaned_count": len(cleaned),
        }

        print(
            f"{channel}: "
            f"core={fmt(core_min)}-{fmt(core_max)} | "
            f"expanded={fmt(exp_min)}-{fmt(exp_max)} | "
            f"median={fmt(median)} | "
            f"μ={fmt(mean)} σ={fmt(std)} | "
            f"clean={len(cleaned)}/{len(values)}"
        )

    return result


# ==============================================================
# BOM COLOR
# ==============================================================

def analyze_bomb_color(player_pixels, bom_pixels):
    def mask_bomb(pixels):
        h = pixels[:, 0]
        s = pixels[:, 1]
        v = pixels[:, 2]

        return (
            (h >= BOMB_H_MIN) &
            (h <= BOMB_H_MAX) &
            (s >= BOMB_S_MIN) &
            (s <= BOMB_S_MAX) &
            (v >= BOMB_V_MIN) &
            (v <= BOMB_V_MAX)
        )

    player_mask = mask_bomb(player_pixels)
    bom_mask = mask_bomb(bom_pixels)

    player_count = int(np.sum(player_mask))
    bom_count = int(np.sum(bom_mask))

    player_percent = player_count / len(player_pixels) * 100
    bom_percent = bom_count / len(bom_pixels) * 100

    print()
    print("=" * 70)
    print("BOM FEATURE")
    print("=" * 70)

    print(
        f"H={BOMB_H_MIN}-{BOMB_H_MAX}, "
        f"S={BOMB_S_MIN}-{BOMB_S_MAX}, "
        f"V={BOMB_V_MIN}-{BOMB_V_MAX}"
    )

    print()
    print(
        f"PLAYER: {player_count} px "
        f"({player_percent:.2f}%)"
    )

    print(
        f"BOM:    {bom_count} px "
        f"({bom_percent:.2f}%)"
    )

    return player_count, bom_count


# ==============================================================
# ГЕОМЕТРИЯ КАЖДОГО КАДРА
# ==============================================================

def geometry(images):
    result = []

    for item in images:
        mask = item["mask"]

        ys, xs = np.where(mask)

        if len(xs) == 0:
            continue

        x_min = int(xs.min())
        x_max = int(xs.max())
        y_min = int(ys.min())
        y_max = int(ys.max())

        width = x_max - x_min + 1
        height = y_max - y_min + 1

        area = len(xs)
        bbox_area = width * height

        fill = area / bbox_area if bbox_area else 0

        result.append({
            "area": area,
            "width": width,
            "height": height,
            "fill": fill,
        })

    return result


def metric_range(values):
    values = np.asarray(values, dtype=float)

    cleaned = clean_distribution(values)

    if len(cleaned) == 0:
        cleaned = values

    return (
        float(np.min(cleaned)),
        float(np.max(cleaned)),
        float(np.mean(cleaned)),
        float(np.median(cleaned))
    )


def print_geometry(name, data):
    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    metrics = {
        "AREA": [x["area"] for x in data],
        "WIDTH": [x["width"] for x in data],
        "HEIGHT": [x["height"] for x in data],
        "FILL": [x["fill"] for x in data],
    }

    result = {}

    for metric, values in metrics.items():
        low, high, mean, median = metric_range(values)

        result[metric] = {
            "min": low,
            "max": high,
            "mean": mean,
            "median": median,
        }

        if metric == "FILL":
            print(
                f"{metric}: "
                f"{low:.3f}-{high:.3f} | "
                f"mean={mean:.3f} | "
                f"median={median:.3f}"
            )
        else:
            print(
                f"{metric}: "
                f"{low:.1f}-{high:.1f} | "
                f"mean={mean:.1f} | "
                f"median={median:.1f}"
            )

    return result


# ==============================================================
# BOM RATIO ПО КАЖДОМУ КАДРУ
# ==============================================================

def bomb_ratios(images):
    ratios = []
    counts = []

    for item in images:
        hsv = item["hsv"]
        mask = item["mask"]

        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        bomb_mask = (
            mask &
            (h >= BOMB_H_MIN) &
            (h <= BOMB_H_MAX) &
            (s >= BOMB_S_MIN) &
            (s <= BOMB_S_MAX) &
            (v >= BOMB_V_MIN) &
            (v <= BOMB_V_MAX)
        )

        total = int(np.sum(mask))
        bomb = int(np.sum(bomb_mask))

        ratio = bomb / total if total else 0

        counts.append(bomb)
        ratios.append(ratio)

    return np.array(ratios), np.array(counts)


def print_bomb_ratio(name, ratios):
    low, high, mean, median = metric_range(ratios)

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(f"RATIO: {low:.3f}-{high:.3f}")
    print(f"MEAN:  {mean:.3f}")
    print(f"MEDIAN:{median:.3f}")


# ==============================================================
# CONFIG
# ==============================================================

def print_config(
    player_hsv,
    combined_hsv,
    player_geometry,
    bom_geometry,
    player_ratios,
    bom_ratios
):
    print()
    print()
    print("#" * 70)
    print("# КОПИРУЙ ЭТО В config.py")
    print("#" * 70)

    print()
    print("# ==============================================================")
    print("# PLAYER CORE")
    print("# ==============================================================")

    print(
        f"PLAYER_CORE_H = "
        f"({player_hsv['H']['core_min']:.1f}, "
        f"{player_hsv['H']['core_max']:.1f})"
    )

    print(
        f"PLAYER_CORE_S = "
        f"({player_hsv['S']['core_min']:.1f}, "
        f"{player_hsv['S']['core_max']:.1f})"
    )

    print(
        f"PLAYER_CORE_V = "
        f"({player_hsv['V']['core_min']:.1f}, "
        f"{player_hsv['V']['core_max']:.1f})"
    )

    print()
    print("# ==============================================================")
    print("# PLAYER EXPANDED")
    print("# ==============================================================")

    print(
        f"PLAYER_EXPANDED_H = "
        f"({player_hsv['H']['expanded_min']:.1f}, "
        f"{player_hsv['H']['expanded_max']:.1f})"
    )

    print(
        f"PLAYER_EXPANDED_S = "
        f"({player_hsv['S']['expanded_min']:.1f}, "
        f"{player_hsv['S']['expanded_max']:.1f})"
    )

    print(
        f"PLAYER_EXPANDED_V = "
        f"({player_hsv['V']['expanded_min']:.1f}, "
        f"{player_hsv['V']['expanded_max']:.1f})"
    )

    print()
    print("# ==============================================================")
    print("# PLAYER + BOM CORE")
    print("# ==============================================================")

    print(
        f"PLAYER_BOM_CORE_H = "
        f"({combined_hsv['H']['core_min']:.1f}, "
        f"{combined_hsv['H']['core_max']:.1f})"
    )

    print(
        f"PLAYER_BOM_CORE_S = "
        f"({combined_hsv['S']['core_min']:.1f}, "
        f"{combined_hsv['S']['core_max']:.1f})"
    )

    print(
        f"PLAYER_BOM_CORE_V = "
        f"({combined_hsv['V']['core_min']:.1f}, "
        f"{combined_hsv['V']['core_max']:.1f})"
    )

    print()
    print("# ==============================================================")
    print("# PLAYER + BOM EXPANDED")
    print("# ==============================================================")

    print(
        f"PLAYER_BOM_EXPANDED_H = "
        f"({combined_hsv['H']['expanded_min']:.1f}, "
        f"{combined_hsv['H']['expanded_max']:.1f})"
    )

    print(
        f"PLAYER_BOM_EXPANDED_S = "
        f"({combined_hsv['S']['expanded_min']:.1f}, "
        f"{combined_hsv['S']['expanded_max']:.1f})"
    )

    print(
        f"PLAYER_BOM_EXPANDED_V = "
        f"({combined_hsv['V']['expanded_min']:.1f}, "
        f"{combined_hsv['V']['expanded_max']:.1f})"
    )

    print()
    print("# ==============================================================")
    print("# BOM FEATURE")
    print("# ==============================================================")

    print(f"BOMB_H = ({BOMB_H_MIN}, {BOMB_H_MAX})")
    print(f"BOMB_S = ({BOMB_S_MIN}, {BOMB_S_MAX})")
    print(f"BOMB_V = ({BOMB_V_MIN}, {BOMB_V_MAX})")

    print()
    print("# ==============================================================")
    print("# AREA")
    print("# ==============================================================")

    print(
        f"PLAYER_AREA = "
        f"({player_geometry['AREA']['min']:.1f}, "
        f"{player_geometry['AREA']['max']:.1f})"
    )

    print(
        f"PLAYER_BOM_AREA = "
        f"({bom_geometry['AREA']['min']:.1f}, "
        f"{bom_geometry['AREA']['max']:.1f})"
    )

    print()
    print("# ==============================================================")
    print("# WIDTH")
    print("# ==============================================================")

    print(
        f"PLAYER_WIDTH = "
        f"({player_geometry['WIDTH']['min']:.1f}, "
        f"{player_geometry['WIDTH']['max']:.1f})"
    )

    print(
        f"PLAYER_BOM_WIDTH = "
        f"({bom_geometry['WIDTH']['min']:.1f}, "
        f"{bom_geometry['WIDTH']['max']:.1f})"
    )

    print()
    print("# ==============================================================")
    print("# FILL RATIO")
    # ==============================================================")

    print(
        f"PLAYER_FILL = "
        f"({player_geometry['FILL']['min']:.3f}, "
        f"{player_geometry['FILL']['max']:.3f})"
    )

    print(
        f"PLAYER_BOM_FILL = "
        f"({bom_geometry['FILL']['min']:.3f}, "
        f"{bom_geometry['FILL']['max']:.3f})"
    )

    print()
    print("# ==============================================================")
    print("# BOM RATIO")
    print("# ==============================================================")

    p_low, p_high, p_mean, p_median = metric_range(player_ratios)
    b_low, b_high, b_mean, b_median = metric_range(bom_ratios)

    print(
        f"PLAYER_BOMB_RATIO = "
        f"({p_low:.3f}, {p_high:.3f})"
    )

    print(
        f"PLAYER_BOM_BOMB_RATIO = "
        f"({b_low:.3f}, {b_high:.3f})"
    )

    print()
    print("# ==============================================================")
    print("# ДОПОЛНИТЕЛЬНЫЕ ЦЕНТРЫ")
    print("# ==============================================================")

    print(
        f"PLAYER_CORE_COLOR = "
        f"({player_hsv['H']['median']:.1f}, "
        f"{player_hsv['S']['median']:.1f}, "
        f"{player_hsv['V']['median']:.1f})"
    )

    print(
        f"PLAYER_BOM_CORE_COLOR = "
        f"({combined_hsv['H']['median']:.1f}, "
        f"{combined_hsv['S']['median']:.1f}, "
        f"{combined_hsv['V']['median']:.1f})"
    )

    print()
    print("#" * 70)


# ==============================================================
# MAIN
# ==============================================================

def main():
    print("=" * 70)
    print("СОЗДАНИЕ КОНСТАНТ ДЛЯ config.py")
    print("=" * 70)

    player_pixels, player_images = load_pixels(PLAYER_FOLDER)
    bom_pixels, bom_images = load_pixels(BOM_FOLDER)

    if len(player_pixels) == 0:
        print("Ошибка: PLAYER не найден.")
        return

    if len(bom_pixels) == 0:
        print("Ошибка: BOM не найден.")
        return

    print()
    print(f"PLAYER: {len(player_pixels)} пикселей")
    print(f"BOM:    {len(bom_pixels)} пикселей")

    # ----------------------------------------------------------
    # HSV
    # ----------------------------------------------------------

    player_hsv = analyze_hsv(
        "PLAYER HSV",
        player_pixels
    )

    combined_hsv = analyze_hsv(
        "PLAYER + BOM HSV",
        bom_pixels
    )

    # ----------------------------------------------------------
    # BOM FEATURE
    # ----------------------------------------------------------

    analyze_bomb_color(
        player_pixels,
        bom_pixels
    )

    # ----------------------------------------------------------
    # GEOMETRY
    # ----------------------------------------------------------

    player_geo_data = geometry(player_images)
    bom_geo_data = geometry(bom_images)

    player_geometry = print_geometry(
        "PLAYER GEOMETRY",
        player_geo_data
    )

    bom_geometry = print_geometry(
        "PLAYER + BOM GEOMETRY",
        bom_geo_data
    )

    # ----------------------------------------------------------
    # BOM RATIO
    # ----------------------------------------------------------

    player_ratios, player_bomb_counts = bomb_ratios(
        player_images
    )

    bom_ratios, bom_bomb_counts = bomb_ratios(
        bom_images
    )

    print_bomb_ratio(
        "PLAYER — BOM RATIO",
        player_ratios
    )

    print_bomb_ratio(
        "PLAYER + BOM — BOM RATIO",
        bom_ratios
    )

    # ----------------------------------------------------------
    # ГОТОВЫЕ CONSTANTS
    # ----------------------------------------------------------

    print_config(
        player_hsv,
        combined_hsv,
        player_geometry,
        bom_geometry,
        player_ratios,
        bom_ratios
    )


if __name__ == "__main__":
    main()