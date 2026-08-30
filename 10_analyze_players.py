import os, glob, cv2, numpy as np, pandas as pd
import matplotlib.pyplot as plt

PLAYER_FOLDER = "10_player"
BOM_FOLDER = "10_bom"
CSV_PLAYER = "player_hsv_colors.csv"
CSV_BOM = "bomb_hsv_colors.csv"
PLOT_FILE = "hsv_distributions.png"

# Известный характерный цвет BOM
BOMB_H = (157, 161)
BOMB_S = (198, 205)
BOMB_V = (110, 145)

# Доля данных для узкого "ядра"
CORE_MASS = 0.50

# Параметры очистки выбросов
SIGMA = 3.0
MAX_ITER = 10


def load(folder):
    pixels, areas = [], []

    for f in sorted(glob.glob(os.path.join(folder, "*.png"))):
        img = cv2.imread(f)
        if img is None:
            continue

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = np.any(img != 0, axis=2)

        p = hsv[mask]
        if len(p):
            pixels.append(p)
            areas.append(len(p))

    return np.vstack(pixels), np.array(areas)


def save_colors_csv(pixels, filename):
    values, counts = np.unique(pixels, axis=0, return_counts=True)

    df = pd.DataFrame({
        "H": values[:, 0],
        "S": values[:, 1],
        "V": values[:, 2],
        "COUNT": counts
    })

    df = df.sort_values(["H", "S", "V"])

    try:
        df.to_csv(filename, index=False, encoding="utf-8-sig")
        saved_name = filename
    except PermissionError:
        backup_name = os.path.splitext(filename)[0] + "_new.csv"
        print(f"\nВНИМАНИЕ: файл '{filename}' занят другой программой.")
        print(f"Сохраняю новый CSV как: {backup_name}")
        df.to_csv(backup_name, index=False, encoding="utf-8-sig")
        saved_name = backup_name

    print(f"\nCSV сохранён: {saved_name}")
    print(f"Уникальных HSV: {len(df)}")


def sigma_clip(x):
    x = np.asarray(x, dtype=float)
    data = x.copy()

    for _ in range(MAX_ITER):
        mean = np.mean(data)
        std = np.std(data)

        if std == 0:
            break

        new_data = data[np.abs(data - mean) <= SIGMA * std]

        if len(new_data) == len(data):
            break

        if len(new_data) < 3:
            break

        data = new_data

    return data


def dense_core(x, mass=CORE_MASS):
    """
    Находит самый плотный непрерывный интервал,
    содержащий заданную долю данных.

    Это не percentile от 0 до N.
    Интервал выбирается там, где данные наиболее плотные.
    """
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)

    k = max(1, int(n * mass))
    best_width = float("inf")
    best_lo = best_hi = 0

    for i in range(n - k + 1):
        lo, hi = x[i], x[i + k - 1]
        width = hi - lo

        if width < best_width:
            best_width = width
            best_lo, best_hi = lo, hi

    return best_lo, best_hi


def normal_stats(x):
    """
    Очищает хвосты через итеративное sigma clipping.
    Возвращает очищенные данные и границы.
    """
    clean = sigma_clip(x)

    mean = np.mean(clean)
    std = np.std(clean)

    lo = mean - SIGMA * std
    hi = mean + SIGMA * std

    return clean, lo, hi, mean, std


def print_range(name, pixels):
    print(f"\n{'-' * 70}")
    print(name)
    print(f"{'-' * 70}")

    for i, channel in enumerate(["H", "S", "V"]):
        x = pixels[:, i]

        core_lo, core_hi = dense_core(x)
        clean, lo, hi, mean, std = normal_stats(x)

        print(
            f"{channel}: "
            f"ядро = {core_lo:.1f}-{core_hi:.1f} | "
            f"расширенный = {lo:.1f}-{hi:.1f} | "
            f"μ={mean:.2f} σ={std:.2f} | "
            f"после очистки={len(clean)}/{len(x)}"
        )


def print_core(name, pixels):
    print(f"\n{'=' * 70}")
    print(name)
    print(f"{'=' * 70}")

    for i, channel in enumerate(["H", "S", "V"]):
        x = pixels[:, i]
        lo, hi = dense_core(x)

        mask = (x >= lo) & (x <= hi)
        core = x[mask]

        print(
            f"{channel}: "
            f"{lo:.1f}-{hi:.1f} | "
            f"медиана={np.median(core):.1f} | "
            f"пикселей={len(core)}"
        )


def bomb_feature(pixels):
    h, s, v = pixels[:, 0], pixels[:, 1], pixels[:, 2]

    mask = (
        (h >= BOMB_H[0]) & (h <= BOMB_H[1]) &
        (s >= BOMB_S[0]) & (s <= BOMB_S[1]) &
        (v >= BOMB_V[0]) & (v <= BOMB_V[1])
    )

    return pixels[mask]


def print_area_stats(name, areas):
    print(f"\n{'-' * 70}")
    print(name)
    print(f"{'-' * 70}")

    clean = sigma_clip(areas)

    print(f"Средняя площадь: {np.mean(areas):.2f}")
    print(f"Медиана:         {np.median(areas):.2f}")
    print(f"Минимум:         {np.min(areas)}")
    print(f"Максимум:        {np.max(areas)}")
    print(
        f"Очищенное среднее: {np.mean(clean):.2f} "
        f"({len(clean)}/{len(areas)} кадров)"
    )


def plot_distribution(ax, pixels, title, cleaned=False):
    for i, channel in enumerate(["H", "S", "V"]):
        x = pixels[:, i]

        if cleaned:
            x = sigma_clip(x)

        bins = np.arange(
            int(np.min(x)),
            int(np.max(x)) + 2
        )

        ax.hist(
            x,
            bins=bins,
            density=True,
            alpha=0.35,
            label=channel
        )

        mean = np.mean(x)
        std = np.std(x)

        if std > 0:
            xx = np.linspace(np.min(x), np.max(x), 300)
            yy = (
                np.exp(-0.5 * ((xx - mean) / std) ** 2)
                / (std * np.sqrt(2 * np.pi))
            )

            ax.plot(xx, yy, linewidth=2)

    ax.set_title(title)
    ax.set_xlabel("Значение HSV")
    ax.set_ylabel("Плотность")
    ax.legend()


def make_plot(player, bomb):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    plot_distribution(
        axes[0, 0],
        player,
        "PLAYER — исходное распределение",
        False
    )

    plot_distribution(
        axes[0, 1],
        player,
        "PLAYER — после удаления выбросов",
        True
    )

    plot_distribution(
        axes[1, 0],
        bomb,
        "PLAYER + BOM — исходное распределение",
        False
    )

    plot_distribution(
        axes[1, 1],
        bomb,
        "PLAYER + BOM — после удаления выбросов",
        True
    )

    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=150)
    plt.close()

    print(f"\nГрафик сохранён: {PLOT_FILE}")


def main():
    player, player_areas = load(PLAYER_FOLDER)
    bomb, bomb_areas = load(BOM_FOLDER)

    print("\n" + "=" * 70)
    print("ЗАГРУЗКА")
    print("=" * 70)

    print(f"PLAYER: {len(player)} пикселей")
    print(f"BOM:    {len(bomb)} пикселей")

    # ==============================================================
    # CSV ВСЕХ ЦВЕТОВ
    # ==============================================================

    save_colors_csv(player, CSV_PLAYER)
    save_colors_csv(bomb, CSV_BOM)

    # ==============================================================
    # СТАРАЯ СТАТИСТИКА
    # ==============================================================

    print_range("PLAYER — ЯДРО / РАСШИРЕННЫЙ ДИАПАЗОН", player)
    print_range("PLAYER + BOM — ЯДРО / РАСШИРЕННЫЙ ДИАПАЗОН", bomb)

    # ==============================================================
    # УЗКИЕ ЯДРА
    # ==============================================================

    print_core("УЗКОЕ ЯДРО PLAYER", player)
    print_core("УЗКОЕ ЯДРО PLAYER + BOM", bomb)

    # ==============================================================
    # BOM FEATURE
    # ==============================================================

    bf_player = bomb_feature(player)
    bf_bomb = bomb_feature(bomb)

    print(f"\n{'=' * 70}")
    print("УЗКИЙ ДИАПАЗОН САМОЙ BOM")
    print(f"{'=' * 70}")

    print(
        f"H = {BOMB_H[0]}-{BOMB_H[1]}\n"
        f"S = {BOMB_S[0]}-{BOMB_S[1]}\n"
        f"V = {BOMB_V[0]}-{BOMB_V[1]}"
    )

    print(
        f"\nPLAYER: {len(bf_player)} пикселей "
        f"из {len(player)} "
        f"({len(bf_player) / len(player) * 100:.2f}%)"
    )

    print(
        f"BOM: {len(bf_bomb)} пикселей "
        f"из {len(bomb)} "
        f"({len(bf_bomb) / len(bomb) * 100:.2f}%)"
    )

    # ==============================================================
    # ПЛОЩАДЬ
    # ==============================================================

    print_area_stats("ПЛОЩАДЬ PLAYER", player_areas)
    print_area_stats("ПЛОЩАДЬ PLAYER + BOM", bomb_areas)

    print(f"\n{'=' * 70}")
    print("СРАВНЕНИЕ ПЛОЩАДИ")
    print(f"{'=' * 70}")

    print(f"PLAYER:       {np.mean(player_areas):.2f} px")
    print(f"PLAYER + BOM: {np.mean(bomb_areas):.2f} px")
    print(
        f"Разница:      "
        f"{np.mean(bomb_areas) - np.mean(player_areas):.2f} px"
    )
    print(
        f"Увеличение:   "
        f"{(np.mean(bomb_areas) / np.mean(player_areas) - 1) * 100:.2f}%"
    )

    # ==============================================================
    # ГРАФИКИ
    # ==============================================================

    make_plot(player, bomb)

    print("\n" + "=" * 70)
    print("ГОТОВО")
    print("=" * 70)
    print(f"CSV PLAYER: {CSV_PLAYER}")
    print(f"CSV BOM:    {CSV_BOM}")
    print(f"График:     {PLOT_FILE}")


if __name__ == "__main__":
    main()


# ============================================================================
# ДОПОЛНЕНИЕ: ПОЛНЫЙ ПРОФИЛЬ ГЕОМЕТРИИ КАЖДОГО КАДРА
# ============================================================================
#
# ВАЖНО:
# Весь код выше сохранён. Этот блок только ДОБАВЛЯЕТ анализ.
#
# Здесь площадь считается по исходной маске объекта (все ненулевые пиксели),
# чтобы сравнение PLAYER и PLAYER+BOM не зависело от выбранного HSV-диапазона.
#
# Дополнительно считаем:
#   center_x / center_y
#   bbox_x / bbox_y
#   width / height
#   bbox_area
#   fill_ratio
#   connected_components
#   largest_component
#
# Отдельно считаем BOM-feature:
#   bomb_pixels
#   bomb_ratio
#   bomb_components
#   bomb_largest_component
#
# Это позволит позже сделать детектор не только по цвету, но и по форме.


GEOMETRY_PLAYER_CSV = "player_geometry.csv"
GEOMETRY_BOMB_CSV = "bomb_geometry.csv"


def load_images_for_geometry(folder):
    """
    Загружает каждый кадр отдельно.

    Возвращает:
        filename
        BGR изображение
        HSV изображение
        object_mask — все ненулевые пиксели
    """
    result = []

    files = sorted(glob.glob(os.path.join(folder, "*.png")))

    for filename in files:
        image = cv2.imread(filename)

        if image is None:
            continue

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Всё, что не является чистым чёрным фоном.
        object_mask = np.any(image != 0, axis=2)

        result.append({
            "filename": os.path.basename(filename),
            "image": image,
            "hsv": hsv,
            "object_mask": object_mask
        })

    return result


def calculate_mask_geometry(mask):
    """
    Геометрия одной бинарной маски.
    """
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return {
            "pixel_count": 0,
            "center_x": 0.0,
            "center_y": 0.0,
            "bbox_x": 0,
            "bbox_y": 0,
            "width": 0,
            "height": 0,
            "bbox_area": 0,
            "fill_ratio": 0.0,
            "connected_components": 0,
            "largest_component": 0,
            "second_component": 0
        }

    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())

    width = x_max - x_min + 1
    height = y_max - y_min + 1
    bbox_area = width * height
    pixel_count = len(xs)

    component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8
    )

    # Нулевая компонента — фон, поэтому убираем её.
    component_count -= 1

    component_areas = []

    if component_count > 0:
        component_areas = sorted(
            stats[1:, cv2.CC_STAT_AREA].tolist(),
            reverse=True
        )

    largest_component = int(component_areas[0]) if component_areas else 0
    second_component = int(component_areas[1]) if len(component_areas) > 1 else 0

    return {
        "pixel_count": pixel_count,
        "center_x": float(np.mean(xs)),
        "center_y": float(np.mean(ys)),
        "bbox_x": x_min,
        "bbox_y": y_min,
        "width": width,
        "height": height,
        "bbox_area": bbox_area,
        "fill_ratio": pixel_count / bbox_area,
        "connected_components": component_count,
        "largest_component": largest_component,
        "second_component": second_component
    }


def get_bomb_mask(hsv):
    """
    Узкий характерный диапазон самой BOM.
    """
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    return (
        (h >= BOMB_H[0]) & (h <= BOMB_H[1]) &
        (s >= BOMB_S[0]) & (s <= BOMB_S[1]) &
        (v >= BOMB_V[0]) & (v <= BOMB_V[1])
    )


def analyze_geometry_per_frame(folder, csv_name, title):
    """
    Подробный анализ каждого из 15 кадров отдельно.
    """
    images = load_images_for_geometry(folder)
    rows = []

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    for item in images:
        filename = item["filename"]
        hsv = item["hsv"]
        object_mask = item["object_mask"]

        # --------------------------------------------------------------
        # ПОЛНАЯ ГЕОМЕТРИЯ ОБЪЕКТА
        # --------------------------------------------------------------
        geometry = calculate_mask_geometry(object_mask)

        # --------------------------------------------------------------
        # BOM FEATURE
        # --------------------------------------------------------------
        bomb_mask = get_bomb_mask(hsv) & object_mask
        bomb_geometry = calculate_mask_geometry(bomb_mask)

        object_area = geometry["pixel_count"]
        bomb_pixels = bomb_geometry["pixel_count"]

        bomb_ratio = (
            bomb_pixels / object_area
            if object_area > 0
            else 0.0
        )

        row = {
            "file": filename,

            "pixel_count": geometry["pixel_count"],

            "center_x": geometry["center_x"],
            "center_y": geometry["center_y"],

            "bbox_x": geometry["bbox_x"],
            "bbox_y": geometry["bbox_y"],

            "width": geometry["width"],
            "height": geometry["height"],

            "bbox_area": geometry["bbox_area"],
            "fill_ratio": geometry["fill_ratio"],

            "connected_components": geometry["connected_components"],
            "largest_component": geometry["largest_component"],
            "second_component": geometry["second_component"],

            "bomb_pixels": bomb_pixels,
            "bomb_ratio": bomb_ratio,

            "bomb_center_x": bomb_geometry["center_x"],
            "bomb_center_y": bomb_geometry["center_y"],

            "bomb_width": bomb_geometry["width"],
            "bomb_height": bomb_geometry["height"],

            "bomb_bbox_area": bomb_geometry["bbox_area"],
            "bomb_fill_ratio": bomb_geometry["fill_ratio"],

            "bomb_components": bomb_geometry["connected_components"],
            "bomb_largest_component": bomb_geometry["largest_component"],
            "bomb_second_component": bomb_geometry["second_component"]
        }

        rows.append(row)

        print(
            f"{filename}\n"
            f"  area={geometry['pixel_count']:3d} | "
            f"center=({geometry['center_x']:.2f}, "
            f"{geometry['center_y']:.2f}) | "
            f"bbox={geometry['width']}x{geometry['height']} | "
            f"fill={geometry['fill_ratio']:.3f}\n"
            f"  components={geometry['connected_components']} | "
            f"largest={geometry['largest_component']} | "
            f"second={geometry['second_component']} | "
            f"BOM={bomb_pixels:2d} ({bomb_ratio * 100:.2f}%)"
        )

    df = pd.DataFrame(rows)

    if not df.empty:
        columns = [
            "file",
            "pixel_count",
            "center_x",
            "center_y",
            "bbox_x",
            "bbox_y",
            "width",
            "height",
            "bbox_area",
            "fill_ratio",
            "connected_components",
            "largest_component",
            "second_component",

            "bomb_pixels",
            "bomb_ratio",
            "bomb_center_x",
            "bomb_center_y",
            "bomb_width",
            "bomb_height",
            "bomb_bbox_area",
            "bomb_fill_ratio",
            "bomb_components",
            "bomb_largest_component",
            "bomb_second_component"
        ]

        df = df[columns]
        df.to_csv(csv_name, index=False, encoding="utf-8-sig")

        print(f"\nCSV геометрии сохранён: {csv_name}")

    return df


def print_geometry_summary(name, df):
    """
    Средняя геометрия по всем кадрам.
    """
    if df.empty:
        return

    print("\n" + "-" * 70)
    print(name)
    print("-" * 70)

    print(f"Кадров:                    {len(df)}")
    print(f"Средняя площадь:           {df['pixel_count'].mean():.2f} px")
    print(f"Медиана площади:           {df['pixel_count'].median():.2f} px")
    print(
        f"95% диапазон площади:      "
        f"{df['pixel_count'].quantile(0.025):.2f}-"
        f"{df['pixel_count'].quantile(0.975):.2f}"
    )

    print(f"Средняя ширина:             {df['width'].mean():.2f} px")
    print(f"Средняя высота:             {df['height'].mean():.2f} px")
    print(f"Средний bbox:               {df['bbox_area'].mean():.2f} px")
    print(f"Средний fill:               {df['fill_ratio'].mean():.4f}")

    print(
        f"Среднее connected components:"
        f" {df['connected_components'].mean():.2f}"
    )

    print(
        f"Средняя largest component: "
        f"{df['largest_component'].mean():.2f} px"
    )

    print(
        f"Средняя second component:  "
        f"{df['second_component'].mean():.2f} px"
    )

    print("\nBOM FEATURE:")

    print(
        f"Среднее BOM-пикселей:       "
        f"{df['bomb_pixels'].mean():.2f}"
    )

    print(
        f"Медиана BOM-пикселей:       "
        f"{df['bomb_pixels'].median():.2f}"
    )

    print(
        f"Средняя доля BOM:           "
        f"{df['bomb_ratio'].mean() * 100:.2f}%"
    )

    print(
        f"Средняя ширина BOM:         "
        f"{df['bomb_width'].mean():.2f} px"
    )

    print(
        f"Средняя высота BOM:         "
        f"{df['bomb_height'].mean():.2f} px"
    )

    print(
        f"Средние BOM components:     "
        f"{df['bomb_components'].mean():.2f}"
    )

    print(
        f"Средняя largest BOM:        "
        f"{df['bomb_largest_component'].mean():.2f} px"
    )


def print_geometry_comparison(player_df, bomb_df):
    """
    Сравнение PLAYER против PLAYER+BOM.
    """
    if player_df.empty or bomb_df.empty:
        return

    print("\n" + "=" * 70)
    print("СРАВНЕНИЕ ГЕОМЕТРИИ PLAYER vs PLAYER+BOM")
    print("=" * 70)

    metrics = [
        ("Площадь", "pixel_count"),
        ("Ширина", "width"),
        ("Высота", "height"),
        ("Площадь bbox", "bbox_area"),
        ("Fill", "fill_ratio"),
        ("Connected components", "connected_components"),
        ("Largest component", "largest_component"),
        ("Second component", "second_component"),
        ("BOM pixels", "bomb_pixels"),
        ("BOM ratio", "bomb_ratio"),
        ("BOM width", "bomb_width"),
        ("BOM height", "bomb_height"),
        ("BOM components", "bomb_components"),
        ("BOM largest", "bomb_largest_component")
    ]

    print(
        f"{'Параметр':28s}"
        f"{'PLAYER':>14s}"
        f"{'PLAYER+BOM':>14s}"
        f"{'Разница':>14s}"
    )
    print("-" * 72)

    for label, column in metrics:
        p = player_df[column].mean()
        b = bomb_df[column].mean()
        d = b - p

        if "ratio" in column or column == "fill_ratio":
            print(
                f"{label:28s}"
                f"{p * 100:13.2f}%"
                f"{b * 100:13.2f}%"
                f"{d * 100:13.2f}%"
            )
        else:
            print(
                f"{label:28s}"
                f"{p:14.2f}"
                f"{b:14.2f}"
                f"{d:14.2f}"
            )


def print_bomb_feature_separation(player_df, bomb_df):
    """
    Главное: насколько хорошо BOM-пиксели разделяют два класса.
    """
    if player_df.empty or bomb_df.empty:
        return

    p = player_df["bomb_pixels"].to_numpy()
    b = bomb_df["bomb_pixels"].to_numpy()

    print("\n" + "=" * 70)
    print("РАЗДЕЛЕНИЕ PLAYER / BOM ПО BOM-ПИКСЕЛЯМ")
    print("=" * 70)

    print(
        f"PLAYER:     min={p.min():.0f}, "
        f"median={np.median(p):.0f}, "
        f"mean={p.mean():.2f}, max={p.max():.0f}"
    )

    print(
        f"PLAYER+BOM: min={b.min():.0f}, "
        f"median={np.median(b):.0f}, "
        f"mean={b.mean():.2f}, max={b.max():.0f}"
    )

    print("\nПорог -> False Positive / True Positive")

    for threshold in range(1, 31):
        fp = int(np.sum(p >= threshold))
        tp = int(np.sum(b >= threshold))

        fp_rate = fp / len(p) * 100
        tp_rate = tp / len(b) * 100

        print(
            f"{threshold:2d} -> "
            f"FP {fp:2d}/{len(p)} ({fp_rate:5.1f}%) | "
            f"TP {tp:2d}/{len(b)} ({tp_rate:5.1f}%)"
        )


def make_geometry_visualization(player_df, bomb_df):
    """
    Четыре графика:
      1. площадь по кадрам
      2. fill ratio
      3. BOM pixels
      4. connected components
    """
    if player_df.empty or bomb_df.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    x_player = np.arange(1, len(player_df) + 1)
    x_bomb = np.arange(1, len(bomb_df) + 1)

    axes[0, 0].plot(
        x_player,
        player_df["pixel_count"],
        marker="o",
        label="PLAYER"
    )
    axes[0, 0].plot(
        x_bomb,
        bomb_df["pixel_count"],
        marker="o",
        label="PLAYER+BOM"
    )
    axes[0, 0].set_title("Площадь объекта")
    axes[0, 0].set_xlabel("Кадр")
    axes[0, 0].set_ylabel("Пиксели")
    axes[0, 0].legend()

    axes[0, 1].plot(
        x_player,
        player_df["fill_ratio"],
        marker="o",
        label="PLAYER"
    )
    axes[0, 1].plot(
        x_bomb,
        bomb_df["fill_ratio"],
        marker="o",
        label="PLAYER+BOM"
    )
    axes[0, 1].set_title("Заполнение bounding box")
    axes[0, 1].set_xlabel("Кадр")
    axes[0, 1].set_ylabel("Fill")
    axes[0, 1].legend()

    axes[1, 0].plot(
        x_player,
        player_df["bomb_pixels"],
        marker="o",
        label="PLAYER"
    )
    axes[1, 0].plot(
        x_bomb,
        bomb_df["bomb_pixels"],
        marker="o",
        label="PLAYER+BOM"
    )
    axes[1, 0].set_title("BOM-пиксели")
    axes[1, 0].set_xlabel("Кадр")
    axes[1, 0].set_ylabel("Пиксели")
    axes[1, 0].legend()

    axes[1, 1].plot(
        x_player,
        player_df["connected_components"],
        marker="o",
        label="PLAYER"
    )
    axes[1, 1].plot(
        x_bomb,
        bomb_df["connected_components"],
        marker="o",
        label="PLAYER+BOM"
    )
    axes[1, 1].set_title("Связные компоненты")
    axes[1, 1].set_xlabel("Кадр")
    axes[1, 1].set_ylabel("Количество")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig("player_bomb_geometry.png", dpi=150)
    plt.close()

    print("\nГрафик геометрии сохранён: player_bomb_geometry.png")


def run_geometry_analysis():
    """
    Запускает весь новый анализ после выполнения старого main().
    """
    player_df = analyze_geometry_per_frame(
        PLAYER_FOLDER,
        GEOMETRY_PLAYER_CSV,
        "PLAYER — ГЕОМЕТРИЯ КАЖДОГО КАДРА"
    )

    bomb_df = analyze_geometry_per_frame(
        BOM_FOLDER,
        GEOMETRY_BOMB_CSV,
        "PLAYER+BOM — ГЕОМЕТРИЯ КАЖДОГО КАДРА"
    )

    print_geometry_summary(
        "СРЕДНЯЯ ГЕОМЕТРИЯ PLAYER",
        player_df
    )

    print_geometry_summary(
        "СРЕДНЯЯ ГЕОМЕТРИЯ PLAYER+BOM",
        bomb_df
    )

    print_geometry_comparison(
        player_df,
        bomb_df
    )

    print_bomb_feature_separation(
        player_df,
        bomb_df
    )

    make_geometry_visualization(
        player_df,
        bomb_df
    )

    print("\n" + "=" * 70)
    print("ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ ЗАВЕРШЁН")
    print("=" * 70)
    print(f"PLAYER geometry CSV:    {GEOMETRY_PLAYER_CSV}")
    print(f"PLAYER+BOM geometry CSV: {GEOMETRY_BOMB_CSV}")
    print("Geometry graph:          player_bomb_geometry.png")


# ============================================================================
# ВТОРОЙ ЗАПУСК — только новое дополнение
# ============================================================================
#
# Первый main() выше намеренно НЕ УДАЛЯЛСЯ.
# Поэтому вся старая статистика продолжает работать.
#
# После неё запускается новый геометрический анализ.

if __name__ == "__main__":
    run_geometry_analysis()
