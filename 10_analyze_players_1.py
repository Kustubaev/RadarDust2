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
CORE_MASS = 0.50 # Доля данных для узкого "ядра"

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
    df.to_csv(filename, index=False, encoding="utf-8-sig")

    print(f"\nCSV сохранён: {filename}")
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