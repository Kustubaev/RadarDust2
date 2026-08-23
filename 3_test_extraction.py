import os
import glob
import math
import shutil

import cv2
import numpy as np
from scipy.optimize import least_squares

import config
from models import Player  # <-- ИМПОРТИРУЕМ КЛАСС ИЗ НОВОГО ФАЙЛА


def save_debug_images(output_folder: str, file: str, player_vis: np.ndarray, arrows_vis: np.ndarray,
                      raw_cx: float = -1, raw_cy: float = -1, raw_ax: float = -1, raw_ay: float = -1):
    """
    Объединяет игрока и стрелку в одну картинку и рисует отладочную графику:
    - Точки в центрах игрока и стрелки
    - Красный круг радиусом 8px вокруг игрока
    - Красную линию длиной 25px от центра игрока в сторону стрелки
    """
    # Объединяем две картинки в одну (игрок + стрелка)
    combined_vis = cv2.add(player_vis, arrows_vis)

    # Рисуем графику, только если переданы валидные координаты
    if raw_cx >= 0 and raw_ax >= 0:
        # Вычисляем вектор направления
        dx = raw_ax - raw_cx
        dy = raw_ay - raw_cy
        dist = math.hypot(dx, dy)

        # Прямая длиной 25px от центра игрока в сторону стрелки
        if dist > 0:
            end_x = int(raw_cx + (dx / dist) * 25)
            end_y = int(raw_cy + (dy / dist) * 25)
            cv2.line(combined_vis, (int(raw_cx), int(raw_cy)), (end_x, end_y), (0, 0, 255), 1)

        # Обводим круг радиусом 8px
        cv2.circle(combined_vis, (int(raw_cx), int(raw_cy)), 8, (0, 0, 255), 1)

        # Точка в центре игрока
        cv2.circle(combined_vis, (int(raw_cx), int(raw_cy)), 1, (0, 0, 255), -1)

        # Точка в центре стрелки
        cv2.circle(combined_vis, (int(raw_ax), int(raw_ay)), 2, (0, 0, 255), -1)

    # Сохраняем итоговую картинку
    basename = os.path.basename(file)
    name, ext = os.path.splitext(basename)
    debug_path = os.path.join(output_folder, f"{name}_debug{ext}")
    cv2.imwrite(debug_path, combined_vis, [cv2.IMWRITE_PNG_COMPRESSION, 1])


def fit_circle(mask: np.ndarray) -> tuple[float, float, float] | None:
    """Ищет идеальный центр (Cx, Cy) и радиус (R) по краевым пикселям маски."""
    blurred = cv2.GaussianBlur(mask, (3, 3), 0)
    _, smooth_mask = cv2.threshold(blurred, 128, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(smooth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)
    pts = cnt[:, 0, :].astype(np.float32)

    c0 = pts.mean(axis=0)

    def resid(p):
        cx, cy, r = p
        return np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r

    sol = least_squares(
        resid,
        [c0[0], c0[1], 7.0],
        bounds=([c0[0] - 10, c0[1] - 10, 5.5], [c0[0] + 10, c0[1] + 10, 8.5])
    )

    return sol.x[0], sol.x[1], sol.x[2]


def extract_player(hsv_img: np.ndarray) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Выделяет маску игрока и возвращает его сырой центр (Cx, Cy)"""
    h, w = hsv_img.shape[:2]

    # 1. Поиск идеального ядра
    lo_h = max(0, config.YELLOW_IDEAL_HSV[0] - config.YELLOW_TOL[0])
    lo_s = max(0, config.YELLOW_IDEAL_HSV[1] - config.YELLOW_TOL[1])
    lo_v = max(0, config.YELLOW_IDEAL_HSV[2] - config.YELLOW_TOL[2])
    seed_lo = np.array([lo_h, lo_s, lo_v], np.uint8)

    hi_h = min(179, config.YELLOW_IDEAL_HSV[0] + config.YELLOW_TOL[0])
    hi_s = min(255, config.YELLOW_IDEAL_HSV[1] + config.YELLOW_TOL[1])
    hi_v = min(255, config.YELLOW_IDEAL_HSV[2] + config.YELLOW_TOL[2])
    seed_hi = np.array([hi_h, hi_s, hi_v], np.uint8)

    seed_mask = cv2.inRange(hsv_img, seed_lo, seed_hi)
    num_labels_seed, labels_seed, stats_seed, _ = cv2.connectedComponentsWithStats(seed_mask, 8)

    if num_labels_seed <= 1:
        return np.zeros((h, w), np.uint8), None

    largest_label = 1 + np.argmax(stats_seed[1:, cv2.CC_STAT_AREA])

    # 2. Построение широкой маски
    wide_mask = cv2.inRange(hsv_img, config.YELLOW_HSV_LO, config.YELLOW_HSV_HI)
    num_labels_wide, labels_wide, _, _ = cv2.connectedComponentsWithStats(wide_mask, 8)

    player_mask = np.zeros((h, w), np.uint8)
    ys, xs = np.where(labels_seed == largest_label)
    if len(xs) == 0:
        return np.zeros((h, w), np.uint8), None

    cx_seed, cy_seed = xs[0], ys[0]

    label_at_seed = labels_wide[cy_seed, cx_seed]
    if label_at_seed != 0:
        player_mask[labels_wide == label_at_seed] = 255

    kernel = np.ones((3, 3), np.uint8)
    player_mask = cv2.morphologyEx(player_mask, cv2.MORPH_CLOSE, kernel)

    # 3. ПОИСК ИДЕАЛЬНОГО ЦЕНТРА
    fit_result = fit_circle(player_mask)
    if fit_result is None:
        return player_mask, None

    return player_mask, (fit_result[0], fit_result[1])


def extract_arrows(hsv_img: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Ищет все белые стрелки на картинке."""
    white_mask = cv2.inRange(hsv_img, config.WHITE_HSV_LO, config.WHITE_HSV_HI)

    kernel = np.ones((3, 3), np.uint8)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
    white_mask = cv2.dilate(white_mask, kernel, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(white_mask, 8)

    arrows_img = cv2.cvtColor(white_mask, cv2.COLOR_GRAY2BGR)
    centers = []

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= config.ARROW_MIN_AREA:
            cx, cy = centroids[i]
            centers.append((float(cx), float(cy)))

    return arrows_img, centers


def main():
    input_folder = config.INPUT_TEST_FOLDER
    output_folder = config.OUTPUT_TEST_FOLDER

    if not os.path.exists(input_folder):
        print(f"Ошибка: Папка '{input_folder}' не найдена.")
        return

    # Если папка существует — удаляем её со всем старым содержимым,
    # чтобы при каждом запуске писать картинки в чистую папку.
    if os.path.exists(output_folder):
        shutil.rmtree(output_folder)
    os.makedirs(output_folder)
    files = sorted(glob.glob(os.path.join(input_folder, "*.png")))
    print(f"Найдено кадров для обработки: {len(files)}\n")

    # Инициализируем нашего игрока
    player = Player(id=1, map_w=288.0, map_h=288.0)

    for file in files:
        frame = cv2.imread(file)
        if frame is None:
            continue

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # --- ОБРАБОТКА ИГРОКА И СТРЕЛКИ ---
        player_mask, player_center = extract_player(hsv)
        arrows_vis, arrow_centers = extract_arrows(hsv)

        # --- ВИЗУАЛИЗАЦИЯ ---
        player_vis = np.zeros_like(frame)
        player_vis[player_mask == 255] = frame[player_mask == 255]

        if player_center is not None and len(arrow_centers) > 0:
            raw_cx, raw_cy = player_center

            # Ищем ближайшую стрелку
            closest_arrow = min(arrow_centers, key=lambda p: math.hypot(p[0] - raw_cx, p[1] - raw_cy))
            raw_ax, raw_ay = closest_arrow

            # Проверяем, что стрелка рядом
            if math.hypot(raw_ax - raw_cx, raw_ay - raw_cy) < 16.0:
                # Обновляем состояние игрока
                player.update(raw_cx, raw_cy, raw_ax, raw_ay)

                # Вывод в консоль
                print(player)

                # --- СОХРАНЕНИЕ (с отладочной графикой) ---
                # Закомментируй строку ниже, чтобы отключить сохранение картинок
                save_debug_images(output_folder, file, player_vis, arrows_vis, raw_cx, raw_cy, raw_ax, raw_ay)
            else:
                # Если стрелка слишком далеко, сохраняем просто чистые маски без графики
                save_debug_images(output_folder, file, player_vis, arrows_vis)
        else:
            # Если игрок или стрелка не найдены, всё равно сохраняем то, что есть
            save_debug_images(output_folder, file, player_vis, arrows_vis)

    print(f"\nГотово! Результаты сохранены в: {output_folder}")


if __name__ == "__main__":
    main()