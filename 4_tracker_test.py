import os
import glob
import math
import shutil

# Импорт библиотек для работы с изображениями и математикой
import cv2
import numpy as np
from scipy.optimize import least_squares

# Импорт наших настроек и класса игрока
import config
from models import Player


def save_debug_images(output_folder: str, file: str, player_in_map: np.ndarray, arrows_in_map: np.ndarray,
                      raw_circle_x: float = -1, raw_circle_y: float = -1,
                      raw_arrow_x: float = -1, raw_arrow_y: float = -1,
                      smooth_circle_x: float = -1, smooth_circle_y: float = -1,
                      smooth_arrow_x: float = -1, smooth_arrow_y: float = -1,
                      circle_prev_x: float = -1, circle_prev_y: float = -1,
                      circle_next_x: float = -1, circle_next_y: float = -1):
    """
    Функция для отладочной визуализации.
    Рисует точку на картинке стрелки, объединяет маски игрока и стрелки,
    рисует все точки и линии, сохраняет обе картинки.
    """

    # Локальные переменные цветов в формате BGR (для OpenCV)
    COLOR_RED = (0, 0, 255)  # Сглаженный центр и направление
    COLOR_ORANGE = (0, 165, 255)  # Старое предсказание (с прошлого кадра)
    COLOR_BLUE = (255, 0, 0)  # Новое предсказание (на следующий кадр)
    COLOR_WHITE = (255, 255, 255)  # Сырой центр детектора

    # --- 1. РАБОТА С КАРТИНКОЙ СТРЕЛКИ ---
    # Если детектор нашел стрелку, рисуем на arrows_in_map красную точку
    if raw_arrow_x >= 0:
        cv2.circle(arrows_in_map, (int(raw_arrow_x), int(raw_arrow_y)), 1, COLOR_RED, -1)

    # Сохраняем картинку со стрелкой
    basename = os.path.basename(file)
    name, ext = os.path.splitext(basename)
    arrow_path = os.path.join(output_folder, f"{name}_arrow{ext}")
    cv2.imwrite(arrow_path, arrows_in_map, [cv2.IMWRITE_PNG_COMPRESSION, 1])

    # --- 2. РАБОТА С ОБЪЕДИНЕННОЙ КАРТИНКОЙ ---
    # Объединяем две картинки (игрока и стрелки) в одну аддитивным сложением
    combined_vis = cv2.add(player_in_map, arrows_in_map)

    # Получаем высоту и ширину итоговой картинки (обычно 288x288)
    img_h, img_w = combined_vis.shape[:2]

    # Рисуем "сырой" центр детектора игрока (Белая точка)
    if raw_circle_x >= 0:
        cv2.circle(combined_vis, (int(raw_circle_x), int(raw_circle_y)), 1, COLOR_WHITE, -1)

    # Рисуем сглаженный центр и направление (Красный)
    if smooth_circle_x >= 0 and smooth_arrow_x >= 0:
        # Конвертируем проценты обратно в пиксели для отрисовки
        scx_px = int((smooth_circle_x / 100.0) * img_w)
        scy_px = int((smooth_circle_y / 100.0) * img_h)
        sax_px = int((smooth_arrow_x / 100.0) * img_w)
        say_px = int((smooth_arrow_y / 100.0) * img_h)

        # Вычисляем вектор направления
        dx = sax_px - scx_px
        dy = say_px - scy_px
        dist = math.hypot(dx, dy)

        # Рисуем линию длиной 25px в сторону стрелки
        if dist > 0:
            end_x = int(scx_px + (dx / dist) * 25)
            end_y = int(scy_px + (dy / dist) * 25)
            cv2.line(combined_vis, (scx_px, scy_px), (end_x, end_y), COLOR_RED, 1)

        # Рисуем круг радиусом 8px и точку 1px в сглаженном центре игрока
        cv2.circle(combined_vis, (scx_px, scy_px), 8, COLOR_RED, 1)
        cv2.circle(combined_vis, (scx_px, scy_px), 1, COLOR_RED, -1)

    # Точка старого предсказания (Оранжевая)
    if circle_prev_x >= 0:
        px = int((circle_prev_x / 100.0) * img_w)
        py = int((circle_prev_y / 100.0) * img_h)
        cv2.circle(combined_vis, (px, py), 1, COLOR_ORANGE, -1)

    # Точка нового предсказания (Синяя)
    if circle_next_x >= 0:
        px = int((circle_next_x / 100.0) * img_w)
        py = int((circle_next_y / 100.0) * img_h)
        cv2.circle(combined_vis, (px, py), 1, COLOR_BLUE, -1)

    # Сохраняем итоговую картинку с минимальным сжатием для скорости
    debug_path = os.path.join(output_folder, f"{name}_debug{ext}")
    cv2.imwrite(debug_path, combined_vis, [cv2.IMWRITE_PNG_COMPRESSION, 1])


def fit_circle(mask: np.ndarray) -> tuple[float, float, float] | None:
    """Математическая подгонка идеальной окружности по краевым пикселям маски"""

    # Сглаживаем маску для устранения пиксельной "лесенки"
    blurred = cv2.GaussianBlur(mask, (3, 3), 0)
    _, smooth_mask = cv2.threshold(blurred, 128, 255, cv2.THRESH_BINARY)

    # Ищем контуры на сглаженной маске
    contours, _ = cv2.findContours(smooth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None  # Если контуров нет, выходим

    # Берем самый большой контур (это наш игрок)
    cnt = max(contours, key=cv2.contourArea)
    pts = cnt[:, 0, :].astype(np.float32)  # Массив точек (N, 2)
    c0 = pts.mean(axis=0)  # Начальное приближение центра (центроид масс)

    # Функция ошибки: разница между расстоянием точки до центра и радиусом
    def resid(p):
        cx, cy, r = p
        return np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r

    # Решаем задачу наименьших квадратов с ограничениями радиуса (5.5..8.5)
    sol = least_squares(resid, [c0[0], c0[1], 7.0],
                        bounds=([c0[0] - 10, c0[1] - 10, 5.5], [c0[0] + 10, c0[1] + 10, 8.5]))

    # Возвращаем Cx, Cy, R
    return sol.x[0], sol.x[1], sol.x[2]


def extract_player(
        hsv_img: np.ndarray,
        color_hsv: list[int],
        color_tol: tuple[int, int, int]
        ) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Выделяет маску круга игрока и возвращает его сырой центр (Cx, Cy)"""
    h, w = hsv_img.shape[:2] # Извлекает высоту и ширину из трёхмерного массива изображения

    # 1. Ищем идеальное ядро (строгий HSV диапазон)
    lo_h = max(0, color_hsv[0] - color_tol[0])
    lo_s = max(0, color_hsv[1] - color_tol[1])
    lo_v = max(0, color_hsv[2] - color_tol[2])
    seed_lo = np.array([lo_h, lo_s, lo_v], np.uint8)

    hi_h = min(179, color_hsv[0] + color_tol[0])
    hi_s = min(255, color_hsv[1] + color_tol[1])
    hi_v = min(255, color_hsv[2] + color_tol[2])
    seed_hi = np.array([hi_h, hi_s, hi_v], np.uint8)

    # Создаем маску ядра и ищем в ней связные компоненты
    seed_mask = cv2.inRange(hsv_img, seed_lo, seed_hi)
    num_labels_seed, labels_seed, stats_seed, _ = cv2.connectedComponentsWithStats(seed_mask, 8)
    if num_labels_seed <= 1:
        return np.zeros((h, w), np.uint8), None  # Ядро не найдено

    # Индекс самого большого кластера идеальных пикселей
    largest_label = 1 + np.argmax(stats_seed[1:, cv2.CC_STAT_AREA])

    # 2. Строим широкую маску (захватываем края/антиалиасинг)
    wide_mask = cv2.inRange(hsv_img, config.YELLOW_HSV_LO, config.YELLOW_HSV_HI)
    num_labels_wide, labels_wide, _, _ = cv2.connectedComponentsWithStats(wide_mask, 8)

    # Создаем пустую маску игрока
    player_mask = np.zeros((h, w), np.uint8)

    # Находим координаты любого пикселя из ядра
    ys, xs = np.where(labels_seed == largest_label)
    if len(xs) == 0:
        return np.zeros((h, w), np.uint8), None

    cx_seed, cy_seed = xs[0], ys[0]

    # Оставляем только тот широкий блоб, в который попадает наше ядро
    label_at_seed = labels_wide[cy_seed, cx_seed]
    if label_at_seed != 0:
        player_mask[labels_wide == label_at_seed] = 255

    # Морфологическое закрытие для удаления мелких дырок внутри маски
    kernel = np.ones((3, 3), np.uint8)
    player_mask = cv2.morphologyEx(player_mask, cv2.MORPH_CLOSE, kernel)

    # 3. Ищем идеальный математический центр
    fit_result = fit_circle(player_mask)
    if fit_result is None:
        return player_mask, None

    return player_mask, (fit_result[0], fit_result[1])


def extract_arrows(hsv_img: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float, int]], np.ndarray]:
    """Ищет все белые стрелки на картинке. Возвращает визуализацию, список (cx, cy, label_idx) и матрицу меток"""

    # Бинаризация по белому цвету
    white_mask = cv2.inRange(hsv_img, config.WHITE_HSV_LO, config.WHITE_HSV_HI)

    # Морфологическое закрытие для склейки рваных краев стрелки
    kernel = np.ones((3, 3), np.uint8)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

    # --- СОЗДАЕМ КАРТИНКУ С ТЕМНО-ЗЕЛЕНЫМ ФОНОМ ---
    arrows_img = np.full(hsv_img.shape, (0, 50, 0), np.uint8)
    arrows_img[white_mask == 255] = (255, 255, 255)

    # Ищем отдельные блобы (стрелки)
    # Нам нужны labels, чтобы потом вытащить пиксели конкретной стрелки
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(white_mask, 8)
    centers = []

    # Фильтруем блобы по минимальной площади
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= config.ARROW_MIN_AREA:
            cx, cy = centroids[i]
            # Возвращаем центр и индекс (label) этого блоба
            centers.append((float(cx), float(cy), i))

    return arrows_img, centers, labels


def main():
    """Главный цикл обработки кадров"""

    # Папки ввода и вывода из конфига
    input_folder = config.INPUT_RUN_FOLDER
    output_folder = config.OUTPUT_RUN_FOLDER

    # Проверка существования входной папки
    if not os.path.exists(input_folder):
        print(f"Ошибка: Папка '{input_folder}' не найдена.")
        return

    # Очистка старой папки вывода и создание новой
    if os.path.exists(output_folder):
        try:
            shutil.rmtree(output_folder)
        except PermissionError:
            print(
                f"Внимание: Не удалось удалить папку '{output_folder}' (она открыта в другой программе). Старые файлы будут перезаписаны.")
    os.makedirs(output_folder, exist_ok=True)

    # Получаем список всех PNG файлов
    files = sorted(glob.glob(os.path.join(input_folder, "*.png")))
    print(f"Найдено кадров для обработки: {len(files)}\n")

    # Инициализируем нашего игрока (карта 288x288)
    player = Player(id=1, map_w=config.CROP_WIDTH, map_h=config.CROP_HEIGHT)

    # Проходим по каждому кадру
    for file in files:
        # Читаем картинку
        frame = cv2.imread(file)
        if frame is None:
            continue

        # Переводим в HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Детектируем игрока и стрелки (теперь получаем еще и labels!)
        player_mask, player_center = extract_player(hsv, config.YELLOW_IDEAL_HSV, config.YELLOW_TOL)
        arrows_in_map, all_arrow_centers, arrow_labels = extract_arrows(hsv)

        # Создаем пустую картинку и накладываем на нее оригинальные пиксели маски игрока
        player_in_map = np.zeros_like(frame)
        player_in_map[player_mask == 255] = frame[player_mask == 255]

        # Запоминаем предсказание с прошлого кадра (для отрисовки)
        prev_px = player.circle_prev_x
        prev_py = player.circle_prev_y

        # Если детектор нашел круг игрока
        if player_center is not None:
            raw_circle_x, raw_circle_y = player_center

            # Считаем площадь маски игрока в пикселях
            player_area = int(np.count_nonzero(player_mask))

            # Определяем точку, откуда будем искать стрелку
            # Если игрок уже инициализирован, ищем от СГЛАЖЕННОГО центра (в пикселях)
            if player._is_initialized:
                search_cx = (player.circle_smoothed_x / 100.0) * config.CROP_WIDTH
                search_cy = (player.circle_smoothed_y / 100.0) * config.CROP_HEIGHT
            else:
                # Иначе от сырого центра
                search_cx, search_cy = raw_circle_x, raw_circle_y

            # Ищем стрелку строго в радиусе ARROW_SEARCH_RADIUS от идеального центра
            best_arrow = None
            min_dist = config.ARROW_SEARCH_RADIUS
            best_label = -1

            for cx, cy, label_idx in all_arrow_centers:
                d = math.hypot(cx - search_cx, cy - search_cy)
                if d <= min_dist:
                    min_dist = d
                    best_arrow = (cx, cy)
                    best_label = label_idx

            # Инициализируем переменные для стрелки
            raw_arrow_x, raw_arrow_y = -1.0, -1.0

            # Если стрелка найдена в радиусе
            if best_arrow is not None:
                # --- ПОИСК 3 САМЫХ ДАЛЬНИХ ТОЧЕК (КОНЧИКА СТРЕЛКИ) ---
                # Получаем все пиксели найденной стрелки по её метке (best_label)
                ys, xs = np.where(arrow_labels == best_label)

                if len(xs) > 0:
                    # Считаем расстояние от каждого пикселя стрелки до центра игрока
                    dists = np.hypot(xs - search_cx, ys - search_cy)

                    # Находим индексы 3 самых удаленных точек (сортируем по возрастанию, берем последние 3)
                    # Если точек меньше 3, берет сколько есть (функция slice безопасна)
                    top3_indices = np.argsort(dists)[-3:]

                    top3_xs = xs[top3_indices]
                    top3_ys = ys[top3_indices]
                    top3_dists = dists[top3_indices]

                    total_weight = np.sum(top3_dists)
                    if total_weight > 0:
                        # Взвешенный центр кончика (вес = дистанция, чем дальше - тем больше вес)
                        raw_arrow_x = np.sum(top3_xs * top3_dists) / total_weight
                        raw_arrow_y = np.sum(top3_ys * top3_dists) / total_weight
                    else:
                        raw_arrow_x, raw_arrow_y = best_arrow
                else:
                    raw_arrow_x, raw_arrow_y = best_arrow

                # Обновляем игрока с найденным кончиком стрелки
                player.update(raw_circle_x, raw_circle_y, player_area, raw_arrow_x, raw_arrow_y)
            else:
                # Если стрелка потеряна — передаем -1.0, -1.0 (триггерим 100% предсказание)
                player.update(raw_circle_x, raw_circle_y, player_area, -1.0, -1.0)

            # Выводим в консоль текущее состояние игрока
            print(player)

            # Сохраняем отладочные картинки (вся логика отрисовки внутри функции!)
            save_debug_images(
                output_folder, file, player_in_map, arrows_in_map,
                raw_circle_x, raw_circle_y,
                raw_arrow_x, raw_arrow_y,
                player.circle_smoothed_x, player.circle_smoothed_y,
                player.arrow_smoothed_x, player.arrow_smoothed_y,
                prev_px, prev_py, player.circle_next_x, player.circle_next_y
            )
        else:
            # Если игрок вовсе не найден на кадре, всё равно сохраняем картинку со стрелками
            save_debug_images(output_folder, file, player_in_map, arrows_in_map)

    print(f"\nГотово! Результаты сохранены в: {output_folder}")


if __name__ == "__main__":
    main()