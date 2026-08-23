import os
import glob
import cv2
import numpy as np
import config


def get_hsv_mask(hsv: np.ndarray, h: int, s: int, v: int, h_tol: int, sv_min: int) -> np.ndarray:
    """Создает HSV маску с учетом перехода цвета для красного (H=0/180)"""
    if h <= 10 or h >= 170:
        lo1 = np.array([0, sv_min, sv_min], np.uint8)
        hi1 = np.array([h_tol, 255, 255], np.uint8)
        lo2 = np.array([180 - h_tol, sv_min, sv_min], np.uint8)
        hi2 = np.array([179, 255, 255], np.uint8)
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, lo1, hi1),
            cv2.inRange(hsv, lo2, hi2)
        )
    else:
        lo = np.array([max(0, h - h_tol), sv_min, sv_min], np.uint8)
        hi = np.array([min(179, h + h_tol), 255, 255], np.uint8)
        mask = cv2.inRange(hsv, lo, hi)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def main():
    input_folder = config.INPUT_CALIB_FOLDER
    output_folder = config.OUTPUT_CALIB_FOLDER

    if not os.path.exists(input_folder):
        print(f"Ошибка: Папка '{input_folder}' не найдена.")
        return

    files = sorted(glob.glob(os.path.join(input_folder, "*.png")))
    if not files:
        print(f"В папке '{input_folder}' нет PNG картинок.")
        return

    os.makedirs(output_folder, exist_ok=True)

    print(f"ЭТАП 1: Анализ {len(files)} картинок...\n")

    core_colors = {}
    images = {}

    for file in files:
        frame = cv2.imread(file)
        if frame is None:
            continue

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 1. Ищем любой не-чёрный пиксель через более надежный threshold
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print(f"  Файл: {os.path.basename(file)} | Внимание: игрок не найден!")
            continue

        # Берем самый большой контур
        largest_contour = max(contours, key=cv2.contourArea)
        area = int(cv2.contourArea(largest_contour))

        # Считаем идеальный цвет из центра масс контура
        M = cv2.moments(largest_contour)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        # Берем 3x3 патч
        patch = hsv[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2]
        mean_color = cv2.mean(patch)[:3]
        h_val, s_val, v_val = int(mean_color[0]), int(mean_color[1]), int(mean_color[2])

        core_colors[file] = (h_val, s_val, v_val)
        images[file] = (frame, hsv)
        print(f"  Файл: {os.path.basename(file)} | Сырая площадь: {area}px | Центр HSV: ({h_val}, {s_val}, {v_val})")

    print("\nЭТАП 2: Подбор нижней границы S и V (WIDE_SV_MIN)...")

    best_params = {}

    for file in files:
        if file not in core_colors:
            continue

        frame, hsv = images[file]
        h, s, v = core_colors[file]

        best_sv_min = 100
        best_area = 0

        # Идем от 100 вниз. Ищем sv_min, который дает МАКСИМАЛЬНУЮ площадь,
        # но при этом маска не сливается с фоном (не превышает 120px).
        for sv_min in range(100, 4, -1):
            mask = get_hsv_mask(hsv, h, s, v, config.H_TOL, sv_min)
            current_area = int(np.count_nonzero(mask))

            # Лимит, чтобы маска не растеклась по фону
            if current_area > 120:
                continue

            if current_area > best_area:
                best_area = current_area
                best_sv_min = sv_min

        best_params[file] = best_sv_min
        print(f"  Цвет {os.path.basename(file)}: Идеальный WIDE_SV_MIN = {best_sv_min} (Площадь маски: {best_area}px)")

    print("\nЭТАП 3: Сохранение визуализации (закрашиваем тёмным цветом)...")

    for file in files:
        if file not in core_colors:
            continue

        frame, hsv = images[file]
        h, s, v = core_colors[file]
        sv_min = best_params[file]

        final_mask = get_hsv_mask(hsv, h, s, v, config.H_TOL, sv_min)

        # Самый "тёмный" цвет, который мы под него подогнали
        dark_hsv = np.uint8([[[h, sv_min, sv_min]]])
        dark_bgr = cv2.cvtColor(dark_hsv, cv2.COLOR_HSV2BGR)[0][0]

        result = frame.copy()
        result[final_mask == 255] = dark_bgr

        out_path = os.path.join(output_folder, os.path.basename(file))
        cv2.imwrite(out_path, result)

    print(f"\nГотово! Результаты сохранены в '{output_folder}'")


if __name__ == "__main__":
    main()