import os
import glob
import cv2
import numpy as np
import config


def draw_info_table(img: np.ndarray, found_areas: dict):
    """Рисует таблицу с площадями в правом верхнем углу"""
    h, w = img.shape[:2]
    x_start = w - 100
    y_start = 20
    line_height = 18

    color_order = ["green", "blue", "yellow", "orange", "purple"]

    for color_name in color_order:
        if color_name in found_areas:
            text = f"{color_name}: {found_areas[color_name]}px"
            h_val = (config.PALETTE[color_name]["lo"][0] + config.PALETTE[color_name]["hi"][0]) // 2
            bright_hsv = np.uint8([[[h_val, 255, 255]]])
            text_color = [int(c) for c in cv2.cvtColor(bright_hsv, cv2.COLOR_HSV2BGR)[0][0]]
        else:
            text = f"{color_name}: X"
            text_color = [100, 100, 100]

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(img, (x_start - 5, y_start - th - 2), (x_start + tw + 5, y_start + 4), (0, 0, 0), -1)
        cv2.putText(img, text, (x_start, y_start), cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1, cv2.LINE_AA)
        y_start += line_height


def main():
    input_folder = config.INPUT_SUBTRACTED_FOLDER
    output_folder = config.OUTPUT_BRIGHT_MASKS_FOLDER

    if not os.path.exists(input_folder):
        print(f"Ошибка: Папка '{input_folder}' не найдена.")
        return

    files = sorted(glob.glob(os.path.join(input_folder, "*.png")))
    if not files:
        print(f"В папке '{input_folder}' нет картинок.")
        return

    os.makedirs(output_folder, exist_ok=True)
    print(f"Начинаем обработку {len(files)} кадров...\n")

    total_frames = 0
    total_errors = 0

    for file in files:
        frame = cv2.imread(file)
        if frame is None:
            continue

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        result_img = np.zeros_like(frame)
        found_players = []
        current_frame_duplicates = 0

        for color_name, bounds in config.PALETTE.items():

            # --- ПРЯМАЯ МАСКА ИЗ КОНФИГА ---
            lo = np.array(bounds["lo"], np.uint8)
            hi = np.array(bounds["hi"], np.uint8)

            # Прямая маска по широким границам
            mask = cv2.inRange(hsv, lo, hi)

            # Морфология для заполнения микродыр внутри круга
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            if np.any(mask > 0):
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
                valid_blobs = []

                for i in range(1, num_labels):
                    area = int(stats[i, cv2.CC_STAT_AREA])
                    if area < config.MIN_PLAYER_AREA or area > config.MAX_PLAYER_AREA:
                        continue
                    valid_blobs.append((i, area))

                if len(valid_blobs) > 1:
                    current_frame_duplicates += len(valid_blobs) - 1

                if valid_blobs:
                    best_blob_idx, best_area = max(valid_blobs, key=lambda x: x[1])
                    found_players.append((color_name, best_area))

                    h_val = (bounds["lo"][0] + bounds["hi"][0]) // 2
                    bright_hsv = np.uint8([[[h_val, 255, 255]]])
                    bright_bgr = cv2.cvtColor(bright_hsv, cv2.COLOR_HSV2BGR)[0][0]
                    result_img[labels == best_blob_idx] = bright_bgr

        total_frames += 1
        total_errors += current_frame_duplicates

        found_areas = dict(found_players)
        # draw_info_table(result_img, found_areas)

        filename = os.path.basename(file)
        if found_players:
            players_str = ", ".join([f"{c.capitalize()}: {a}px" for c, a in found_players])
            dup_str = f" | ⚠ Ошибок дубликатов: {current_frame_duplicates}" if current_frame_duplicates > 0 else ""
            print(f"Файл: {filename} | Найдено: {players_str}{dup_str}")
        else:
            print(f"Файл: {filename} | Найдено: 0 игроков")

        out_path = os.path.join(output_folder, filename)
        cv2.imwrite(out_path, result_img, [cv2.IMWRITE_PNG_COMPRESSION, 1])

    print(f"\n=================================================")
    print(f"Готово! Обработано кадров: {total_frames}")
    print(f"Всего ошибок (лишних дубликатов): {total_errors}")
    print(f"Результаты сохранены в '{output_folder}'")


if __name__ == "__main__":
    main()