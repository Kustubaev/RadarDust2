import os
import glob
import cv2
import numpy as np
import config


def subtract_colors(background, frame):
    # True там, где пиксель отличается хотя бы в одном канале
    different = np.any(frame != background, axis=2)

    # Заполняем результат пастельно-розовым
    result = np.full(frame.shape, config.BACKGROUND_RGB[::-1], dtype=np.uint8)

    # Возвращаем оригинальные цвета там, где есть отличие
    result[different] = frame[different]

    return result


def main():
    if not os.path.exists(config.REFERENCE_MAP_PATH):
        print(f"Ошибка: карта '{config.REFERENCE_MAP_PATH}' не найдена.")
        return

    background = cv2.imread(config.REFERENCE_MAP_PATH)
    if background is None:
        print(f"Ошибка: не удалось загрузить '{config.REFERENCE_MAP_PATH}'.")
        return

    os.makedirs(config.OUTPUT_FRAMES_FOLDER, exist_ok=True)

    files = sorted(glob.glob(os.path.join(config.INPUT_FRAMES_FOLDER, "*.png")))
    print(f"Найдено кадров: {len(files)}")

    processed = 0

    for file_path in files:
        frame = cv2.imread(file_path)

        if frame is None:
            print(f"Ошибка чтения: {file_path}")
            continue

        if frame.shape != background.shape:
            print(f"Размер не совпадает: {file_path}")
            continue

        result = subtract_colors(background, frame)
        filename = os.path.basename(file_path)
        output_path = os.path.join(config.OUTPUT_FRAMES_FOLDER, filename)

        cv2.imwrite(output_path, result, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        processed += 1
        if processed % 20 == 0:
            print(f"Обработано: {processed}")

    print(f"Готово! Обработано кадров: {processed}")
    print(f"Результаты: {config.OUTPUT_FRAMES_FOLDER}")


if __name__ == "__main__":
    main()
