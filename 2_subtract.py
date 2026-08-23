import os
import glob
import time

import cv2
import numpy as np
import mss

import config


def get_frames_from_disk():
    input_folder = config.INPUT_FRAMES_FOLDER
    if not os.path.exists(input_folder):
        print(f"Ошибка: Папка '{input_folder}' не найдена.")
        return

    files = sorted(glob.glob(os.path.join(input_folder, "*.png")))
    print(f"Найдено кадров для обработки: {len(files)}")

    for file in files:
        frame = cv2.imread(file)
        if frame is not None:
            yield os.path.basename(file), frame


def get_frames_from_ram():
    pass


def subtract_background(background: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """
    Строгое вычитание фона с использованием HSV.
    Отсекает "дымку" (высветление), оставляя только цветного игрока и белую стрелку.
    """
    # 1. Получаем абсолютную разницу между кадром и эталоном
    diff = cv2.absdiff(frame, background)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # 2. Бинаризация разницы
    _, diff_mask = cv2.threshold(
        gray_diff,
        config.DIFF_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    # 3. === НОВАЯ ЧАСТЬ: СТРОГАЯ HSV МАСКА ===
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Маска 1: Цветные пиксели (тело игрока разных цветов)
    color_mask = cv2.inRange(hsv, config.PLAYER_HSV_COLOR_LO, config.PLAYER_HSV_COLOR_HI)

    # Маска 2: Очень яркие пиксели (белая стрелка)
    bright_mask = cv2.inRange(hsv, config.PLAYER_HSV_BRIGHT_LO, config.PLAYER_HSV_BRIGHT_HI)

    # Объединяем обе маски (разрешаем И цвет, И яркость)
    hsv_mask = cv2.bitwise_or(color_mask, bright_mask)

    # 4. === ГЛАВНАЯ МАГИЯ: ПЕРЕСЕЧЕНИЕ МАСКОВ ===
    # Оставляем только те пиксели, которые И изменились относительно фона,
    # И подходят под строгие HSV-критерии игрока.
    # Дымка отпадает, так как она недостаточно яркая и недостаточно насыщенная.
    strict_mask = cv2.bitwise_and(diff_mask, hsv_mask)

    # 5. Морфологические операции для очистки маски от мелкого шума
    kernel_size = max(1, config.MORPH_KERNEL_SIZE)  # Защита от 0
    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    strict_mask = cv2.morphologyEx(strict_mask, cv2.MORPH_OPEN, kernel)
    strict_mask = cv2.morphologyEx(strict_mask, cv2.MORPH_CLOSE, kernel)

    # 6. Накладываем строгую маску на оригинальный кадр
    result = cv2.bitwise_and(frame, frame, mask=strict_mask)

    return result


def main():
    if not os.path.exists(config.REFERENCE_MAP_PATH):
        print(f"Ошибка: Эталонная карта '{config.REFERENCE_MAP_PATH}' не найдена.")
        return

    background = cv2.imread(config.REFERENCE_MAP_PATH)
    print(f"Загружена эталонная карта: {config.REFERENCE_MAP_PATH} (размер: {background.shape})")

    os.makedirs(config.OUTPUT_FRAMES_FOLDER, exist_ok=True)

    frames_generator = get_frames_from_disk()

    processed_count = 0
    for filename, frame in frames_generator:
        if frame.shape != background.shape:
            print(f"Ошибка: Размер кадра {frame.shape} не совпадает с фоном {background.shape}!")
            break

        result_frame = subtract_background(background, frame)

        output_path = os.path.join(config.OUTPUT_FRAMES_FOLDER, filename)
        cv2.imwrite(output_path, result_frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        processed_count += 1
        if processed_count % 20 == 0:
            print(f"Обработано {processed_count} кадров...")

    print(f"\nГотово! Успешно обработано и сохранено: {processed_count} кадров.")
    print(f"Результаты лежат в папке: {config.OUTPUT_FRAMES_FOLDER}")


if __name__ == "__main__":
    main()