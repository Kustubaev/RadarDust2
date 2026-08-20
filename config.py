# Размер полного скриншота
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080

# Область обрезки: X и Y — левый верхний угол области
CROP_X = 6
CROP_Y = 6
CROP_WIDTH = 288
CROP_HEIGHT = 288

# Интервал между скриншотами (мс)
SCREENSHOT_INTERVAL_MS = 33

# Количество скринов
SCREENSHOT_COUNT = 400


# Папка для сохранения
OUTPUT_FOLDER = "radar"

# Имена файлов (без расширения)
FULL_IMG_NAME = "full"
CROP_IMG_NAME = "crop"

UNIQUE_NAMES = True

# --- Настройки производительности ---

# Уровень сжатия PNG: 0-9. 1 = быстро (файлы больше), 6 = дефолт PIL (медленно)
PNG_COMPRESS_LEVEL = 1

# Сохранять ли полный скрин 1920x1080
SAVE_FULL = False

# Если SAVE_FULL = False — захватывать сразу ТОЛЬКО область вырезки (очень быстро)
GRAB_ONLY_CROP = True

# Количество фоновых потоков записи
SAVE_THREADS = 3

# Размер очереди (кадров в памяти; каждый ~8 МБ)
QUEUE_SIZE = 16