import numpy as np

### ФАЙЛ 1_screener.py
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080

# Область обрезки: X и Y — левый верхний угол области
CROP_X = CROP_Y = 6
CROP_WIDTH = CROP_HEIGHT = 288

SCREENSHOT_COUNT_IN_SECOND = 30 # Количество скриншотов в секунду
SCREENSHOT_COUNT = 2100         # Количество скринов

OUTPUT_FOLDER_1 = "radar2"       # Папка для сохранения
FULL_IMG_NAME = "full"          # Имена файлов (без расширения)
CROP_IMG_NAME = "crop"
UNIQUE_NAMES = True

PNG_COMPRESS_LEVEL = 1          # Уровень сжатия PNG: 0-9. 1 = быстро (файлы больше), 6 = дефолт PIL (медленно)
SAVE_FULL = False               # Сохранять ли полный скрин 1920x1080
GRAB_ONLY_CROP = True           # Если SAVE_FULL = False — захватывать сразу ТОЛЬКО область вырезки (очень быстро)
SAVE_THREADS = 5                # Количество фоновых потоков записи
QUEUE_SIZE = 16                 # Размер очереди (кадров в памяти; каждый ~8 МБ)


### ФАЙЛ 2_subtract.py - Настройки вычитания фона

REFERENCE_MAP_PATH = "map_dust2.png" # Эталонная пустая карта
INPUT_FRAMES_FOLDER = "radar_3_fps" # "radar" Папка с исходными кадрами
OUTPUT_FRAMES_FOLDER = "1_radar_subtracted" # Папка для результатов
# BACKGROUND_RGB = (255, 182, 193) # Пастельно-розовый цвет в формате RGB
# BACKGROUND_RGB = (88,35,35)
BACKGROUND_RGB = (0,0,0)
HSV_TOLERANCE = {'h' : 45, 's': 60,'v': 70,} # Идеально для удаления шума


ANALYSIS_COLOR_PLAYER = "analysis_color_player"
PLAYERS_COLOR = ["blue", "green", "yellow", "orange", "purple"] # цвета игроков
TYPE_PLAYER = ["player", "bomb"] # игрок может быть с бомбой или без


INPUT_COLOR_TEST_FOLDER = OUTPUT_FRAMES_FOLDER
OUTPUT_COLOR_TEST_FOLDER = "12_color_test_track"


PLAYER_COLORS = {
    "BLUE": {
        "player_lo": np.array([99, 38, 143], dtype=np.uint8),
        "player_hi": np.array([102, 127, 255], dtype=np.uint8),
        "bomb_lo":   np.array([101, 115, 165], dtype=np.uint8),
        "bomb_hi":   np.array([101, 116, 177], dtype=np.uint8),
        "bgr":       (237, 200, 132)
    },
    "GREEN": {
        "player_lo": np.array([80, 63, 77], dtype=np.uint8),
        "player_hi": np.array([84, 255, 215], dtype=np.uint8),
        "bomb_lo":   np.array([84, 255, 105], dtype=np.uint8),
        "bomb_hi":   np.array([84, 255, 117], dtype=np.uint8),
        "bgr":       (129, 159, 0)
    },
    "YELLOW": {
        "player_lo": np.array([26, 39, 95], dtype=np.uint8),
        "player_hi": np.array([31, 209, 255], dtype=np.uint8),
        "bomb_lo":   np.array([28, 187, 162], dtype=np.uint8),
        "bomb_hi":   np.array([28, 190, 202], dtype=np.uint8),
        "bgr":       (64, 221, 234)
    },
    "ORANGE": {
        "player_lo": np.array([9, 41, 75], dtype=np.uint8),
        "player_hi": np.array([14, 242, 255], dtype=np.uint8),
        "bomb_lo":   np.array([14, 209, 155], dtype=np.uint8),
        "bomb_hi":   np.array([14, 214, 184], dtype=np.uint8),
        "bgr":       (41, 125, 223)
    },
    "PURPLE": {
        "player_lo": np.array([158, 52, 76], dtype=np.uint8),
        "player_hi": np.array([160, 227, 206], dtype=np.uint8),
        "bomb_lo":   np.array([158, 198, 127], dtype=np.uint8),
        "bomb_hi":   np.array([158, 201, 144], dtype=np.uint8),
        "bgr":       (146, 43, 183)
    }
}

PLAYER_AREA =  {'min': 64, 'max': 81 * 1.15} # размеры игрока с бомбой
BOMB_AREA =  {'min': 87 * 0.95, 'max': 112 * 1.15} # размеры игрока с без бомбы
BOMB_PIXELS_COUNT = {'min': 12 * 0.66, 'max': 27}  # граница для определения бомбы, # граница для определения бомбы
AREA_MIN = 8 # весь шум удаляем
AREA_MAX_DISTANCE = 2 # максимально допустимое расстояние между пикселями игрока которого ищем, всё что дальше отбрасываем






### ФАЙЛ 2_subtract.py - Настройки вычитания фона
# REFERENCE_MAP_PATH = "map_dust2.png"                    # Путь к идеальной пустой карте
# INPUT_FRAMES_FOLDER = OUTPUT_FOLDER_1                   # "radar" Папка с исходными кадрами (где есть игрок)
# OUTPUT_FRAMES_FOLDER_2 = "2_radar_one_point_subtracted" # Папка для сохранения результата (фон удален)
#
# DIFF_THRESHOLD = 0 # Порог чувствительности для разницы (0-255). # Поднял с 0 до 15, чтобы игнорировать микрошум сжатия JPG/PNG
# MORPH_KERNEL_SIZE = 0 # Размер ядра для морфологической очистки маски # ВАЖНО: 0 вызывал ошибку/отсутствие очистки. Ставим 2 или 3.
#
#
#
# # 1. Маска для цветного тела игрока (высокая насыщенность S > 50)
# # Hue (H) от 0 до 179 захватывает все цвета.
# PLAYER_HSV_COLOR_LO = (0, 100, 100)
# PLAYER_HSV_COLOR_HI = (179, 255, 255)
#
# # 2. Маска для белой стрелки (очень яркая, V > 180, но бледная S < 80)
# PLAYER_HSV_BRIGHT_LO = (0, 0, 150)
# PLAYER_HSV_BRIGHT_HI = (179, 80, 255)


# --- Настройки тестового извлечения (Phase 2: Test Extraction) ---
# ФАЙЛ test_extraction.py

# Входная папка (черный фон + игрок)
INPUT_TEST_FOLDER = OUTPUT_FRAMES_FOLDER

# Выходная папка для визуализации
OUTPUT_TEST_FOLDER = "3_radar_one_point_test_masks"

# Идеальный HSV цвет желтого игрока (переведенный в формат OpenCV)
YELLOW_IDEAL_HSV = [25, 220, 247]

# Допуск для поиска идеального ядра (только для стартовой точки)
YELLOW_TOL = (10, 50, 50) # (H, S, V) отклонения

# Широкий диапазон для захвата краев круга (антиалиасинг)
# Захватываем всё, что имеет желтый оттенок и не является черным (V > 50, S > 50)
YELLOW_HSV_LO = (15, 50, 50)
YELLOW_HSV_HI = (35, 255, 255)

# Параметры стрелки (Глобальные для всех игроков)
WHITE_HSV_LO = (0, 0, 180)
WHITE_HSV_HI = (179, 80, 255)

# Минимальная площадь белого блоба, чтобы считаться стрелкой (убрать мусор в 1-2 пикселя)
ARROW_MIN_AREA = 2

# --- Настройки трекинга и предсказания (Phase 4) ---
INPUT_RUN_FOLDER = "radar_one_run"
OUTPUT_RUN_FOLDER = "4_radar_one_run_predicted2"

MAX_JUMP_DIST = 1.5          # (%). Максимальное отклонение для центра игрока
MAX_ARROW_JUMP = 5.0         # (%). Максимальный прыжок стрелки (она движется по дуге, поэтому лимит больше)
MAX_ANGLE_DELTA = 20.0       # (градусы). Максимальный поворот стрелки за 1 кадр
BASE_PLAYER_AREA = 72.0     # Идеальная площадь круга игрока в пикселях
ARROW_SEARCH_RADIUS = 15.0  # Радиус поиска стрелки от идеального центра игрока (в пикселях)

# ==================== Палитра игроков (Phase 5) ====================

# Идеальные HSV цветов (формат OpenCV: H 0-179, S 0-255, V 0-255)
PALETTE: dict[str, tuple[int, int, int]] = {
    "blue":    (100, 112, 237),
    "green":   (84, 255, 153),
    "yellow":  (28, 186, 235),
    "orange":  (14, 209, 222),
    "purple":  (158, 196, 184),
    "red":     (180, 196, 184),  # H=180 ≡ 0: маска строится через переход 0/179
}

# Активные игроки: id → цвет из PALETTE.
# Игрок вышел — удаляем строку. id остальных НЕ меняем (стабильность ID).
ACTIVE_PLAYERS: dict[int, str] = {
    1: "blue",
    2: "green",
    3: "yellow",
    4: "orange",
    5: "purple",
    6: "red",
}

# --- Глобальные допуски (общие для всех цветов) ---
H_TOL = 10          # ±Hue для seed и wide (калибровка жёлтого была ±10)
SEED_SV_DROP = 50   # насколько S/V могут упасть от идеала в ядре
WIDE_SV_MIN = 50    # абсолютный минимум S/V в wide (края/антиалиасинг)

# Стрелка: белый — глобальная маска на кадр, не цвет игрока
WHITE_HSV_LO = (0, 0, 180)
WHITE_HSV_HI = (179, 80, 255)
ARROW_MIN_AREA = 2
ARROW_RIM_TOL = 3.0  # допуск "стрелка лежит на МОЕЙ окружности": |d(блоб, центр) - R| <= tol
                      # (заменила ARROW_SEARCH_RADIUS — проверка сильнее, см. ниже)







# ==================== Палитра игроков (Откалибровано) ====================
PALETTE: dict[str, dict] = {
    # Yellow (файлы 1, 2): H 27-30 -> расширяем до 25-32
    "yellow": {"lo": (25, 100, 100), "hi": (32, 255, 255)},

    # Green (файлы 3, 4): H 78-84 -> расширяем до 76-86
    "green": {"lo": (76, 50, 100), "hi": (86, 255, 255)},

    # Blue (файлы 5, 6): H 99-102 -> расширяем до 97-104
    "blue": {"lo": (97, 40, 100), "hi": (104, 255, 255)},

    # Orange (файлы 7, 8): H 10-15 -> расширяем до 8-17
    "orange": {"lo": (8, 80, 100), "hi": (17, 255, 255)},

    # Purple (файлы 9, 10): H 158-159 -> расширяем до 155-162
    "purple": {"lo": (155, 80, 100), "hi": (162, 255, 255)},
}

# Глобальный допуск по оттенку (Hue)
H_TOL = 80

# Фильтр мусора: реальные игроки 70-78px.
# Ставим допуск с запасом на слияние и шум.
MIN_PLAYER_AREA = 5 # 65
MAX_PLAYER_AREA = 110 # 80

# --- Папки для тестового извлечения (Phase 2) ---
INPUT_SUBTRACTED_FOLDER = "2_radar_one_point_subtracted"
OUTPUT_BRIGHT_MASKS_FOLDER = "6_detected_bright_masks"




# --- Настройки калибровщика ---
INPUT_CALIB_FOLDER = "5_calibration_input"   # Папка, куда положишь 5 картинок
OUTPUT_CALIB_FOLDER = "5_calibration_result" # Папка, куда сохранятся результаты
H_TOL = 10                                 # Фиксированный допуск по Hue (±10)