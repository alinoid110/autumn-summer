import cv2
import numpy as np
import sys
import os

def create_mask(hsv_img, lower_hue, upper_hue):
    """
    Создаёт маску для пикселей в заданном диапазоне тона (H)
    с учётом возможного перехода через 0 в HSV
    """
    # выделяем канал тона (Hue)
    hue = hsv_img[:, :, 0].astype(np.float32)
    
    # если диапазон не пересекает 0
    if lower_hue <= upper_hue:
        mask = (hue >= lower_hue) & (hue <= upper_hue)
    else:
        # диапазон пересекает 0 (например, от 170 до 20)
        mask = (hue >= lower_hue) | (hue <= upper_hue)
    
    return mask.astype(np.uint8) * 255

def map_hue(hue_value, src_range, dst_range):
    """
    Преобразует значение тона из исходного диапазона в целевой
    с линейной интерполяцией
    """
    src_low, src_high = src_range
    dst_low, dst_high = dst_range
    
    # обрабатываем случай, когда диапазон пересекает 0
    if src_low <= src_high:
        # обычный случай
        if hue_value < src_low or hue_value > src_high:
            return hue_value
        # линейное отображение
        t = (hue_value - src_low) / (src_high - src_low)
        return dst_low + t * (dst_high - dst_low)
    else:
        # диапазон через 0: например [350, 30]
        if hue_value >= src_low:
            t = (hue_value - src_low) / (360 - src_low)
            return dst_low + t * (dst_high - dst_low)
        else:  # hue_value <= src_high
            t = hue_value / src_high
            return dst_low + t * (dst_high - dst_low)

def transform_season(input_path, output_path, direction):
    """
    Основная функция преобразования сезона
    direction: 'to_summer' (осень→лето) или 'to_autumn' (лето→осень)
    """
    # читаем изображение
    img = cv2.imread(input_path)
    if img is None:
        print(f"Ошибка: не удалось прочитать {input_path}")
        return False
    
    # конвертируем BGR -> HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    
    # определяем диапазоны тонов (H в OpenCV от 0 до 179, а не 360)
    # зелёный: ~80-140° в 360-градусной шкале -> 40-70 в OpenCV
    # жёлто-оранжевый: ~20-60° -> 10-30 в OpenCV
    # красный может быть ~0-10 и 160-179
    
    if direction == 'to_autumn':
        # лето -> осень: зелёный -> жёлтый/оранжевый
        src_range = (40, 70)      # зелёные тона (OpenCV шкала)
        dst_range = (10, 30)      # жёлто-оранжевые
        # также можно добавить немного красного для разнообразия
        secondary_dst = (0, 5)     # красные оттенки
        print("Преобразование: ЛЕТО -> ОСЕНЬ")
    else:  # to_summer
        # осень -> лето: жёлтый/оранжевый/красный -> зелёный
        src_range = (0, 30)        # жёлто-оранжево-красные
        dst_range = (50, 70)       # зелёные
        secondary_dst = None
        print("Преобразование: ОСЕНЬ -> ЛЕТО")
    
    # создаём маску для листвы (пиксели в исходном диапазоне)
    mask = create_mask(hsv, src_range[0], src_range[1])
    
    # если есть второй диапазон (для осени добавим красные оттенки)
    if direction == 'to_autumn':
        mask_red = create_mask(hsv, 160, 179)  # красные тона
        mask = cv2.bitwise_or(mask, mask_red)
    
    # применяем преобразование тона к каждому пикселю
    h_channel = hsv[:, :, 0].copy()
    rows, cols = h_channel.shape
    
    for i in range(rows):
        for j in range(cols):
            if mask[i, j] > 0:
                # преобразуем тон
                old_h = h_channel[i, j]
                
                # для осени добавим случайный выбор между основным и красным диапазоном
                if direction == 'to_autumn' and np.random.random() < 0.3:
                    # иногда делаем красные листья
                    dst = (0, 5)
                    new_h = dst[0] + np.random.random() * (dst[1] - dst[0])
                else:
                    # основное преобразование
                    new_h = map_hue(old_h, src_range, dst_range)
                
                h_channel[i, j] = np.clip(new_h, 0, 179)
    
    # обновляем канал тона
    hsv[:, :, 0] = h_channel
    
    # небольшая коррекция насыщенности для более ярких цветов
    if direction == 'to_autumn':
        # осенью цвета насыщеннее
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.2, 0, 255)
    else:
        # летом можно чуть увеличить яркость
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.1, 0, 255)
    
    # конвертируем обратно в BGR
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    # сохраняем результат
    cv2.imwrite(output_path, result)
    print(f"Готово: {output_path}")
    return True

def main():
    # имена файлов по заданию
    summer_input = "Photo1.jpg"   # исходный летний пейзаж
    autumn_input = "Photo2.jpg"   # исходный осенний пейзаж
    
    # проверяем наличие файлов
    if not os.path.exists(summer_input):
        print(f"Предупреждение: {summer_input} не найден")
        summer_input = input("Введите путь к летнему фото: ").strip()
    
    if not os.path.exists(autumn_input):
        print(f"Предупреждение: {autumn_input} не найден")
        autumn_input = input("Введите путь к осеннему фото: ").strip()
    
    # преобразуем лето в осень
    if os.path.exists(summer_input):
        transform_season(summer_input, "Autumn.jpg", "to_autumn")
    else:
        print("Летнее фото не найдено, пропускаем...")
    
    # преобразуем осень в лето
    if os.path.exists(autumn_input):
        transform_season(autumn_input, "Summer.jpg", "to_summer")
    else:
        print("Осеннее фото не найдено, пропускаем...")
    
    print("\nГотово! Созданы файлы Summer.jpg и Autumn.jpg (если были исходники)")

if __name__ == "__main__":
    main()