import cv2
import numpy as np

def is_dark(pixel):
    return all(channel <= 60 for channel in pixel)

def calculate_wr(window):
    dark_pixels = [pixel for row in window for pixel in row if is_dark(pixel)]
    n = len(dark_pixels)
    if n < 2:
        return float('inf')  # Якщо менше двох темних пікселів, відстань нескінченна
    wr = 0
    for i in range(n):
        for j in range(i + 1, n):
            diff = np.array(dark_pixels[i], dtype=int) - np.array(dark_pixels[j], dtype=int)
            wr += np.sum(diff ** 2)
    return wr

def localize_object(image_path):
    # Завантажити зображення
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Не вдалося завантажити зображення: {image_path}")
    
    height, width, _ = image.shape

    # Розміри вікна
    w = width // 10
    h = height // 10

    best_wr = float('inf')
    best_position = (0, 0)
    step = 3

    for y in range(0, height - h, step):
        for x in range(0, width - w, step):
            window = image[y:y+h, x:x+w]
            wr = calculate_wr(window)
            if wr < best_wr:
                best_wr = wr
                best_position = (x, y)

    # Відобразити знайдену область
    localized_image = image.copy()
    x, y = best_position
    cv2.rectangle(localized_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Показати результати
    cv2.imshow('Localized Object', localized_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    """output_path = os.path.join(output_folder, filename)
    cv2.imwrite(output_path, img)
    print(f"Збережено: {output_path}\n")"""

    # Зберегти результат
    cv2.imwrite('output/localized_result1.bmp', localized_image)
    print(f"Об'єкт локалізовано в області з верхнім лівим кутом: {best_position}, WR={best_wr}")

# Виклик функції
localize_object('images/your_image1.bmp')
