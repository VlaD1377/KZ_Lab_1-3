import torch
import cv2
import os

image_folder = 'images'
output_folder = 'output'
os.makedirs(output_folder, exist_ok=True)

# Завантаження моделі
print("Завантаження моделі YOLOv5...")
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

def list_images():
    return [f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.bmp', '.jpeg'))]

def process_image(filename):
    img_path = os.path.join(image_folder, filename)
    img = cv2.imread(img_path)

    results = model(img)
    boxes = results.pandas().xyxy[0]

    first_box = boxes.iloc[0]
    x1, y1, x2, y2 = int(first_box['xmin']), int(first_box['ymin']), int(first_box['xmax']), int(first_box['ymax'])
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Результат", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Зберігання
    output_path = os.path.join(output_folder, filename)
    cv2.imwrite(output_path, img)
    print(f"Збережено: {output_path}\n")

while True:
    print("\n=== МЕНЮ ===")
    print("1. Запуск")
    print("2. Вихід")

    choice = input("Оберіть дію (1/2): ").strip()
    
    if choice == '2':
        break
    elif choice == '1':
        image_files = list_images()
        if not image_files:
            print("У папці немає зображень.")
            continue

        print("\nДоступні зображення:")
        for i, fname in enumerate(image_files):
            print(f"{i + 1}: {fname}")

        try:
            img_choice = int(input("Введіть номер зображення: ")) - 1
            if 0 <= img_choice < len(image_files):
                selected_file = image_files[img_choice]
                print(f"\nОбробка: {selected_file}")
                process_image(selected_file)
            else:
                print("Невірний номер.")
        except ValueError:
            print("Введіть число.")
    else:
        print("Невірна опція.")
