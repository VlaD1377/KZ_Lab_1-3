import os
import cv2
import numpy as np
from sklearn.svm import LinearSVC
from joblib import dump, load
import random

# HOG налаштування
win_size = (64, 128)
hog = cv2.HOGDescriptor()

def extract_hog(img):
    img = cv2.resize(img, win_size)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return hog.compute(gray).flatten()

def parse_idl(path):
    annotations = {}
    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            filename = parts[0]
            boxes = list(map(int, parts[1:]))
            if filename not in annotations:
                annotations[filename] = []
            annotations[filename].append(boxes)
    return annotations

def load_training_data(train_folder, idl_path):
    features = []
    labels = []
    annotations = parse_idl(idl_path)

    for fname, boxes in annotations.items():
        img_path = os.path.join(train_folder, fname + ".png")
        img = cv2.imread(img_path)
        if img is None:
            continue

        for box in boxes:
            y0, x0, y1, x1 = box
            crop = img[y0:y1, x0:x1]
            if crop.shape[0] >= 128 and crop.shape[1] >= 64:
                features.append(extract_hog(crop))
                labels.append(1)

        for _ in range(len(boxes)):
            for _ in range(2):
                y = random.randint(0, img.shape[0] - 128)
                x = random.randint(0, img.shape[1] - 64)
                crop = img[y:y+128, x:x+64]

                is_negative = True
                for box in boxes:
                    y0, x0, y1, x1 = box
                    if not (x + 64 < x0 or x > x1 or y + 128 < y0 or y > y1):
                        is_negative = False
                        break
                if is_negative:
                    features.append(extract_hog(crop))
                    labels.append(0)

    return np.array(features), np.array(labels)

def train_model():
    print("Завантаження навчальних даних...")
    X, y = load_training_data("train", "train/train-processed.idl")
    
    print("Навчання SVM...")
    clf = LinearSVC(max_iter=10000)
    clf.fit(X, y)
    
    dump(clf, "svm_pedestrian.joblib")
    print("Модель збережена як svm_pedestrian.joblib")

def detect_pedestrians(image, clf, step_size=8):
    result = image.copy()
    rects = []

    window_height = 200
    window_width = 80
    y0 = 0
    y1 = window_height

    for x0 in range(0, image.shape[1] - window_width + 1, step_size):
        x1 = x0 + window_width
        window = image[y0:y1, x0:x1]
        if window.shape[:2] != (window_height, window_width):
            continue

        features = extract_hog(window).reshape(1, -1)
        if clf.predict(features)[0] == 1:
            rects.append([x0, y0, x1, y1])

    boxes = np.array(rects)
    indices = cv2.dnn.NMSBoxes(
        bboxes=boxes.tolist(),
        scores=[1.0] * len(boxes),
        score_threshold=0.5,
        nms_threshold=0.3
    )

    if len(indices) > 0:
        for i in indices.flatten():
            x0, y0, x1, y1 = boxes[i]
            cv2.rectangle(result, (x0, y0), (x1, y1), (0, 255, 0), 2)

    return result

def run_on_test():
    if not os.path.exists("svm_pedestrian.joblib"):
        print("Модель не знайдена. Спочатку навчіть модель.")
        return

    clf = load("svm_pedestrian.joblib")
    test_folder = "test-public"
    output_folder = "output"

    os.makedirs(output_folder, exist_ok=True)

    for fname in os.listdir(test_folder):
        if not fname.endswith(".png"):
            continue
        path = os.path.join(test_folder, fname)
        img = cv2.imread(path)
        if img is None:
            continue
        result = detect_pedestrians(img, clf)

        output_path = os.path.join(output_folder, fname)
        cv2.imwrite(output_path, result)

    print(f"Результати збережено у папку: {output_folder}")

def draw_ground_truth():
    input_folder = "output"
    output_folder = "output_checked"
    annotation_path = os.path.join("test-public", "test-processed.idl")

    if not os.path.exists(input_folder):
        print(f"Папка '{input_folder}' не знайдена. Спочатку зробіть детекцію пішоходів.")
        return

    if not os.path.exists(annotation_path):
        print(f"Анотаційний файл '{annotation_path}' не знайдено.")
        return
    
    os.makedirs(output_folder, exist_ok=True)

    # Аннотации до словника: {filename: [(x0, y0, x1, y1), ...]}
    annotations = {}
    with open(annotation_path, "r") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            fname, y0, x0, y1, x1 = parts
            box = (int(x0), int(y0), int(x1), int(y1))  # (x0, y0, x1, y1)
            annotations.setdefault(fname + ".png", []).append(box)

    for fname in os.listdir(input_folder):
        if not fname.endswith(".png"):
            continue

        img_path = os.path.join(input_folder, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue

        for box in annotations.get(fname, []):
            x0, y0, x1, y1 = box
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 2)  # красна рамка

        cv2.imwrite(os.path.join(output_folder, fname), img)

    print(f"Рамки (червоні) за даними анотації додані до фото та збережені у папку: {output_folder}")

if __name__ == "__main__":
    while True:
        print("\n=== МЕНЮ ===")
        print("1. Тренувати модель")
        print("2. Знайти пішоходів (тестова вибірка)")
        print("3. Перевірити точність за анотацією")
        print("4. Завершити роботу")

        choice = input("Оберіть дію (1/2/3/4): ").strip()

        if choice == "1":
            train_model()
        elif choice == "2":
            run_on_test()
        elif choice == "3":
            draw_ground_truth()
        elif choice == "4":
            print("Вихід з програми.")
            break
        else:
            print("Невірний вибір. Спробуйте знов.")

