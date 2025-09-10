import cv2
import math

# Открываем видео
video_path = 'Video_3.avi'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Не удалось открыть видео.")
    exit()

# Чтение первого кадра
ret, frame = cap.read()
if not ret:
    print("Не удалось прочитать кадр.")
    exit()

bboxes = []
trackers = []
colors = []

print("Выделите объекты. Enter — добавить, Esc — завершить.")

while True:
    box = cv2.selectROI("Выберите объекты", frame, fromCenter=False)
    if box == (0, 0, 0, 0):
        break
    tracker = cv2.TrackerKCF_create()
    tracker.init(frame, box)
    trackers.append(tracker)
    bboxes.append(box)
    colors.append((0, 255, 0))

cv2.destroyWindow("Выберите объекты")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    centers = []

    # Обновление трекеров
    for i, tracker in enumerate(trackers):
        success, box = tracker.update(frame)
        if success:
            x, y, w, h = map(int, box)
            cx, cy = x + w // 2, y + h // 2
            centers.append((cx, cy))

            cv2.rectangle(frame, (x, y), (x + w, y + h), colors[i], 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        else:
            centers.append(None)
            continue  # Пропускаємо 

    # Малюємо лінії
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            if centers[i] is not None and centers[j] is not None:
                cx1, cy1 = centers[i]
                cx2, cy2 = centers[j]
                cv2.line(frame, (cx1, cy1), (cx2, cy2), (255, 0, 0), 1)

                dist = math.hypot(cx2 - cx1, cy2 - cy1)
                mid_x = (cx1 + cx2) // 2
                mid_y = (cy1 + cy2) // 2
                cv2.putText(frame, f"{int(dist)}", (mid_x, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Множинний трекінг + відстань", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
