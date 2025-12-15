from ultralytics import YOLO
import cv2
import math


# 1) Load mô hình YOLO đã train

model = YOLO(r"runs/detect/pedestrian_yolo2/weights/best.pt")

# 2) Load video
video_path = r"nguoi.mp4"
cap = cv2.VideoCapture(video_path)

# 3) Khai báo vùng đếm người (ROI)
#    ROI là hình chữ nhật màu vàng để xác định khu vực cần đếm
roi_x1, roi_y1 = 300, 100   # góc trái trên
roi_x2, roi_y2 = 800, 450   # góc phải dưới

# 4) Bộ gán ID đơn giản cho từng người (Tracker)
#    Ý tưởng: so sánh vị trí tâm hiện tại với tâm cũ → nếu gần thì cùng ID
next_id = 1           # ID tăng dần
tracked = {}          # lưu {id: (cx, cy)}

def get_id(cx, cy):
    """
    Hàm này kiểm tra xem vị trí (cx, cy) có gần vị trí của ID nào trước đó không.
    Nếu gần → gán ID cũ.
    Nếu không → tạo ID mới.
    """
    global next_id
    min_dist = 50     # khoảng cách tối đa để coi là cùng người
    best_id = None
    best_dist = 1e9

    # duyệt tất cả ID đã có
    for pid, (px, py) in tracked.items():
        d = math.dist((cx, cy), (px, py))   # tính khoảng cách giữa 2 điểm

        if d < min_dist and d < best_dist:
            best_id = pid
            best_dist = d

    # Nếu tìm được ID phù hợp → dùng lại
    if best_id is not None:
        tracked[best_id] = (cx, cy)
        return best_id

    # Nếu không → tạo ID mới
    tracked[next_id] = (cx, cy)
    next_id += 1
    return next_id - 1


# 5) Vòng lặp đọc từng frame video
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Thu nhỏ video cho nhẹ
    frame = cv2.resize(frame, (1024, 540))

    # Tạo bản sao để vẽ kết quả
    annotated = frame.copy()

    # 6) Vẽ vùng ROI (màu vàng)
    cv2.rectangle(annotated, (roi_x1, roi_y1), (roi_x2, roi_y2), (0,255,255), 3)
    cv2.putText(annotated, "DETECTION ZONE", (roi_x1, roi_y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    # 7) Chạy YOLO để detect người trong frame
    results = model(frame)[0]

    count = 0  # đếm số người TRONG vùng vàng

    # 8) Duyệt tất cả bounding box YOLO trả về
    for box in results.boxes:
        cls = int(box.cls[0])   # class của object (0 = person)

        if cls == 0:  # chỉ xử lý người
            x1, y1, x2, y2 = map(int, box.xyxy[0])   # toạ độ khung

            # Tính tâm người (điểm giữa bounding box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # 9) Lấy ID cố định cho người này
            pid = get_id(cx, cy)

            # 10) Lấy độ chính xác của YOLO (confidence)
            conf = float(box.conf[0])
            conf_str = f"{conf:.2f}"

            # 11) Format label mới: "person_7 0.63"
            label = f"person_{pid} {conf_str}"

            # 12) Vẽ khung xanh dương giống YOLO
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)

            # 13) Vẽ nền xanh để chứa label
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated,
                          (x1, y1 - th - 6),
                          (x1 + tw + 4, y1),
                          (255, 0, 0),
                          -1)

            # 14) Vẽ chữ trắng (ID + score) trong ô xanh
            cv2.putText(annotated,
                        label,
                        (x1 + 2, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255,255,255),
                        2)

            # 15) Kiểm tra tâm nằm trong vùng vàng hay không
            if roi_x1 < cx < roi_x2 and roi_y1 < cy < roi_y2:
                count += 1
                dot_color = (0, 0, 255)   # tâm ĐỎ nếu nằm trong vùng
            else:
                dot_color = (0, 255, 0)   # tâm XANH nếu ngoài vùng

            # 16) Vẽ tâm người
            cv2.circle(annotated, (cx, cy), 6, dot_color, -1)

    # 17) Hiển thị tổng số người đang ở trong vùng vàng
    cv2.putText(annotated,
                f"People in Zone: {count}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0,0,255), 2)

    # 18) Hiển thị video
    cv2.imshow("Pedestrian Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
