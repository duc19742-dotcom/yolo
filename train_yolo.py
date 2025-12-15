from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="data.yaml",
    epochs=3,
    imgsz=320,
    batch=8,
    workers=0,
    name="pedestrian_yolo"
)
