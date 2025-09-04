from ultralytics import YOLO

model= YOLO("model/best.pt")
model.predict(source="testvideo.mp4",imgsz=416,conf=0.6,save=True)