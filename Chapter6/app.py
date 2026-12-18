import sys

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"

# โหลดโมเดล
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = SegformerForSemanticSegmentation.from_pretrained(MODEL_NAME)
model.eval()

# สีประจำแต่ละคลาส (สุ่มแบบคงที่ เพื่อให้สีไม่เปลี่ยนทุกเฟรม)
rng = np.random.default_rng(42)
PALETTE = rng.integers(0, 255, size=(len(model.config.id2label), 3), dtype=np.uint8)


def segment(frame_bgr):
    """รับภาพ BGR คืนภาพที่ซ้อนสีพื้นที่ + ข้อความ 3 คลาสที่กินพื้นที่มากสุด"""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    seg = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[frame_bgr.shape[:2]]
    )[0].cpu().numpy()

    # ระบายสีตามคลาส แล้วซ้อนทับภาพจริง
    color_bgr = cv2.cvtColor(PALETTE[seg], cv2.COLOR_RGB2BGR)
    result = cv2.addWeighted(frame_bgr, 0.5, color_bgr, 0.5, 0)

    # แสดง 3 คลาสที่พบมากสุด
    ids, counts = np.unique(seg, return_counts=True)
    order = np.argsort(counts)[::-1][:3]
    for row, idx in enumerate(order):
        name = model.config.id2label[int(ids[idx])]
        percent = counts[idx] / seg.size * 100
        cv2.putText(
            result, f"{name}: {percent:.0f}%", (10, 30 + row * 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
        )
    return result


def run_image(path):
    frame = cv2.imread(path)
    if frame is None:
        print("เปิดไฟล์ภาพไม่ได้:", path)
        return
    cv2.imshow("SegFormer Segmentation", segment(frame))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_camera():
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow("SegFormer Segmentation", segment(frame))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_image(sys.argv[1])  # python app.py photo.jpg
    else:
        run_camera()            # python app.py