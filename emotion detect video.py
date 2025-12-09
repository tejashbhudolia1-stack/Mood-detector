import os
os.environ["TRANSFORMERS_NO_TF"] = "1"  # force PyTorch-only

import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

# ✅ Use a working public model
model_id = "dima806/facial_emotions_image_detection"

processor = AutoImageProcessor.from_pretrained(model_id)
model = AutoModelForImageClassification.from_pretrained(model_id)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    inputs = processor(images=frame, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        preds = torch.softmax(outputs.logits, dim=-1)
        label_id = preds.argmax(-1).item()
        conf = preds[0][label_id].item()
        emotion = model.config.id2label[label_id]

    cv2.putText(frame, f"{emotion} ({conf:.2f})", (50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()








