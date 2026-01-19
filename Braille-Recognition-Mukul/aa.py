import cv2
from braille_detection import BrailleDetection

MODEL_PATH = "weights/Braille_Yolov11.pt"

detector = BrailleDetection(
    model_path=MODEL_PATH,
    confidence_threshold=0.1
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    annotated, classes, braille = detector.run(frame)

    cv2.putText(
        annotated,
        f"Braille: {braille}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Braille Detection Camera", annotated)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
