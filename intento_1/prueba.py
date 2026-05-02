# comparar_modelos.py

import cv2
from ultralytics import YOLO

# =========================
# CONFIG
# =========================

SOURCE = "C:\\Users\\elias\\OneDrive\\Escritorio\\Entrenamiento_vision_artificial\\intento_1\\image.png"   # imagen.jpg / video.mp4 / 0 (webcam)
SCALE = 0.5  # 50% tamaño
MODEL_DEFAULT = "yolov8n.pt"
MODEL_CUSTOM = "C:\\Users\\elias\\OneDrive\\Escritorio\\Entrenamiento_vision_artificial\\intento_1\\runs\\detect\\grape-leaf-diseases\\weights\\best.pt"

DEVICE = 0  # GPU

# =========================
# CARGAR MODELOS
# =========================

model_default = YOLO(MODEL_DEFAULT)
model_custom = YOLO(MODEL_CUSTOM)

# =========================
# FUNCIÓN PROCESO FRAME
# =========================

def procesar_frame(frame):
    res_default = model_default(frame, device=DEVICE)[0]
    res_custom = model_custom(frame, device=DEVICE)[0]

    img_default = res_default.plot()
    img_custom = res_custom.plot()

    # 🔽 REDUCIR TAMAÑO
    img_default = cv2.resize(img_default, None, fx=SCALE, fy=SCALE)
    img_custom = cv2.resize(img_custom, None, fx=SCALE, fy=SCALE)

    return img_default, img_custom

# =========================
# IMAGEN
# =========================

if isinstance(SOURCE, str) and SOURCE.lower().endswith((".jpg", ".png", ".jpeg")):
    img = cv2.imread(SOURCE)

    out1, out2 = procesar_frame(img)

    cv2.imshow("YOLOv8 COCO", out1)
    cv2.imshow("TU MODELO", out2)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

# =========================
# VIDEO / WEBCAM
# =========================

else:
    cap = cv2.VideoCapture(SOURCE)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        out1, out2 = procesar_frame(frame)

        cv2.imshow("YOLOv8 COCO", out1)
        cv2.imshow("TU MODELO", out2)

        if cv2.waitKey(1) == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()