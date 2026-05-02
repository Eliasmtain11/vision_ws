# entrenar_grape_leaf.py

import yaml
import zipfile
import subprocess
from pathlib import Path

import torch
from ultralytics import YOLO


# =========================
# CONFIGURACIÓN
# =========================

DATASET_SLUG = "yusufmurtaza01/grape-leaf-diseases"
BASE_DIR = Path("datasets")
DATASET_DIR = BASE_DIR / "grape-leaf-diseases"

# Modelo más fuerte que yolov8n
MODEL_NAME = "yolov8s.pt"

EPOCHS = 50
IMGSZ = 1024
BATCH = 8          # para RTX 4060 8GB, más seguro con yolov8s
RUN_NAME = "grape-leaf-diseases"


def preparar_dataset():
    BASE_DIR.mkdir(exist_ok=True)
    DATASET_DIR.mkdir(exist_ok=True)

    if not any(DATASET_DIR.iterdir()):
        print("Descargando dataset de Kaggle...")

        subprocess.run([
            "python", "-m", "kaggle.cli", "datasets", "download",
            "-d", DATASET_SLUG,
            "-p", str(BASE_DIR)
        ], check=True)

        print("Descomprimiendo dataset...")

        zip_files = list(BASE_DIR.glob("*.zip"))
        if not zip_files:
            raise FileNotFoundError("No se encontró ningún ZIP descargado.")

        with zipfile.ZipFile(zip_files[0], "r") as zip_ref:
            zip_ref.extractall(DATASET_DIR)

        print("Dataset descomprimido en:", DATASET_DIR)
    else:
        print("Dataset ya descargado:", DATASET_DIR)


def crear_yaml():
    data_yaml = DATASET_DIR / "data.yaml"

    data = {
        "path": str((DATASET_DIR / "grape").resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {
            0: "Black Rot",
            1: "ESCA",
            2: "Healthy",
            3: "Leaf Blight"
        }
    }

    with open(data_yaml, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False)

    print("YAML usado para entrenar:", data_yaml)
    print(data)

    return data_yaml


def entrenar(data_yaml):
    device = 0 if torch.cuda.is_available() else "cpu"

    print("CUDA disponible:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU usada:", torch.cuda.get_device_name(0))
    else:
        print("No se detecta GPU. Se usará CPU.")

    model = YOLO(MODEL_NAME)

    results = model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=device,
        workers=0,              # necesario en Windows
        name=RUN_NAME,
        project="runs/detect",
        exist_ok=False,

        # mejora entrenamiento
        patience=30,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,

        # augmentations para generalizar mejor
        degrees=10,
        translate=0.15,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        close_mosaic=10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,

        # validación y gráficas
        plots=True,
        val=True
    )

    best_model = Path(results.save_dir) / "weights" / "best.pt"

    if best_model.exists():
        print("\nModelo entrenado correctamente:")
        print(best_model.resolve())
    else:
        print("\nNo se encontró best.pt")


if __name__ == "__main__":
    preparar_dataset()
    data_yaml = crear_yaml()
    entrenar(data_yaml)