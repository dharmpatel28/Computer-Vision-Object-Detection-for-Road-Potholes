# Computer Vision-Based Road Pothole Detection

A lightweight computer vision and object detection project that uses YOLOv8 to identify and localize potholes in road images. The model was trained on a curated subset of 100 annotated images and evaluated using standard object detection metrics.

## Project Overview

Road potholes can create safety risks and increase vehicle maintenance costs. This project demonstrates how computer vision can be used to automatically detect potholes from road images by drawing bounding boxes around damaged areas.

The project includes dataset preparation, YOLO-format annotation handling, model training, evaluation, and prediction visualization.

## Technologies Used

* Python
* YOLOv8
* PyTorch
* Ultralytics
* OpenCV
* Roboflow
* Matplotlib
* Google Colab

## Dataset

The project uses the Roboflow Pothole Object Detection Dataset.

A random subset of 100 annotated images was selected and divided into:

* 80 training images
* 10 validation images
* 10 testing images

Dataset source:

`https://public.roboflow.com/object-detection/pothole/1`

## Project Workflow

1. Download the dataset directly into Google Colab.
2. Extract image and annotation files.
3. Randomly select 100 labeled images.
4. Create training, validation, and testing folders.
5. Generate the YOLO dataset configuration file.
6. Train the YOLOv8 Nano model.
7. Evaluate the model on unseen test images.
8. Visualize pothole predictions with bounding boxes.

## Model

The project uses the YOLOv8 Nano model because it is lightweight and suitable for small datasets and fast experimentation.

Model configuration:

* Model: YOLOv8 Nano
* Image size: 416 × 416
* Epochs: 25
* Batch size: 8
* Dataset size: 100 images
* Confidence threshold: 0.25

## Evaluation Metrics

The model is evaluated using:

* Precision
* Recall
* mAP@50
* mAP@50–95
* Training loss
* Validation loss

## Installation

Install the required libraries in Google Colab or a Python environment:

```bash
pip install ultralytics pyyaml requests matplotlib pillow
```

## Training

Train the YOLOv8 model using:

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="pothole_100/data.yaml",
    epochs=25,
    imgsz=416,
    batch=8,
    project="pothole_project",
    name="pothole_yolov8n"
)
```

## Evaluation

Evaluate the trained model on the test dataset:

```python
from ultralytics import YOLO

model = YOLO(
    "pothole_project/pothole_yolov8n/weights/best.pt"
)

results = model.val(
    data="pothole_100/data.yaml",
    split="test",
    imgsz=416
)

print("Precision:", results.box.mp)
print("Recall:", results.box.mr)
print("mAP@50:", results.box.map50)
print("mAP@50-95:", results.box.map)
```

## Prediction

Run pothole detection on test images:

```python
model.predict(
    source="pothole_100/test/images",
    conf=0.25,
    imgsz=416,
    save=True
)
```

The model generates output images containing bounding boxes around detected potholes.

## Project Structure

```text
pothole-detection/
│
├── pothole_100/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml
│
├── pothole_detection.ipynb
├── README.md
└── requirements.txt
```

## Results

The trained model can detect and localize potholes in unseen road images by generating confidence scores and bounding boxes.

Actual model performance may vary because the project uses only 100 images. Increasing the dataset size, training duration, and image resolution may improve detection accuracy.

## Future Improvements

* Train with the complete pothole dataset.
* Apply additional image augmentation.
* Compare YOLOv8 Nano with YOLOv8 Small.
* Detect potholes from road videos.
* Deploy the model as a web application.
* Integrate GPS coordinates for road-maintenance reporting.

## Disclaimer

This project is intended for learning and portfolio demonstration purposes. It is not designed for production-level road inspection without additional training, testing, and validation.

## Author

**Dharm Patel**

Portfolio: `https://dharmhpatel.com`
