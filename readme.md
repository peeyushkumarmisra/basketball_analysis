# Basketball Dribble Analysis with YOLOv8

Counts dribbles in a video of a player, splits them by hand, counts hand-to-hand transitions and infers the dominant hand, using a custom-trained **YOLOv8 oriented-bounding-box** detector.

## Pipeline
1. **Dataset:** 156 frames annotated in Roboflow with four classes (ball, floor, left hand, right hand); auto-orientation, 640×640 resize, grayscale, and 3× augmentation (rotation, shear, blur, salt-and-pepper noise).
2. **Training:** YOLOv8m fine-tuned for 20 epochs with [Ultralytics](https://github.com/ultralytics/ultralytics). Validation mAP@0.5: **0.967** overall (ball 0.995, floor 0.995, left hand 0.918, right hand 0.961).
3. **Inference:** per-frame detections on the dribbling video, saved as YOLO label files.
4. **Event logic:** per frame, distances from ball centre to floor, left-hand and right-hand boxes; the closest contact in a short window becomes an event (`b` bounce, `lh`, `rh`). Counting patterns such as `lh, b, rh` gives hand transitions.

## Output (`results.txt`)
Total bounces, dribbles per hand, transitions between hands and the dominant hand.

> **Note (2026 review):** label files are now read in frame order (numeric sort). The figures in `results.txt` were produced by the original run, which read files in directory order, so they should be regenerated before being quoted.

## Run
Open `Analysis.ipynb`, set your Roboflow API key and the local paths, and run the cells in order.

**Stack:** Python · Ultralytics YOLOv8 (OBB) · Roboflow · pandas
