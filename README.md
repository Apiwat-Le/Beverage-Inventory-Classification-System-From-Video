# Beverage Inventory Classification System From Video

An automated warehouse inventory system using YOLO object detection to classify and count beverage cases across multiple brands from video footage.

## 📌 Project Overview

This project develops a computer vision system that:
- **Detects** beverage cases/pallets in warehouse video
- **Classifies** them by brand (4 categories)
- **Counts** the number of cases per brand
- **Tracks** pallets across frames using ByteTrack

## 🎯 Objectives

1. Study object detection systems using YOLO
2. Classify beverage types by brand
3. Count inventory (cases/pallets) automatically

## 🔧 Technologies Used

- **Python 3.x**
- **YOLOv8** - Object Detection (ultralytics)
- **OpenCV** - Video processing
- **ByteTrack** - Object tracking
- **Roboflow** - Data labeling & augmentation

## 📊 Dataset

| Metric | Value |
|--------|-------|
| Total Images | 261 |
| Train Set | 228 images (87%) |
| Valid Set | 22 images (8%) |
| Test Set | 11 images (4%) |

### Data Augmentation
- Flip: Horizontal
- Saturation: -20% to +20%
- Brightness: -10% to +10%
- Exposure: -10% to +10%

## 🏷️ Classes (4 Beverage Brands)

| Brand | Description |
|-------|-------------|
| Blend285 | Whisky brand |
| Chang | Beer brand |
| Ruengkaw | Thai liquor |
| Payanak | Energy drink |

## 📈 Model Performance

| Class | Accuracy |
|-------|----------|
| Blend285 | 1.00 (100%) |
| Payanak | 1.00 (100%) |
| Ruengkaw | 0.94 (94%) |
| Chang | 0.88 (88%) |

## 🔄 Pipeline

```
1. Data Collection    → Collect warehouse images/videos
2. Data Labeling      → Label images using Roboflow
3. Data Augmentation  → Apply transformations
4. Model Training     → Train YOLOv8 model
5. Object Detection   → Detect beverages in video
6. Object Tracking    → Track pallets using ByteTrack
7. Case Counting      → Count cases per brand
8. Output Video       → Generate annotated video
```

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install ultralytics opencv-python
```

### 2. Prepare model
Place your trained YOLO model at `train/weights/best.pt`

### 3. Run detection
```bash
python beverage_detection.py
```

### 4. Output
- Annotated video: `output_with_box_and_counts_filtered.mp4`
- Console: Total cases counted per brand

## 📁 Project Structure

```
beverage-inventory-detection/
├── README.md
├── requirements.txt
├── beverage_detection.py      # Main detection script
├── train/
│   └── weights/
│       └── best.pt            # Trained YOLO model
├── data/
│   └── images/                # Training images
└── output/
    └── output_video.mp4       # Result video
```

## 🎥 Features

### Real-time Detection
- Detects and draws bounding boxes around beverage cases
- Shows confidence scores for each detection

### Object Tracking
- Uses ByteTrack for consistent ID assignment
- Tracks pallets across video frames

### Case Counting Logic
- **Fixed count** for standard pallets (Blend285: 12, Payanak: 21, Chang: 14)
- **Dynamic count** for Ruengkaw based on bounding box size and position

### Speed Measurement
- Measures time taken for pallets to cross reference lines
- Useful for conveyor belt speed monitoring

## 💡 Key Learnings

1. **YOLO** is effective for real-time object detection in warehouse settings
2. **Data augmentation** significantly improves model generalization
3. **Object tracking** (ByteTrack) maintains consistent IDs across frames
4. **Bounding box size** can estimate object distance/depth from camera

## 🔮 Future Improvements

- [ ] Add more beverage brands
- [ ] Deploy on edge devices (Jetson Nano)
- [ ] Create real-time dashboard
- [ ] Integrate with inventory management system
- [ ] Add anomaly detection for damaged packages

## 👥 Team

Group 7 - Machine Learning Course Project

## 📝 License

This project is for educational purposes only.

---

*Built as an academic project to demonstrate computer vision for warehouse automation*
