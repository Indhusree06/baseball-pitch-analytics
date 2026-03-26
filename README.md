# Baseball Detection & Pitch Analytics

> Real-time baseball detection and pitch analytics system using a fine-tuned YOLOv11-XLarge model.

**Course:** ECON 8310 — Tools for Data Science (Semester Project)  
**Institution:** University of Nebraska at Omaha  
**Team:** Indhusree Katlakanti, Deveshi Jakhar, Amarnath Chaudhari

---

## Overview

This project provides a cost-effective, automated computer vision system for detecting and tracking baseballs in training videos. By replacing subjective manual analysis with objective, data-driven insights, the system computes key performance metrics such as pitch velocity and trajectory angle directly from standard video footage.

The core of the system is a **YOLOv11-XLarge** object detection model, fine-tuned on a custom dataset of baseball pitch videos annotated using CVAT (Computer Vision Annotation Tool).

---

## Features

- **Real-Time Object Detection:** Detects baseballs in individual images or video frames with high confidence using YOLOv11.
- **Pitch Analytics:** Automatically estimates pitch velocity (mph) and trajectory angle based on bounding box displacement across frames.
- **Video Processing:** Frame-by-frame video analysis with visual trajectory trails.
- **Interactive Dashboard:** A Streamlit-based web interface for easy uploading, processing, and visualization of pitch data.

---

## Technical Implementation

| Component | Technology Used |
|---|---|
| **Model Architecture** | Ultralytics YOLOv11-XLarge (~56M parameters) |
| **Training Hardware** | Google Colab (Tesla T4 GPU) |
| **Data Annotation** | CVAT (XML to YOLO format conversion) |
| **Computer Vision** | OpenCV, PyTorch |
| **Web Dashboard** | Streamlit, Plotly, Pandas |

### Pipeline Workflow
1. **Data Collection & Annotation:** Raw pitch videos (.mp4/.mov) annotated frame-by-frame in CVAT.
2. **Preprocessing:** Custom Python scripts convert CVAT XML annotations into normalized YOLO format bounding boxes.
3. **Model Training:** YOLOv11-XLarge trained for 150 epochs (batch size 8) with an 80/10/10 train/val/test split.
4. **Inference:** The best weights (`best.pt`) are loaded via the Ultralytics API to perform detection on unseen videos.
5. **Analytics:** Frame coordinates are extracted to compute velocity (using an estimated pixel-to-meter ratio) and trajectory angle.

---

## Project Structure

```
Baseball_Detection_Project/
├── app.py                  # Streamlit web dashboard
├── best.pt                 # Fine-tuned YOLOv11 model weights (5.3MB)
├── baseball_YOLO.ipynb     # Original training and evaluation notebook
├── src/
│   └── train_and_eval.py   # Custom CNN regressor script (Part 1 of project)
├── .streamlit/
│   └── config.toml         # Dashboard UI configuration
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## Local Setup

To run the Streamlit dashboard locally:

```bash
# Clone the repository
git clone https://github.com/Indhusree06/Baseball_Detection_Project.git
cd Baseball_Detection_Project

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

---

## Deployment (Streamlit Cloud)

This app can be deployed directly to Streamlit Community Cloud:
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Connect your GitHub account and click **New app**
3. Select this repository and set the main file path to `app.py`
4. Click **Deploy**

*(Note: The `best.pt` model file is included in the repository, so no external model downloading is required during deployment.)*

---

## Authors

- **Indhusree Katlakanti** — Model training, Streamlit dashboard, pipeline integration
- **Deveshi Jakhar** — Data annotation (CVAT), preprocessing
- **Amarnath Chaudhari** — Data collection, evaluation

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/indhusree-katlakanti-a36481328/)
[![GitHub](https://img.shields.io/badge/GitHub-Indhusree06-black)](https://github.com/Indhusree06)
