# 🎬 VISION-FRAME AI

### Multilingual Video Analysis & Intelligent OCR Using PyTorch

VISION-FRAME AI is an AI-powered computer vision application designed to analyse video content using deep learning, image classification, semantic understanding and multilingual optical character recognition (OCR).

The application combines PyTorch, OpenCV, CLIP and Tesseract OCR to extract meaningful information from video frames.

## 🚀 Key Features

- **Video Processing:** Extracts frames from uploaded videos using OpenCV.
- **Image Classification:** Uses the ResNet18 deep learning architecture.
- **AI Semantic Matching:** Uses CLIP for image-text similarity and zero-shot matching.
- **Multilingual OCR:** Extracts text from video frames using Tesseract OCR.
- **Interactive Dashboard:** Provides an easy-to-use interface through Streamlit.
- **Data Processing:** Uses NumPy and Pandas for data handling.

## 🧠 AI/ML Technologies

| Technology | Application |
|---|---|
| PyTorch | Deep learning framework |
| ResNet18 | Image classification |
| CLIP | Image-text semantic matching |
| OpenCV | Video frame extraction |
| Tesseract | Optical Character Recognition |
| Streamlit | Interactive web application |
| Transformers | Pretrained model integration |

## 🛠️ Tech Stack

- Python
- PyTorch
- Torchvision
- OpenCV
- Hugging Face Transformers
- Streamlit
- Tesseract OCR
- NumPy
- Pandas

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/goldy-ai/multilingual-video-ocr-pytorch.git
cd multilingual-video-ocr-pytorch
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Install Tesseract OCR

Install Tesseract OCR separately and configure its executable path.

### 6. Run the application

```bash
streamlit run app.py
```

## 🏗️ Project Architecture

```text
Video Upload
     |
     v
OpenCV Frame Extraction
     |
     v
Frame Processing
     |
     +------------------+
     |                  |
     v                  v
ResNet18             CLIP Model
     |                  |
     v                  v
Image Classification  Semantic Matching
     |                  |
     +--------+---------+
              |
              v
         Tesseract OCR
              |
              v
       Results Dashboard
```

## 🎯 Project Objectives

- Explore practical applications of deep learning in computer vision.
- Combine image classification and semantic matching.
- Extract multilingual textual information from video frames.
- Develop an interactive AI-powered video analysis system.

## 📌 Project Status

Development project. Features and deployment are being improved.

## 👨‍💻 Developer

**Kavyansh Mishra**

GitHub: https://github.com/goldy-ai

Repository: https://github.com/goldy-ai/multilingual-video-ocr-pytorch

---

*Built with Python, PyTorch and Computer Vision.*
