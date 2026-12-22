# VISION-FRAME AI
## Multilingual Video Analysis and Intelligent OCR Using PyTorch

**Project Developer:** Kavyansh Mishra  
**Institution:** RD Engineering College, Ghaziabad, India  
**Domain:** Artificial Intelligence, Deep Learning and Computer Vision  
**Primary Language:** Python  
**Project Type:** Computer Vision Prototype

---

## 1. Abstract

VISION-FRAME AI is a computer vision application designed to analyse video content using pretrained deep-learning models, image classification, semantic image-text matching and multilingual Optical Character Recognition (OCR).

The application extracts selected frames from uploaded videos using OpenCV and processes them through pretrained computer vision models. PyTorch and Torchvision are used to perform image classification with ResNet18, while CLIP ViT-B/32 provides zero-shot image-text similarity matching.

The system also integrates Tesseract OCR to extract visible text from video frames, supporting multiple languages, including Hindi, English and Japanese when the corresponding language data is installed.

An interactive Streamlit interface allows users to configure frame extraction, inspect analysis results and export frame-level information as CSV files.

---

## 2. Problem Statement

Videos contain a large amount of visual information, including objects, scenes and written text.

Manually reviewing video content frame by frame can be time-consuming and inefficient.

There is a need for tools that combine computer vision, deep learning and text recognition to automate parts of the video analysis process.

VISION-FRAME AI explores how pretrained AI models can be integrated into a single application to extract useful information from video frames.

---

## 3. Project Objectives

The main objectives are:

1. Develop a video analysis application using Python.
2. Extract video frames at configurable intervals.
3. Implement pretrained image classification using PyTorch.
4. Integrate CLIP for zero-shot image-text similarity matching.
5. Extract visible text using multilingual OCR.
6. Provide an interactive interface for video analysis.
7. Allow users to export frame-level analysis results.
8. Explore practical applications of deep learning in computer vision.

---

## 4. Technology Stack

| Technology | Application |
|---|---|
| Python | Core application development |
| PyTorch | Deep-learning model inference |
| Torchvision | Pretrained ResNet18 implementation |
| OpenCV | Video processing and frame extraction |
| Hugging Face Transformers | CLIP model integration |
| CLIP ViT-B/32 | Zero-shot image-text matching |
| Tesseract OCR | Text recognition |
| Pillow | Image processing |
| Pandas | Data handling and CSV export |
| Streamlit | Interactive application interface |

---

## 5. System Architecture

The application follows a video-processing pipeline.

### Processing workflow

1. **Video Input:** The user uploads a video through the Streamlit interface.
2. **Frame Extraction:** OpenCV reads the video and extracts frames at configurable intervals.
3. **Image Classification:** Pretrained ResNet18 processes extracted frames and generates ImageNet class predictions.
4. **Semantic Matching:** CLIP compares image content with user-defined text descriptions when this feature is enabled.
5. **Text Recognition:** Tesseract OCR extracts visible text from selected frames when OCR is enabled.
6. **Result Presentation:** The application displays frame-level analysis results.
7. **Data Export:** Users can export the analysis results in CSV format.

### Workflow Diagram

```text
             Uploaded Video
                   |
                   v
          OpenCV Frame Extraction
                   |
                   v
            Selected Frames
                   |
          +--------+--------+
          |        |        |
          v        v        v
       ResNet18   CLIP    Tesseract
       PyTorch   Matching    OCR
          |        |        |
          v        v        v
       Image    Semantic   Extracted
    Classification Matching    Text
          |        |        |
          +--------+--------+
                   |
                   v
           Analysis Results
                   |
                   v
             CSV Export
```

---

## 6. Deep Learning Implementation

### 6.1 ResNet18 with PyTorch

The application uses a pretrained ResNet18 convolutional neural network through PyTorch and Torchvision.

ResNet18 is a residual neural network architecture designed for image classification.

In this project, the pretrained model is used to analyse extracted video frames and generate the top-three ImageNet classification predictions.

**Purpose:**
- Recognise objects and visual categories.
- Perform frame-level image classification.
- Demonstrate practical use of pretrained deep-learning models.

The current implementation uses pretrained weights rather than a model trained from scratch.

### 6.2 CLIP ViT-B/32

The project integrates CLIP (Contrastive Language-Image Pre-training), specifically the ViT-B/32 model.

CLIP enables image-text similarity matching by comparing visual information with textual descriptions.

**Purpose:**
- Compare video frames with user-defined descriptions.
- Explore zero-shot semantic matching.
- Extend traditional image classification with text-guided analysis.

CLIP similarity scores should not be interpreted as calibrated probabilities.

---

## 7. Multilingual OCR Implementation

The project uses Tesseract OCR to identify and extract visible text from selected video frames.

The OCR component supports language selection, including:

- English
- Hindi
- Japanese

The corresponding Tesseract language data must be installed for each selected language.

OCR performance can vary depending on text visibility, image resolution, font, lighting and language configuration.

---

## 8. Application Interface

The application uses Streamlit to provide an interactive interface.

Its implemented functionality includes:

- Video upload.
- Configurable frame sampling.
- Frame-level image classification.
- Optional CLIP semantic matching.
- Optional OCR-based text extraction.
- Display of analysis results.
- CSV export.

The interface allows users to experiment with different video inputs and analysis configurations without manually executing each processing component.

---

## 9. Applications

Potential applications of the project include:

1. **Educational Content Analysis:** Extracting visual information and written text from educational videos.
2. **Digital Media Analysis:** Exploring visual content and text appearing in video frames.
3. **Multilingual Content Processing:** Extracting text from videos containing supported languages.
4. **Video Indexing:** Generating frame-level information that could support video search and organisation.
5. **Research and Experimentation:** Studying pretrained deep-learning models and computer vision pipelines.

These are potential applications; the prototype has not yet been validated for deployment in these domains.

---

## 10. Current Limitations

The current prototype has several limitations:

- It analyses sampled video frames rather than every frame.
- ResNet18 uses pretrained ImageNet categories.
- CLIP similarity scores are not calibrated confidence probabilities.
- OCR accuracy depends on image quality and installed language data.
- The current implementation does not perform full temporal understanding of video content.
- Model inference performance depends on available hardware.
- No formal benchmark or labelled-dataset evaluation has yet been completed.

---

## 11. Evaluation Plan

Future evaluation will use a labelled dataset to measure the performance of the individual components.

| Component | Proposed Evaluation |
|---|---|
| Image Classification | Accuracy, Precision, Recall and F1-score |
| OCR | Character Error Rate and Word Error Rate |
| Frame Processing | Average processing time per frame |
| CLIP | Ranking quality against
