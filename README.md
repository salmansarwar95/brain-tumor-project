# AI-Based Brain Tumor Classification

A deep-learning web application that classifies brain MRI images into **Tumor** and **No Tumor** categories using transfer learning with VGG16. The application is built with Streamlit and provides an interactive interface for uploading an image and viewing the model's prediction and confidence score.

> **Medical disclaimer:** This project is an academic demonstration, not a medical device. It is not clinically validated and must not be used to diagnose, rule out, or make treatment decisions about brain tumors. Consult qualified medical professionals for medical interpretation.

## Project Overview

The system uses a VGG16 convolutional neural network (CNN) as a feature extractor and a custom classification head for binary prediction. Users can upload a brain MRI image in JPG, JPEG, or PNG format. The image is resized and normalized before inference.

### Key Features

- Upload brain MRI images through a Streamlit interface.
- Binary classification: **Tumor** or **No Tumor**.
- Display a prediction and model confidence score.
- Show an inconclusive result for scores close to the decision threshold.
- Provide a warning when the uploaded image does not match the application's simple MRI-like colour-channel heuristic.
- Responsive, dark-themed web interface.

## Model Architecture

The application reconstructs the model using VGG16 with ImageNet weights and a custom classification head:

1. VGG16 convolutional base (include_top=False).
2. Flatten layer.
3. Dense layer with 128 units and ReLU activation.
4. Dropout layer (0.3).
5. Dense output layer with sigmoid activation.

**Input shape:** 128 × 128 × 3  
**Task:** Binary classification  
**Optimizer:** Adam  
**Loss function:** Binary cross-entropy

The trained weights are loaded from brain_tumor.keras.

## Image Processing and Prediction

1. The uploaded image is converted to RGB.
2. The image is resized to 128 × 128 pixels.
3. Pixel values are normalized by dividing by 255.
4. The model produces a sigmoid score.
5. The application interprets the score using a 0.5 decision threshold. Scores between 0.47 and 0.53 are displayed as inconclusive.

The MRI-like image check is a basic heuristic based on colour-channel statistics. It is not a reliable MRI authenticity check and does not guarantee that an image is a valid medical scan.

## Reported Performance

The Streamlit application displays the following training and validation metrics:

| Metric | Reported value |
|---|---:|
| Training accuracy | 99% |
| Validation accuracy | 97% |
| Training loss | 0.02 |
| Validation loss | 0.06 |

A separate project research report records the following test-set results:

| Metric | Reported value |
|---|---:|
| Test accuracy | 98.62% |
| Precision | 98.04% |
| Recall | 99.27% |
| F1-score | 98.65% |

These figures come from separate reported evaluation stages and should not be treated as interchangeable. Results depend on the dataset and evaluation procedure; they do not establish clinical performance.

## Technology Stack

- Python
- TensorFlow (CPU package)
- Keras / VGG16
- Streamlit
- NumPy
- OpenCV
- Pillow

## Repository Structure

    brain-tumor-project/
    ├── app.py
    ├── brain_tumor.ipynb
    ├── brain_tumor.keras
    ├── requirements.txt
    └── README.md

## Run Locally

### 1. Clone the repository

    git clone https://github.com/salmansarwar95/brain-tumor-project.git
    cd brain-tumor-project

### 2. Create and activate a virtual environment

**Windows:**

    python -m venv venv
    venv\Scripts\activate

**macOS / Linux:**

    python3 -m venv venv
    source venv/bin/activate

### 3. Install dependencies

    pip install -r requirements.txt

### 4. Start the application

    streamlit run app.py

The application will open in your browser. Make sure the model weights file brain_tumor.keras is present in the project root.

## Deployment

The application has been deployed using Streamlit Community Cloud.

**Live application:** [Add the deployed Streamlit URL here]

## Limitations

- The model performs binary classification only.
- The project has not undergone clinical validation.
- Dataset coverage and diversity may limit generalization to images from other sources or populations.
- The colour-channel heuristic is not a robust out-of-distribution or MRI validation system.
- The prediction and confidence score should not be interpreted as a clinical diagnosis.

## Future Improvements

- Extend the model to classify multiple tumor types.
- Add explainability methods such as Grad-CAM.
- Evaluate on larger, more diverse, multi-institutional datasets.
- Conduct appropriate clinical validation before considering any clinical use.
- Improve input validation and model robustness.

## Project Team

| Name | Role | Roll Number |
|---|---|---|
| Salman Sarwar | Team Leader | F23BARIN1M01045 |
| M. Zohaib Malik | Team Member | F23BARIN1M01017 |
| M. Nadeem | Team Member | F23BARIN1M01025 |
| M. Maaz | Team Member | F23BARIN1M01009 |
| Adeeba Noreen | Team Member | F23BARIN1M01010 |
| Ume Rubab | Team Member | F23BARIN1M01004 |

## Academic Information

- **Program:** Bachelor of Science in Artificial Intelligence (BSAI)
- **Department:** Artificial Intelligence
- **University:** The Islamia University of Bahawalpur
- **Supervisor / Instructor:** Mr. Muzammil ur Rehman

---

This project was developed for academic and learning purposes as an implementation of deep learning and transfer learning in medical-image classification.
