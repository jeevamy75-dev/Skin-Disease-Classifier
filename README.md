
# Skin Disease Classifier

A CNN-based Skin Disease Classification application built using Python, TensorFlow and Streamlit.

## Features
- Upload skin images in JPG, JPEG and PNG formats.
- Classify images into three categories:
  - BCC – Basal Cell Carcinoma
  - MEL – Melanoma
  - NV – Melanocytic Nevus
- Display model prediction and confidence score.
- Simple Streamlit user interface.

## Technologies Used
- Python
- TensorFlow
- CNN (Convolutional Neural Network)
- NumPy
- Streamlit
- Pillow

## Project Structure
- app.py – Streamlit application
- train_model.py – Model training code
- skin_disease_model.h5 – Trained CNN model
- labels.txt – Class labels
- requirements.txt – Dependencies

## Installation

1. Clone this repository.
2. Install dependencies:

   pip install -r requirements.txt

3. Run the application:

   python -m streamlit run app.py


## Application Screenshots

### Output 1
![Skin Disease Classifier Output 1](screenshots/skin-disease-output-1.png.png)

### Output 2
![Skin Disease Classifier Output 2](screenshots/skin-disease-output-2.png.png)

## Disclaimer
This project is developed for educational purposes only.
It is not a medical diagnostic tool. Please consult a
qualified dermatologist for medical evaluation.
