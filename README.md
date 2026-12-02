# Image Classifier

An image classification web application developed using **Python, PyTorch, Torchvision, and Streamlit**. The application uses a pre-trained **ResNet18 Convolutional Neural Network (CNN)** to identify objects in uploaded images and display the Top-5 prediction results.

## 1. Project Overview

The Image Classifier allows users to upload an image in JPG, JPEG, or PNG format. The uploaded image is processed using a pre-trained ResNet18 model, which predicts the possible object categories found in the image.

The application displays the classification results together with their corresponding probability scores through a user-friendly web interface.

## 2. Project Objectives

The objectives of this project are:

- To implement image classification using a pre-trained ResNet18 model.
- To understand how PyTorch and Torchvision are used in deep learning applications.
- To apply image preprocessing techniques before model prediction.
- To perform image classification using Softmax probabilities.
- To display the Top-5 predicted classes with their probability scores.
- To develop an interactive image classification application using Streamlit.

## 3. Technologies and Libraries

The following technologies and libraries are used in this project:

| Technology / Library | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Torchvision | Pre-trained ResNet18 model and image transformations |
| Streamlit | Development of the web application interface |
| Pillow (PIL) | Image loading and processing |
| Pandas | Organising prediction results into a DataFrame |

## 4. Model Architecture

This project uses **ResNet18**, a pre-trained Convolutional Neural Network (CNN) available in Torchvision.

The model uses pre-trained weights from ImageNet and can classify images into 1,000 different categories.

**Model details:**
- Model: ResNet18
- Pre-trained weights: ResNet18_Weights.DEFAULT
- Dataset: ImageNet
- Number of output classes: 1,000
- Execution device: CPU
- Model mode: Evaluation mode

## 5. Image Preprocessing

Before classification, the uploaded image undergoes preprocessing using the recommended transformations provided by the pre-trained ResNet18 weights.

The preprocessing steps include:

1. Resize the image to 256 pixels.
2. Apply Center Crop to obtain a 224 × 224 image.
3. Convert the image into a PyTorch tensor.
4. Normalize the image using the ImageNet mean and standard deviation.

These transformations ensure that the uploaded image follows the input requirements of the pre-trained model.

## 6. Application Features

The application provides the following features:

- **Image Upload:** Supports JPG, JPEG, and PNG image formats.
- **Image Preview:** Displays the uploaded image.
- **Image Classification:** Uses the ResNet18 model to predict image categories.
- **Top-1 Prediction:** Displays the highest-probability predicted category.
- **Top-5 Predictions:** Displays the five most likely categories.
- **Probability Scores:** Shows the Softmax probability for each prediction.
- **Prediction Table:** Presents the classification results in tabular format.
- **Bar Chart:** Visualises the prediction probabilities.
- **User Interface:** Provides a blue-and-white themed interface developed using Streamlit.

## 7. Project Structure

```text
Cute-Image-Classifier/
│
├── app.py
│
└── README.md
```

## 8. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
```

### Step 2: Navigate to the Project Folder

```bash
cd Cute-Image-Classifier
```

### Step 3: Install Required Libraries

```bash
pip install streamlit torch torchvision pillow pandas
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

### Step 5: Access the Application

After running the command, Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open the URL in a web browser to access the application.

## 9. How to Use the Application

1. Open the Cute Image Classifier application.
2. Click the image upload section.
3. Select an image in JPG, JPEG, or PNG format.
4. Wait for the ResNet18 model to process the uploaded image.
5. View the Top-1 prediction and its probability score.
6. Review the Top-5 predictions.
7. Examine the prediction table and probability bar chart.

## 10. Expected Output

The application generates the following outputs after an image is uploaded:

- Uploaded image preview.
- Top-1 predicted image category.
- Confidence score based on Softmax probability.
- Top-5 predicted categories.
- Prediction probability table.
- Probability bar chart.

**Note:** The displayed Softmax probabilities represent the model's predicted scores and should not be interpreted as guaranteed probabilities of classification correctness.

## 11. Learning Outcomes

Through this project, I gained practical experience in:

- Implementing a pre-trained CNN model using PyTorch.
- Understanding transfer learning and image classification.
- Applying image preprocessing and tensor transformations.
- Using Softmax to obtain prediction probabilities.
- Extracting the Top-5 predictions from model outputs.
- Integrating a deep learning model into a Streamlit web application.

## 12. Acknowledgement

This project uses the pre-trained ResNet18 model and ImageNet weights provided by Torchvision.

**References:**
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Torchvision Documentation](https://pytorch.org/vision/stable/index.html)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

**Project:** Image Classifier  
**Framework:** PyTorch and Streamlit  
**Model:** ResNet18  
**Classification Type:** Image Classification
