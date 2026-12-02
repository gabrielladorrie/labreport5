# 🧠 VisionAI – Intelligent Image Classification System

## 1. Project Overview

VisionAI is an Artificial Intelligence (AI) Image Classification System developed using **Python, Streamlit, and PyTorch**. The system allows users to upload images and automatically identifies the objects contained in them using a pre-trained **ResNet18 deep learning model**.

The application analyses uploaded images and generates the Top-5 predicted categories with their corresponding probability percentages. It also provides a visual representation of the classification results through probability distribution charts and detailed prediction tables.

The system uses the ImageNet dataset, which contains 1,000 classification categories, to recognise different objects.

## 2. Project Objectives

The main objectives of this project are:

- To develop an interactive image classification application using Streamlit.
- To implement a pre-trained ResNet18 model for image recognition.
- To apply image preprocessing techniques before performing classification.
- To generate the Top-5 predicted categories with probability percentages.
- To visualise classification results using charts and tables.
- To evaluate the classification performance using different test images.

## 3. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Development of the web application interface |
| PyTorch | Deep learning framework |
| Torchvision | Pre-trained ResNet18 model and image transformations |
| PIL (Pillow) | Image loading and conversion |
| Pandas | Organising classification results |
| ImageNet | Pre-trained model classification dataset |

## 4. Deep Learning Model

**Model: ResNet18**

ResNet18 is a Convolutional Neural Network (CNN) architecture that uses residual connections to improve the learning process in deep neural networks.

This project uses the pre-trained ResNet18 model with ImageNet weights through Torchvision.

**Model configuration:**
- Model architecture: ResNet18
- Pre-trained weights: ImageNet (DEFAULT)
- Number of classification categories: 1,000
- Input image size: 224 × 224 pixels
- Processing device: CPU
- Model mode: Evaluation mode

## 5. System Features

The VisionAI application provides the following features:

1. **Image Upload:** Users can upload images in JPG, JPEG, or PNG formats.
2. **Image Preview:** Displays the uploaded image before or during classification.
3. **AI Prediction Result:** Displays the most likely predicted category.
4. **Prediction Confidence:** Shows the probability percentage of the highest-ranked prediction.
5. **Top-5 Predictions:** Displays the five most likely classification categories.
6. **Probability Distribution:** Presents a bar chart showing the probability of each predicted category.
7. **Detailed Results:** Displays the classification categories and their corresponding probabilities in a table.
8. **Image Information:** Displays the uploaded filename, image dimensions, and processing device.

## 6. Classification Process Workflow

The system follows a series of processes to classify uploaded images.

### Process Flow

1. **Image Upload**

   The user uploads an image through the Streamlit file uploader.

2. **Image Loading and Conversion**

   The PIL library opens the uploaded image and converts it into RGB format.

3. **Image Preprocessing**

   The image undergoes the following transformations:
   - Resize to the recommended dimensions.
   - Centre crop to 224 × 224 pixels.
   - Convert the image into a PyTorch tensor.
   - Normalise the image using ImageNet mean and standard deviation values.

4. **Model Loading**

   The pre-trained ResNet18 model is loaded using Torchvision with ImageNet weights. The model is configured in evaluation mode and runs on the CPU.

5. **Image Classification (Inference)**

   The preprocessed image is passed into the ResNet18 model to generate classification scores for 1,000 ImageNet categories.

6. **Probability Calculation**

   The Softmax function converts the model's output scores into probability values.

7. **Top-5 Predictions**

   The system uses `torch.topk()` to select the five categories with the highest probability values.

8. **Results Presentation**

   Streamlit displays the uploaded image, most likely prediction, confidence percentage, Top-5 predictions, probability distribution chart, and detailed results table.

### Main Python Functions

| Function | Purpose |
|---|---|
| `Image.open()` | Opens the uploaded image |
| `.convert("RGB")` | Converts the image into RGB format |
| `weights.transforms()` | Applies image preprocessing |
| `models.resnet18()` | Loads the pre-trained ResNet18 model |
| `model(input_batch)` | Performs image classification |
| `F.softmax()` | Converts classification scores into probabilities |
| `torch.topk()` | Selects the Top-5 predictions |
| `st.dataframe()` | Displays the prediction results in a table |
| `st.bar_chart()` | Visualises the probability distribution |

## 7. Installation and Execution

### Prerequisites

Ensure that Python and pip are installed on your computer.

### Step 1: Clone the Repository

```bash
git clone https://github.com/gabrielladorrie/labreport5.git
```

Navigate to the project directory:

```bash
cd labreport5
```

### Step 2: Install Required Libraries

```bash
pip install streamlit torch torchvision pillow pandas
```

### Step 3: Run the Streamlit Application

Execute the following command in the terminal:

```bash
streamlit run app.py
```

### Step 4: Access the Application

Streamlit will automatically open the application in your default browser.

If it does not open automatically, access:

```text
http://localhost:8501
```

### Step 5: Test the System

1. Upload an image in JPG, JPEG, or PNG format.
2. Wait for the AI model to process the image.
3. View the most likely prediction and confidence percentage.
4. Examine the Top-5 predictions.
5. Analyse the probability distribution chart and detailed results table.
6. Repeat the process using different images.

**Note:** The pre-trained ImageNet weights may be downloaded automatically during the first execution.

## 8. Experimental Results and Classification Analysis

The system was tested using five different images to evaluate its image recognition capabilities.

The test images included a cat, rose, motorcycle, school bus, and apple.

### 8.1 Summary of Classification Results

| Test Image | Actual Object | Top Prediction | Confidence |
|---|---|---|---:|
| Cat | Cat | Tabby | 92.13% |
| Rose | Rose | Bell pepper | 63.85% |
| Motorcycle | Motorcycle | Moped | 52.52% |
| School Bus | School Bus | School Bus | 99.17% |
| Apple | Apple | Granny Smith | 99.08% |

### 8.2 Test Images and Classification Output

The following images were used to test the VisionAI application. The corresponding screenshots demonstrate the prediction results generated by the ResNet18 model.

#### Test 1: Cat Image

**Uploaded Test Image:**

![Cat Test Image](https://github.com/gabrielladorrie/labreport5/blob/main/cat.jpg)

**Classification Output:**

[View Cat Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20Output%20-Cat.png)

[View Additional Cat Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20Output%20-%20Cat%202.png)

#### Test 2: Rose Image

**Uploaded Test Image:**

![Rose Test Image](https://github.com/gabrielladorrie/labreport5/blob/main/rose.jpg)

**Classification Output:**

[View Rose Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20output%20-rose.png)

[View Additional Rose Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20output%20-%20rose%202.png)

#### Test 3: Motorcycle Image

**Uploaded Test Image:**

![Motorcycle Test Image](https://github.com/gabrielladorrie/labreport5/blob/main/motorcycle.jpg)

**Classification Output:**

[View Motorcycle Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20output%20-%20motorcycle.png)

[View Additional Motorcycle Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20output-%20motorcycle%202.png)

#### Test 4: School Bus Image

**Uploaded Test Image:**

![School Bus Test Image](https://github.com/gabrielladorrie/labreport5/blob/main/school%20bus.jpg)

**Classification Output:**

[View School Bus Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20output%20-school%20bus.png)

[View Additional School Bus Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20output%20-%20school%20bus%202.png)

#### Test 5: Apple Image

**Uploaded Test Image:**

![Apple Test Image](https://github.com/gabrielladorrie/labreport5/blob/main/apple.jpg)

**Classification Output:**

[View Apple Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20output%20-%20apple.png)

### 8.3 Discussion of Classification Results

**Test 1: Cat Image**

The system successfully identified the uploaded cat image as a *tabby*, with a probability of 92.13%. The second prediction was tiger cat at 4.11%, followed by Egyptian cat at 2.57%.

This indicates that ResNet18 was able to recognise the cat's visual characteristics and classify it correctly. The high probability suggests that the model was relatively confident about its prediction.

**Test 2: Rose Image**

The uploaded image contained a red rose. However, the system classified it as *bell pepper*, with a probability of 63.85%.

Other predictions included hummingbird (5.49%), hip (5.33%), ice lolly (2.72%), and pot (1.64%).

This result demonstrates that the model did not correctly recognise the flower. One possible reason is that the red colour and visual patterns of the rose may have caused confusion with other ImageNet categories.

**Test 3: Motorcycle Image**

The system classified the motorcycle image as *moped*, with a probability of 52.52%, while *motor scooter* received 44.66%.

Although both predictions are related to two-wheeled vehicles, the model did not identify the exact motorcycle category. The relatively small difference between the two probabilities indicates that the model was uncertain when distinguishing between similar vehicle types.

**Test 4: School Bus Image**

The system correctly identified the uploaded school bus image as *school bus*, achieving a probability of 99.17%.

The remaining predictions, including minibus (0.51%) and passenger car (0.12%), received very low probabilities.

This demonstrates that ResNet18 performed very well when recognising an object with distinctive visual features, such as the yellow colour, large body, and overall structure of a school bus.

**Test 5: Apple Image**

The uploaded apple image was correctly classified as *Granny Smith*, with a probability of 99.08%.

The other predictions, such as pomegranate (0.37%), bell pepper (0.21%), orange (0.05%), and buckeye (0.03%), received significantly lower probabilities.

This indicates that the model was highly confident in recognising the apple based on its visual characteristics.

### 8.4 Classification Confidence Levels

The classification confidence level represents how strongly the model favours a particular category when making its prediction.

The results are grouped into three confidence levels:

| Confidence Level | Percentage Range | Interpretation |
|---|---:|---|
| High | 80%–100% | Strong confidence in the top prediction |
| Moderate | 50%–79.99% | Some confidence, but possible confusion with other categories |
| Low | Below 50% | Relatively low confidence in the top prediction |

Based on the five experiments:

- **High confidence:** Cat (92.13%), school bus (99.17%), and apple (99.08%).
- **Moderate confidence:** Rose (63.85%) and motorcycle (52.52%).
- **Low confidence:** None of the five experiments produced a top prediction below 50%.

Overall, three out of five images received high-confidence predictions. However, only three images were correctly classified according to their actual objects.

This demonstrates that a high prediction probability does not necessarily guarantee that the classification is correct.

### 8.5 Overall Discussion

Based on the experiments, the VisionAI Image Classification System successfully demonstrated its ability to classify different types of images using the ResNet18 deep learning model.

The school bus and apple images achieved the highest confidence levels of 99.17% and 99.08%, respectively. The cat image also received a high confidence level of 92.13%.

However, the rose and motorcycle images produced less accurate classifications. The rose was incorrectly classified as a bell pepper, while the motorcycle was classified as a moped.

These results suggest that the model may have difficulty distinguishing between certain objects or identifying categories that are not adequately represented by its training dataset.

In addition, the Top-5 prediction feature provides alternative classifications, allowing users to compare the model's predictions.

**Important:** The confidence percentages represent the model's predicted probabilities, not the actual classification accuracy. The 3 out of 5 correctly classified images represent the results of these five selected test cases only, rather than a formal evaluation of the model's overall accuracy.

## 9. Additional Application Testing and Execution Evidence

Apart from the five main experiments, additional images were used to demonstrate the application's ability to process different image categories.

### 9.1 Dog Image Testing

The dog image was also used as an additional test to examine the model's image recognition capabilities.

**Uploaded Dog Image:**

![Dog Test Image](https://github.com/gabrielladorrie/labreport5/blob/main/Dog.jpg)

**Classification Output:**

[View Dog Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20Output%20-%20Dog.png)

[View Additional Dog Classification Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20output-dog%202.png)

This additional experiment demonstrates how the system generates predictions for another image category. The predicted category and confidence should be interpreted based on the actual output displayed in the application.

### 9.2 Successful Application Execution

The following screenshots provide evidence that the VisionAI Streamlit application was successfully executed.

**VisionAI Homepage:**

[View VisionAI Homepage Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20VisionAI%20homepage.png)

**Successful Application Execution:**

[View Successful Application Execution Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20showing%20successful%20application%20execution.png)

**Probability Distribution and Classification Results:**

[View Probability Distribution Screenshot](https://github.com/gabrielladorrie/labreport5/blob/main/Screenshot%20showing%20successful%20application%20execution%20%28probability%29.png)

These screenshots demonstrate the application's main interface, successful image processing, and visual presentation of classification probabilities.

## 10. Limitations and Possible Improvements

### Limitations

- The system is limited to the 1,000 categories available in the ImageNet classification dataset.
- The model may incorrectly classify objects with similar visual characteristics.
- The model may struggle with objects that are not well represented in its training dataset.
- The application processes images using CPU, which may result in slower processing compared with GPU execution.
- Prediction confidence does not always indicate the correctness of a classification.

### Possible Improvements

- Fine-tune the ResNet18 model using a more specific dataset.
- Introduce additional training images for categories that are difficult to recognise.
- Evaluate the model using a larger and more diverse test dataset.
- Explore alternative CNN architectures for comparison.
- Implement GPU processing to improve inference speed where suitable hardware is available.

## 11. Conclusion

In conclusion, VisionAI successfully demonstrates the implementation of an AI-based image classification system using the pre-trained ResNet18 model and PyTorch framework.

The application provides an interactive platform where users can upload images and receive classification results through prediction confidence percentages, Top-5 predictions, probability distribution charts, and detailed result tables.

The five experimental tests demonstrated that the model performed well in recognising certain objects, particularly cats, school buses, and apples. However, the results also revealed limitations when identifying objects with similar visual characteristics.

Overall, this project provides practical experience in deep learning, image preprocessing, transfer learning, model inference, and interactive application development using Streamlit.

---

**Developed using Python, Streamlit, PyTorch and ResNet18.**

🧠 VisionAI – Intelligent • Accurate • Efficient
