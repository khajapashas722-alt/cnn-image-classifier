# 🖼️ Image Classification using CNN

🚀 Deep Learning project to classify images into 10 categories using a Convolutional Neural Network (CNN) with data augmentation and regularization techniques.

---

## 📌 Overview

This project implements an end-to-end image classification system using a Convolutional Neural Network (CNN) trained on the CIFAR-10 dataset.

The model is capable of predicting the class of an input image provided by the user, making it an interactive and practical deep learning application.

---

## 🎯 Objective

- Build a robust CNN model for image classification  
- Improve generalization using modern deep learning techniques  
- Enable real-time prediction on custom user-provided images  

---

## 🧠 Model Architecture

The CNN model consists of:

- Convolutional layers for feature extraction  
- Batch Normalization for stable training  
- MaxPooling layers for dimensionality reduction  
- Dropout for regularization  
- Fully connected dense layers for classification  

---

## ⚙️ Techniques Used

- Data Augmentation (Random Flip, Rotation, Zoom)  
- Batch Normalization  
- Dropout Regularization  
- Early Stopping to prevent overfitting  
- Model Saving for reuse  

---

## 📊 Dataset

- CIFAR-10 Dataset  
- 60,000 images (32x32 RGB)  
- 10 classes:
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck


---

## 📈 Results

- Achieved strong classification performance on test data  
- Improved generalization using regularization techniques  
- Stable training using Batch Normalization  

---

## 🧪 Features

- ✅ End-to-end deep learning pipeline  
- ✅ User input image prediction  
- ✅ Robust training with callbacks  
- ✅ Model persistence (save/load)  

---

## 💻 How It Works

1. Train CNN on CIFAR-10 dataset  
2. Save trained model  
3. User inputs an image path  
4. Model predicts class with confidence score  

---

## ▶️ How to Run

### 1️⃣ Install dependencies
```
pip install tensorflow numpy pillow
```


### 2️⃣ Run the script
```
python cnn.py
```


### 3️⃣ Provide image path
```
Enter image path: test.jpg
```


---

## 📂 Project Structure
cnn-image-classifier/
│
├── cnn.py # Main model script
├── cnn_model.h5 # Saved model
├── README.md # Documentation


---

## 💡 Key Insights

- Data augmentation significantly improves model performance  
- Batch normalization stabilizes training  
- Dropout helps reduce overfitting  
- CNN automatically extracts spatial features from images  

---

## 🚀 Future Improvements

- Use transfer learning (ResNet, EfficientNet)  
- Improve accuracy with deeper architectures  
- Build a web app using Streamlit  
- Add confusion matrix visualization  

---

## 💼 Business Applications

- Image recognition systems  
- Quality inspection in manufacturing  
- Medical image analysis  
- Autonomous systems  

---

## 👨‍💻 Author

Khaja Pasha  

- GitHub: https://github.com/khajapashas722-alt

---