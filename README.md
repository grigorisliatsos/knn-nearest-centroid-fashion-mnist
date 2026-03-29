# 🧠 k-Nearest Neighbors & Nearest Centroid on Fashion-MNIST

This project implements and evaluates two classical machine learning classifiers: **k-Nearest Neighbors (kNN)** and **Nearest Centroid**, using the Fashion-MNIST dataset.

---

## 📌 Features

* Implementation from scratch (no sklearn classifiers)
* Multiple distance metrics:

  * Euclidean (L2)
  * Manhattan (L1)
  * Cosine
* Evaluation across:

  * Different values of k (1, 3, 5)
  * Different dataset sizes
* Performance analysis:

  * Accuracy
  * Confusion Matrix
  * Per-class accuracy
  * Execution time

---

## 📊 Dataset

* **Fashion-MNIST**
* 70,000 grayscale images (28×28)
* 10 classes (clothing items)
* Images are:

  * Normalized to [0,1]
  * Flattened to 784-dimensional vectors

---

## 📈 Experiments

### Models

* kNN (k = 1, 3, 5)
* Nearest Centroid

### Distance Metrics

* Euclidean
* Manhattan
* Cosine

### Analysis Includes

* Accuracy vs k
* Accuracy vs training size
* Confusion matrices
* Per-class accuracy
* Execution time comparison

---

## ⚖️ Key Findings

* kNN achieves higher accuracy (~0.86)
* Nearest Centroid is significantly faster but less accurate (~0.65)
* Manhattan distance performs best on large datasets
* Cosine distance provides a strong balance between speed and accuracy
* Demonstrates the trade-off between accuracy and computational cost

---

## ⚙️ How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## 📂 Project Structure

```
project/
│
├── main.py
├── requirements.txt
├── README.md
├── report.pdf
│
├── train5000_test500/
├── train10000_test1000/
├── train20000_test5000/
├── train30000_test5000/
├── train40000_test10000/
├── train50000_test10000/
```

---

## 📚 Academic Context

This project was developed as part of the course:

**Pattern Recognition & Statistical Learning**
Department of Informatics, Aristotle University of Thessaloniki

---

## 🚀 Future Improvements

* Dimensionality reduction (PCA)
* Use of deep learning models (CNN)
* Feature engineering instead of raw pixels
* Optimization of distance computations

---

## 👤 Author

**Grigoris Liatsos**
