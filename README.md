# 🌸 Iris Flower Classification Using K-Nearest Neighbors (KNN)

> **DecodeLabs AI/ML Internship – Project 2**
> A supervised machine learning project implementing KNN classification on the Iris dataset.

---

## 📖 Table of Contents

1. [What is Machine Learning?](#what-is-machine-learning)
2. [What is Classification?](#what-is-classification)
3. [What is KNN?](#what-is-knn)
4. [The Iris Dataset](#the-iris-dataset)
5. [Project Structure](#project-structure)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Results](#results)
9. [Visualisations](#visualisations)
10. [Future Improvements](#future-improvements)

---

## 🤖 What is Machine Learning?

**Machine Learning (ML)** is a branch of Artificial Intelligence where a computer learns patterns from data instead of following hard-coded rules. Instead of a programmer writing every decision explicitly, the algorithm extracts knowledge from examples.

There are three main types:

| Type | Description | Example |
|------|-------------|---------|
| **Supervised** | Learns from labelled data (input + output) | Email spam detection |
| **Unsupervised** | Finds hidden patterns in unlabelled data | Customer segmentation |
| **Reinforcement** | Learns by trial and reward/penalty | Game-playing AI |

---

## 🎯 What is Classification?

**Classification** is a supervised learning task where the model assigns an input to one of several predefined **categories (classes)**.

- **Input** → A set of measurable features (numbers)
- **Output** → A discrete class label

> Example: Given petal length and width, predict whether a flower is *Setosa*, *Versicolor*, or *Virginica*.

---

## 🔍 What is KNN?

**K-Nearest Neighbors (KNN)** is one of the simplest, most intuitive ML algorithms.

### How it works:
1. Store all training examples.
2. When a new data point arrives, calculate its **distance** from every training point.
3. Select the **K closest** neighbours.
4. The majority class among those K neighbours is the **prediction**.

### Key Properties:
- **Non-parametric** – makes no assumptions about the data distribution.
- **Lazy learner** – no explicit training phase; computation happens at prediction time.
- **Distance metric** – commonly uses Euclidean distance: `d = √Σ(xᵢ - yᵢ)²`

### Choosing K:
- Small K → sensitive to noise (overfitting risk)
- Large K → smoother but potentially underfitting
- **Optimal K** is found by testing multiple values and picking the one with highest accuracy.

---

## 🌺 The Iris Dataset

The **Iris Dataset** was introduced by statistician Ronald Fisher in 1936. It is the "Hello World" of machine learning.

| Property | Value |
|----------|-------|
| Total Samples | 150 |
| Features | 4 |
| Classes | 3 (Setosa, Versicolor, Virginica) |
| Samples per class | 50 each |
| Source | `sklearn.datasets.load_iris()` |

### Features (all in centimetres):
1. **Sepal Length** – length of the outer flower leaf
2. **Sepal Width** – width of the outer flower leaf
3. **Petal Length** – length of the inner flower petal
4. **Petal Width** – width of the inner flower petal

---

## 📁 Project Structure

```
decode-lab-project_2/
├── data/                        # Dataset directory (sklearn loads automatically)
├── outputs/
│   ├── graphs/                  # All generated visualisations (PNG)
│   │   ├── k_value_vs_accuracy.png
│   │   ├── confusion_matrix.png
│   │   ├── accuracy_summary.png
│   │   ├── pair_plot.png
│   │   ├── feature_distribution.png
│   │   ├── class_distribution.png
│   │   └── correlation_heatmap.png
│   └── reports/                 # Report copies
├── screenshots/                 # Execution screenshots
├── iris_classification.py       # Main ML pipeline
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── report.md                    # Full internship report
└── presentation.md              # Presentation slides
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.10 or higher
- pip (Python package manager)

### Steps

```bash
# 1. Clone / navigate to the project directory
cd decode-lab-project_2

# 2. (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
# Run the complete ML pipeline
python iris_classification.py
```

**The script will:**
1. Load and analyse the Iris dataset
2. Preprocess (scale + split) the data
3. Test K = 1 to 20 and select the best K
4. Train the KNN model
5. Generate predictions
6. Evaluate with accuracy, precision, recall, F1
7. Save 7 visualisation graphs to `outputs/graphs/`
8. Print a complete pipeline summary

---

## 📊 Results

| Metric | Score |
|--------|-------|
| **Accuracy** | ≥ 96% |
| **Precision** | ≥ 96% |
| **Recall** | ≥ 96% |
| **F1-Score** | ≥ 96% |

> Results may vary slightly depending on the optimal K selected.

### Best K Value
The K optimisation loop tests every value from 1–20. The best K is selected automatically based on highest test accuracy.

---

## 🖼️ Visualisations

| Graph | File | Description |
|-------|------|-------------|
| Pair Plot | `pair_plot.png` | Scatter matrix of all feature pairs, coloured by species |
| Feature Distribution | `feature_distribution.png` | Violin plots per feature per class |
| Class Distribution | `class_distribution.png` | Bar chart showing balanced 50/50/50 split |
| Correlation Heatmap | `correlation_heatmap.png` | Inter-feature correlation matrix |
| K vs Accuracy | `k_value_vs_accuracy.png` | Line graph showing accuracy for K = 1–20 |
| Confusion Matrix | `confusion_matrix.png` | Heatmap of actual vs predicted labels |
| Accuracy Summary | `accuracy_summary.png` | Horizontal bar chart of all four metrics |

---

## 🔮 Future Improvements

1. **Additional Algorithms** – Compare KNN with SVM, Decision Tree, Random Forest
2. **Cross-Validation** – Use K-fold CV for more robust accuracy estimates
3. **Interactive Web App** – Build a Streamlit or Flask UI for live predictions
4. **Custom Dataset** – Apply the pipeline to real-world flower image data
5. **Distance Metrics** – Experiment with Manhattan, Minkowski, and Hamming distances
6. **Hyperparameter Tuning** – Use GridSearchCV for full parameter optimisation
7. **Model Export** – Save the trained model with `joblib` for deployment

---

## 📚 References

- Fisher, R.A. (1936). *The use of multiple measurements in taxonomic problems*
- Scikit-learn Documentation: https://scikit-learn.org/stable/datasets/toy_dataset.html
- DecodeLabs AI/ML Internship Program – Project 2 Brief
- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*

---

## 👤 Author

 NAME -: ABHINAV KUMAR 

 Email-: abhinavkumarjpg@gmail.com
 
AI/ML Intern – DecodeLabs

Batch-: 20026 summer internship ai& ds

---

*Submitted as part of the DecodeLabs Internship AI Project 2 requirement.*
