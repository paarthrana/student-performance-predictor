# 🎓 Student Performance Predictor

A Machine Learning project that predicts a student's exam score using study-related and personal factors. This project demonstrates a complete supervised learning workflow, from data preprocessing to model evaluation.

---

## 📌 Project Overview

This project uses **Linear Regression** to predict the **Exam Score** of students based on features such as:

- Hours Studied
- Attendance
- Previous Scores
- Teacher Quality
- Motivation Level
- Family Income
- Internet Access
- And more...

The project is built to understand the complete machine learning pipeline rather than only training a model.

---

## 📂 Project Structure

```
student-performance-predictor/
│
├── data/
│   └── student_performance.csv
│
├── notebooks/
│   └── model.ipynb
│
├── src/
│   ├── preprocess.py
│   └── train.py
│
├── graphs/
│
├── models/
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---
## Dataset

Dataset: Student Performance Factors

Source: Kaggle

License: CC0 / MIT (depending on the original dataset source)

This project is intended for educational and portfolio purposes.

---

## ⚙️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

---

## 🔄 Machine Learning Workflow

1. Load Dataset
2. Handle Missing Values
3. Encode Categorical Features
4. Split Features and Target
5. Train-Test Split
6. Train Linear Regression Model
7. Evaluate Model

---

## 📊 Model Performance

| Metric | Value |
|---------|--------|
| MAE | **1.02** |
| MSE | **4.40** |
| R² Score | **0.69** |

### Interpretation

- Average prediction error is about **1 mark**.
- The model explains approximately **69%** of the variation in exam scores.

---

## 🚀 How to Run

Clone the repository

```bash
git clone <repository-url>
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python main.py
```

---

## 📈 Future Improvements

- Add Polynomial Regression
- Compare multiple ML models
- Save trained model using Joblib
- Build a prediction interface
- Deploy as a web application

---

## 👨‍💻 Author

**Paarth Rana**

