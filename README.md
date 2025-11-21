# Machine Learning Series - Day 1: Binary Classification with Logistic Regression

This repository contains practical implementations and learning materials for Machine Learning, progressing from basic to advanced concepts. This is Day 1 of the series, focusing on binary classification using Logistic Regression.

## 📚 About This Series

This is a comprehensive ML learning series that covers fundamental to advanced machine learning concepts through hands-on implementations. Each day builds upon previous knowledge, providing practical examples and real-world applications.

## 📁 Day 1: Binary Classification - Student Placement Prediction

### Overview
This notebook demonstrates a complete binary classification workflow using Logistic Regression to predict student placement outcomes based on CGPA and IQ scores.

### What You'll Learn
- Data loading and exploration
- Exploratory Data Analysis (EDA)
- Feature selection and engineering
- Train-test splitting
- Data scaling/standardization
- Model training with Logistic Regression
- Model evaluation
- Decision boundary visualization
- Model persistence (saving/loading)

### Dataset
The dataset (`placement.csv`) contains 100 student records with the following features:
- **CGPA**: Student's Cumulative Grade Point Average
- **IQ**: Intelligence Quotient score
- **Placement**: Binary outcome (0 = Not Placed, 1 = Placed)

### Key Concepts Covered

#### 1. Data Preprocessing
```python
# Removing unnecessary columns
df = df.iloc[:,1:]  # Skip the first column (index)
```

#### 2. Feature Engineering
```python
X = df.iloc[:,0:2]  # Features: CGPA and IQ
y = df.iloc[:,-1]   # Target: Placement status
```

#### 3. Data Splitting
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1)
```

#### 4. Feature Scaling
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

#### 5. Model Training
```python
from sklearn.linear_model import LogisticRegression
clf = LogisticRegression()
clf.fit(X_train, y_train)
```

#### 6. Model Evaluation
```python
from sklearn.metrics import accuracy_score
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
```

### Results
The model achieves **80% accuracy** on the test set, demonstrating effective binary classification of student placement outcomes.

### Visualizations
The notebook includes:
- Scatter plot showing the relationship between CGPA, IQ, and placement status
- Decision boundary visualization showing how the model separates the two classes

### Model Persistence
```python
import pickle
pickle.dump(clf, open('model.pkl', 'wb'))
```

## 🛠️ Technologies Used
- **Python 3.x**
- **NumPy**: Numerical computing
- **Pandas**: Data manipulation and analysis
- **Matplotlib**: Data visualization
- **Scikit-learn**: Machine learning algorithms
- **mlxtend**: Extended ML utilities (decision boundary plotting)
- **Pickle**: Model serialization

## 🚀 Getting Started

### Prerequisites
```bash
pip install numpy pandas matplotlib scikit-learn mlxtend
```

### Running the Notebook
1. Clone the repository
2. Ensure `placement.csv` is in the same directory
3. Open `ML_Day_1.ipynb` in Jupyter Notebook or Google Colab
4. Run all cells sequentially

## 📊 Project Structure
```
.
├── ML_Day_1.ipynb      # Main notebook
├── placement.csv       # Dataset
├── model.pkl          # Saved model (generated)
└── README.md          # This file
```

## 🔍 Key Takeaways
- Understanding the complete ML workflow from data loading to model deployment
- Importance of data scaling in distance-based algorithms
- Visualization techniques for binary classification
- Model evaluation and interpretation
- Saving models for future use

## 📈 Future Improvements
- Cross-validation for more robust evaluation
- Hyperparameter tuning
- Feature engineering (polynomial features, interaction terms)
- Comparison with other classification algorithms
- Handling class imbalance if present

## 👨‍💻 Author
**Anas Raheem**  
Email: anasraheem@obrixlabs.com  
Repository: [Machine Learning Series](https://github.com/anasraheem/ml-1)

## 📝 License
This project is open source and available for educational purposes.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## ⭐ Show Your Support
If you find this helpful, please give it a star!

---

**Note**: This is Day 1 of an ongoing series. Stay tuned for more advanced topics including regression, ensemble methods, neural networks, and deep learning applications.