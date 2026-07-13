# 🏥 Medical Insurance Cost Prediction (Advanced Regression)

An end-to-end Machine Learning project to predict medical insurance costs. This project demonstrates clean data workflows, advanced feature engineering, and rigorous validation strategies to prevent overfitting.

---

## 📈 Executive Summary & Results
* **Baseline Linear Regression:** ~80.00% R² Score
* **Final Polynomial Regression (Degree 2):** **87.34% R² Score on the UNSEEN Test Set** 🥇
* **Key Takeaway:** Moving from linear to polynomial features captured the non-linear relationships in the dataset, boosting performance by over 7%.

---

## 🛠️ Complete Machine Learning Pipeline

### 1. Data Splitting & Validation Strategy
To guarantee that the model generalizes well and avoids overfitting, the data was rigorously split into three distinct sets:
* **Train Set:** Used for model training and fitting parameters.
* **Dev (Validation) Set:** Used for Hyperparameter tuning (evaluating different Polynomial Degrees from 1 to 9).
* **Test Set:** Kept completely hidden until the final cell to measure true performance.

### 2. Feature Engineering & Tuning
* Analyzed feature interactions and handled categorical variables using professional encoding techniques.
* Plotting the Train vs. Dev R² scores across multiple degrees clearly identified **Degree 2** as the optimal sweet spot before extreme overfitting took over (at Degree 3+).

### 3. Model Training & Evaluation
* Trained a Scikit-Learn `LinearRegression` model on the transformed polynomial features.
* Evaluated using both **R² Score** and **Mean Squared Error (MSE)** to ensure stable predictions.

---

## 💻 Tech Stack & Libraries
* **Language:** Python
* **ML Framework:** Scikit-Learn (PolynomialFeatures, LinearRegression, train_test_split)
* **Data Manipulation:** Pandas & NumPy
* **Visualization:** Matplotlib & Seaborn
