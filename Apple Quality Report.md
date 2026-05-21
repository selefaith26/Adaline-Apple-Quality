# Bad Apple Detector Using Adaline
## Technical Report — Machine Learning Assignment
### CST 545 - Grand Canyon University
#### Ortasele Aisuan
---

## Problem Statement

Resellers and distributors lose significant revenue when bad apples are mixed into shipments intended for retail. Manually inspecting thousands of apples is time-consuming and inconsistent. This project builds an Adaptive Linear Neuron (Adaline) machine learning model that classifies apples as good or bad based on seven measurable physical characteristics; Size, Weight, Sweetness, Crunchiness, Juiciness, Ripeness, and Acidity. The goal is to automate quality detection so bad apples are reliably flagged before reaching consumers.

---

## Algorithm of the Solution

The solution uses Adaline, a supervised binary classification algorithm. Unlike the basic Perceptron which updates weights using class labels directly, Adaline updates weights based on the continuous linear activation output before thresholding, minimizing Mean Squared Error through gradient descent. This produces smoother, more stable learning (Raschka, Liu, & Mirjalili, 2022). Labels are encoded as good = 1 and bad = -1. Features are standardized so all inputs are on the same scale, which is critical for gradient descent convergence. The model is trained on 80% of the data and evaluated on the remaining 20%.

---

## 1. Data Setup and Exploration

```python
df = pd.read_csv('apple_quality.csv')
df = df.dropna(subset=['Quality'])
df = df[df['Quality'].isin(['good', 'bad'])]
```

**Output:**
```
Dataset shape  : (4000, 9)
Good apples    : 2004
Bad apples     : 1996
Missing values : 0
```

The dataset contains 4,000 apple samples with 7 numerical features and a binary quality label. The classes are nearly perfectly balanced, 2,004 good and 1,996 bad, meaning no oversampling is needed. No missing values were found after removing the trailing metadata row.

---

## 2. Preparing Training and Testing Sets

```python
X = df[feature_cols].values.astype(float)
y = np.where(df['Quality'].values == 'good', 1, -1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler      = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std  = scaler.transform(X_test)
```

**Output:**
```
Training samples : 3200
Test samples     : 800
```

The data is split 80% training and 20% testing with stratification to preserve class balance. Standardization is applied so all features have mean 0 and standard deviation 1. The scaler is fit only on training data and applied to test data to prevent data leakage (Raschka, Liu, & Mirjalili, 2022).

---

## 3. Building the Adaline Model

```python
class Adaline:
    def __init__(self, eta=0.01, n_iter=200):
        self.eta    = eta       # learning rate
        self.n_iter = n_iter    # training epochs

    def fit(self, X, y):
        self.w_  = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.b_  = 0.0
        self.losses_ = []
        for _ in range(self.n_iter):
            output   = self.net_input(X)
            errors   = y - output
            self.w_ += self.eta * 2.0 * X.T.dot(errors) / X.shape[0]
            self.b_ += self.eta * 2.0 * errors.mean()
            self.losses_.append((errors ** 2).mean())
        return self

    def predict(self, X):
        return np.where(self.net_input(X) >= 0.5, 1, -1)
```

**Output:**
```
Learning rate : 0.01
Epochs        : 100
Final MSE     : 0.7275
```

![Learning Curve](outputs/plot1_learning_curve.png)

The MSE decreases steadily across epochs confirming that gradient descent is converging correctly.

---

## 4. Improving the Model

```python
for lr in [0.001, 0.01, 0.05, 0.1]:
    m = Adaline(eta=lr, n_iter=100)
    m.fit(X_train_std, y_train)
```

**Output:**
```
eta=0.001  loss=0.9036  acc=49.9%
eta=0.01   loss=0.7275  acc=58.7%
eta=0.05   loss=0.6961  acc=63.4%
eta=0.1    loss=0.6960  acc=63.5%
```

![Improved Model](outputs/plot2_improved_model.png)

Very small learning rates fail to converge meaningfully. A learning rate of 0.05 with 200 epochs achieves the best balance of convergence and accuracy and is selected as the final model.

---

## 5. Output Interpretation

```python
scores = best.net_input(X_train_std)
# Score >= 0.5 → predicted GOOD
# Score <  0.5 → predicted BAD
```

**Output:**
```
Score range  : -2.071 to 1.904
Score >= 0.5 : predicted GOOD
Score <  0.5 : predicted BAD
```

![Score Distribution](outputs/plot3_score_distribution.png)

The score distributions for good and bad apples overlap significantly in the middle range. This overlap explains why the model's accuracy is moderate, the apple features do not separate cleanly in linear space, which is a known limitation of Adaline.

---

## 6. Estimate Errors

```python
train_acc = accuracy_score(y_train, y_train_pred)
test_acc  = accuracy_score(y_test,  y_test_pred)
```

**Output:**
```
Training accuracy : 63.5%    Training error : 36.5%
Test accuracy     : 63.4%    Test error     : 36.6%
```

The gap between training accuracy (63.5%) and test accuracy (63.4%) is negligible, indicating the model is not overfitting. It generalizes consistently to unseen data. The overall 63% accuracy reflects the linear model's limitation on this non-linearly separable dataset.

---

## 7. Making Predictions Using the Test Set

```python
y_test_pred = best.predict(X_test_std)
print(classification_report(y_test, y_test_pred,
      target_names=['bad', 'good']))
```

**Output:**
```
#      Actual     Predicted    Score      Result
0      good       bad          0.352      WRONG
1      good       bad          -0.502     WRONG
2      bad        bad          0.311      CORRECT
3      good       bad          0.243      WRONG
6      bad        bad          0.049      CORRECT
7      good       good         0.640      CORRECT

Classification Report:
          precision  recall  f1-score  support
bad           0.58    0.93      0.72      399
good          0.84    0.33      0.48      401
accuracy                        0.63      800
```

The model has high recall for bad apples (93%) meaning it catches almost all bad apples. From a business perspective this conservative bias is valuable, it is better to over-reject than to ship a bad apple to a customer.

---

## 8. Model Verification

```python
cm = confusion_matrix(y_test, y_test_pred)
```

**Output:**
```
True Negative  (bad  → bad)  : 373
False Positive (bad  → good) :  26
False Negative (good → bad)  : 267
True Positive  (good → good) : 134
```

![Confusion Matrix](outputs/plot4_confusion_matrix.png)

![Feature Weights](outputs/plot5_feature_weights.png)

The confusion matrix shows the model generates very few False Positives, only 26 bad apples were incorrectly labeled good. The feature weight chart shows Sweetness and Size are the strongest predictors of a good apple while Acidity and Ripeness push predictions toward bad.

---

## 9. Final Apple Quality Identification Results

**Output:**
```
Total apples tested  : 800
Correctly classified : 507 (63.4%)
Misclassified        : 293 (36.6%)
Bad apples caught    : 373/399 (93.5%)
Overall accuracy     : 63.4%
```

---

## Analysis of Findings

The Adaline model achieves 63.4% overall accuracy on the test set. While moderate, the model's 93.5% recall for bad apples makes it practically useful as a conservative quality screen, it reliably catches bad apples at the cost of over-rejecting some good ones. The score distribution plot confirms that the apple features do not form cleanly separable groups in linear space, which is the core limitation of the linear Adaline model. The feature weight analysis reveals that Sweetness and Size are the most informative features for identifying good apples while Acidity and Ripeness are the strongest indicators of bad quality. For a production system a non-linear model such as a multilayer neural network would likely push accuracy significantly higher on this dataset (Raschka, Liu, & Mirjalili, 2022).

---

## References

Elgiriyewithana, N. (2023). *Apple quality dataset* [Data set]. Kaggle.
    https://www.kaggle.com/datasets/nelgiriyewithana/apple-quality

Raschka, S., Liu, Y., & Mirjalili, V. (2022). *Machine learning with
    PyTorch and Scikit-Learn* (3rd ed.). Packt. ISBN 9781801819312.

Widrow, B., & Hoff, M. E. (1960). Adaptive switching circuits.
    *1960 IRE WESCON Convention Record*, 4, 96–104.
