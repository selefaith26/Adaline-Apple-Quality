"""
Bad Apple Detector Using Adaline
Machine Learning Assignment
Grand Canyon University
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import os

os.makedirs('outputs', exist_ok=True)


#  ADALINE MODEL

class Adaline:
    """
    Adaptive Linear Neuron classifier.
    Learns by minimizing Mean Squared Error using gradient descent.
    """

    def __init__(self, eta=0.01, n_iter=200):
        self.eta    = eta
        self.n_iter = n_iter

    def fit(self, X, y):
        rgen     = np.random.RandomState(1)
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

    def net_input(self, X):
        return np.dot(X, self.w_) + self.b_

    def predict(self, X):
        return np.where(self.net_input(X) >= 0.5, 1, -1)


#  1. DATA SETUP AND EXPLORATION

print("\n  BAD APPLE DETECTOR — Adaline Model")
print("  ----------\n")
print("  [1/9] Data Setup and Exploration")

df = pd.read_csv('apple_quality.csv')
df = df.dropna(subset=['Quality'])
df = df[df['Quality'].isin(['good', 'bad'])]

print(f"  Dataset shape  : {df.shape}")
print(f"  Good apples    : {(df['Quality'] == 'good').sum()}")
print(f"  Bad apples     : {(df['Quality'] == 'bad').sum()}")
print(f"  Missing values : {df.isnull().sum().sum()}")


#  2. PREPARING TRAINING AND TESTING SETS

print("\n  [2/9] Preparing Training and Testing Sets")

feature_cols = ['Size', 'Weight', 'Sweetness', 'Crunchiness',
                'Juiciness', 'Ripeness', 'Acidity']

X = df[feature_cols].values.astype(float)
y = np.where(df['Quality'].values == 'good', 1, -1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler      = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std  = scaler.transform(X_test)

print(f"  Training samples : {X_train.shape[0]}")
print(f"  Test samples     : {X_test.shape[0]}")


#  3. BUILDING THE ADALINE MODEL

print("\n  [3/9] Building the Adaline Model")

model = Adaline(eta=0.01, n_iter=100)
model.fit(X_train_std, y_train)

print(f"  Learning rate : {model.eta}")
print(f"  Epochs        : {model.n_iter}")
print(f"  Final MSE     : {model.losses_[-1]:.4f}")

# Plot 1 - Learning curve
plt.figure()
plt.plot(range(1, len(model.losses_) + 1), model.losses_, color='black')
plt.xlabel('Epoch')
plt.ylabel('Mean Squared Error')
plt.title('Learning Curve')
plt.savefig('outputs/plot1-learning_curve.png')
plt.close()
print("  Plot saved: plot1-learning_curve.png")


#  4. IMPROVING THE MODEL

print("\n  [4/9] Improving the Model")

print("  Learning rate comparison:")
for lr in [0.001, 0.01, 0.05, 0.1]:
    m   = Adaline(eta=lr, n_iter=100)
    m.fit(X_train_std, y_train)
    acc = accuracy_score(y_train, m.predict(X_train_std))
    print(f"    eta={lr}  loss={m.losses_[-1]:.4f}  acc={acc*100:.1f}%")

best = Adaline(eta=0.05, n_iter=200)
best.fit(X_train_std, y_train)
print(f"\n  Best model : eta=0.05, n_iter=200")
print(f"  Final MSE  : {best.losses_[-1]:.4f}")

# Plot 2 - Improved model
plt.figure()
plt.plot(range(1, len(best.losses_) + 1), best.losses_, color='black')
plt.xlabel('Epoch')
plt.ylabel('Mean Squared Error')
plt.title('Improved Model Learning Curve')
plt.savefig('outputs/plot2-improved_model.png')
plt.close()
print("  Plot saved: plot2-improved_model.png")


#  5. OUTPUT INTERPRETATION

print("\n  [5/9] Output Interpretation")

scores = best.net_input(X_train_std)
print(f"  Score range  : {scores.min():.3f} to {scores.max():.3f}")
print(f"  Score >= 0.5 : predicted GOOD")
print(f"  Score <  0.5 : predicted BAD")

# Plot 3 - Score distribution
plt.figure()
plt.hist(scores[y_train ==  1], bins=40, alpha=0.5, label='Good', color='pink')
plt.hist(scores[y_train == -1], bins=40, alpha=0.5, label='Bad',  color='red')
plt.axvline(x=0.5, color='purple', linestyle='--', label='Decision boundary')
plt.xlabel('Score')
plt.ylabel('Count')
plt.title('Score Distribution')
plt.legend()
plt.savefig('outputs/plot3-score_distribution.png')
plt.close()
print("  Plot saved: plot3-score_distribution.png")


#  6. ESTIMATE ERRORS

print("\n  [6/9] Estimate Errors")

y_train_pred = best.predict(X_train_std)
y_test_pred  = best.predict(X_test_std)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc  = accuracy_score(y_test,  y_test_pred)

print(f"  Training accuracy : {train_acc*100:.1f}%")
print(f"  Training error    : {(1-train_acc)*100:.1f}%")
print(f"  Test accuracy     : {test_acc*100:.1f}%")
print(f"  Test error        : {(1-test_acc)*100:.1f}%")


#  7. MAKING PREDICTIONS USING THE TEST SET

print("\n  [7/9] Making Predictions Using the Test Set")

label_map   = {1: 'good', -1: 'bad'}
test_scores = best.net_input(X_test_std)

print(f"\n  {'#':<6} {'Actual':<10} {'Predicted':<12} {'Score':<10} {'Result'}")
print(f"  {'─'*48}")
for i in range(10):
    actual    = label_map[y_test[i]]
    predicted = label_map[y_test_pred[i]]
    score     = test_scores[i]
    result    = "CORRECT" if y_test[i] == y_test_pred[i] else "WRONG"
    print(f"  {i:<6} {actual:<10} {predicted:<12} {score:<10.3f} {result}")

print(f"\n  Classification Report:")
print(classification_report(y_test, y_test_pred,
      target_names=['bad', 'good']))


#  8. MODEL VERIFICATION

print("\n  [8/9] Model Verification")

cm = confusion_matrix(y_test, y_test_pred)
print(f"  Confusion Matrix:")
print(f"    True Negative  (bad  → bad)  : {cm[0,0]}")
print(f"    False Positive (bad  → good) : {cm[0,1]}")
print(f"    False Negative (good → bad)  : {cm[1,0]}")
print(f"    True Positive  (good → good) : {cm[1,1]}")

# Plot 4 - Confusion matrix
fig, ax = plt.subplots()
ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Bad', 'Good'])
ax.set_yticklabels(['Bad', 'Good'])
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_title('Confusion Matrix')
thresh = cm.max() / 2
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                fontsize=14,
                color='white' if cm[i, j] > thresh else 'black')
plt.tight_layout()
plt.savefig('outputs/plot4-confusion matrix.png')
plt.close()
print("  Plot saved: plot4-confusion matrix.png")

# Plot 5 - Feature weights
colors = ['green' if w > 0 else 'tomato' for w in best.w_]
plt.figure()
plt.barh(feature_cols, best.w_, color=colors, edgecolor='white')
plt.axvline(x=0, color='black', linewidth=1)
plt.xlabel('Weight')
plt.title('Feature Weights (Green = good indicator / Red = bad indicator)')
plt.tight_layout()
plt.savefig('outputs/plot5-feature weights.png')
plt.close()
print("  Plot saved: plot5-featureweights.png")


#  9. FINAL APPLE QUALITY IDENTIFICATION RESULTS

print("\n  [9/9] Final Apple Quality Identification Results")

total      = len(y_test)
correct    = (y_test == y_test_pred).sum()
bad_caught = ((y_test == -1) & (y_test_pred == -1)).sum()
bad_total  = (y_test == -1).sum()

print(f"\n  ----------")
print(f"  FINAL SUMMARY")
print(f"  ----------")
print(f"  Total apples tested  : {total}")
print(f"  Correctly classified : {correct} ({correct/total*100:.1f}%)")
print(f"  Misclassified        : {total-correct} ({(total-correct)/total*100:.1f}%)")
print(f"  Bad apples caught    : {bad_caught}/{bad_total} ({bad_caught/bad_total*100:.1f}%)")
print(f"  Overall accuracy     : {test_acc*100:.1f}%")
print(f"  ----------\n")
print("  Done. Plots saved to outputs/ folder.\n")