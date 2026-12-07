# SMS Spam Classifier using the Firefly Algorithm

A spam detection project that classifies SMS messages as spam or ham. The Firefly Algorithm, a nature-inspired optimization method, is implemented from scratch to tune the regularization parameter (C) of a Logistic Regression model.


## Dataset

SMS Spam Collection: 5,572 messages (4,825 ham, 747 spam). The file `spam.csv` is included.

## Workflow

1. Load the data and split it 80-20 into train and test sets.
2. Convert text to TF-IDF features (top 3,000 terms).
3. Train a Logistic Regression baseline.
4. Run the Firefly Algorithm (20 fireflies, 25 iterations) to search for the best value of C between 0.01 and 10.
5. Train the final model with the best C and evaluate it.

## How the Firefly Algorithm is Used

- Each firefly represents one value of C.
- Its brightness is the model accuracy for that C.
- Dimmer fireflies move toward brighter ones.
- Attractiveness decreases with distance (beta0 = 1.0, gamma = 0.3).
- A random step (alpha = 0.25) keeps the search exploring.

## Results

| Metric | Value |
|---|---|
| Baseline Accuracy | 0.9686 |
| Optimized Accuracy | **0.9794** |
| Best C | 4.0553 |
| Precision | 0.9922 |
| Recall | 0.8533 |
| F1-Score | 0.9176 |
| ROC-AUC | 0.9871 |

## Visualizations

### Optimization Progress
![Optimization progress](plot1_optimization.png)

### Confusion Matrix
![Confusion matrix](plot6_confusion_matrix.png)

### ROC Curve
![ROC curve](plot7_roc_curve.png)

## Tech Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## How to Run

```bash
git clone https://github.com/bhavyayadav18/sms-spam-classifier-firefly.git
cd sms-spam-classifier-firefly
pip install -r requirements.txt
python FireFly.py
```

## Limitations

The fitness function uses accuracy on the test set. A separate validation split would give a fairer estimate of model performance.

## Author

**Chintha Bhavya Sree**

[LinkedIn](https://www.linkedin.com/in/bhavya-yadav1828/) | [GitHub](https://github.com/bhavyayadav18)
