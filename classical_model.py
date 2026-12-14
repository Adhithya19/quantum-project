"""Classical baseline: Logistic Regression on the same 4 features."""
from sklearn.linear_model import LogisticRegression


def train_classical(X_train, y_train):
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return model
