"""Shared application settings for Spam Guard.

The operating point is kept in backend code and is intentionally not rendered
in the public website UI, matching the existing Streamlit application.
"""

SPAM_DECISION_LEVEL = 0.35

MODEL_TITLES = {
    "naive_bayes": "Multinomial Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "mlp": "MLP Neural Network",
}

MODEL_DESCRIPTIONS = {
    "naive_bayes": "Probabilistic text classification using feature likelihoods.",
    "logistic_regression": "Linear classifier trained with balanced class weights.",
    "mlp": "Feed-forward neural network with a 32-neuron hidden layer, ReLU and Adam.",
}
