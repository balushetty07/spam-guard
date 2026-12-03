# 🛡️ Spam Guard — Message Intelligence

**An SMS spam classification web application built with Natural Language Processing (NLP), Machine Learning, FastAPI, and a responsive web interface.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-black?logo=vercel)](https://spam-guard-protection.vercel.app/)
[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.9.1-orange?logo=scikitlearn)](https://scikit-learn.org/)
[![Models](https://img.shields.io/badge/ML%20Models-3-7952b3)](#-machine-learning-models)
[![Deployment](https://img.shields.io/badge/Deployment-Vercel-black?logo=vercel)](https://vercel.com/)

**Live application:** https://spam-guard-protection.vercel.app/  
**GitHub repository:** https://github.com/balushetty07/spam-guard

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Objectives](#-project-objectives)
3. [Live Application and Verification](#-live-application-and-verification)
4. [Features](#-features)
5. [System Architecture](#-system-architecture)
6. [Technology Stack](#-technology-stack)
7. [Repository Structure](#-repository-structure)
8. [Dataset](#-dataset)
9. [Text Preprocessing](#-text-preprocessing)
10. [TF-IDF Feature Extraction](#-tf-idf-feature-extraction)
11. [Machine Learning Models](#-machine-learning-models)
12. [Training and Evaluation Method](#-training-and-evaluation-method)
13. [Evaluation Results](#-evaluation-results)
14. [Classification Decision Rule](#-classification-decision-rule)
15. [Application Workflow](#-application-workflow)
16. [REST API Reference](#-rest-api-reference)
17. [Run Locally on Windows](#-run-locally-on-windows)
18. [Retrain the Models](#-retrain-the-models)
19. [Vercel Deployment](#-vercel-deployment)
20. [Prediction History and Data Handling](#-prediction-history-and-data-handling)
21. [Limitations and Responsible Use](#-limitations-and-responsible-use)
22. [Possible Future Improvements](#-possible-future-improvements)
23. [Academic Project Information](#-academic-project-information)
24. [Acknowledgements and Dataset Citation](#-acknowledgements-and-dataset-citation)

---

## 📌 Project Overview

**Spam Guard** is a web-based SMS spam detection system that analyses text messages and classifies them as either **SPAM** or **HAM** (legitimate message).

The project combines Natural Language Processing with three supervised machine learning algorithms:

1. **Multinomial Naive Bayes**
2. **Logistic Regression**
3. **Multi-Layer Perceptron (MLP) Neural Network**

A shared text-cleaning function prepares messages, and a fitted **Term Frequency–Inverse Document Frequency (TF-IDF)** vectorizer converts them into numerical features. The selected trained model then estimates the probability that a message belongs to the spam class.

The application has a browser-based frontend built with HTML, CSS, and JavaScript, and a Python backend built with FastAPI. The frontend and API are deployed through Vercel.

> **Project scope:** Spam Guard is an academic classification and demonstration project. It identifies patterns learned from a labelled dataset; it does not independently verify a sender, phone number, website, or URL.

## 🎯 Project Objectives

- Build a working SMS classification application using NLP and machine learning.
- Clean and normalize incoming message text consistently during training and prediction.
- Convert message text into numeric features using TF-IDF.
- Train and compare three different classification algorithms.
- Evaluate each model using accuracy, spam precision, spam recall, F1-score, and confusion matrices.
- Return a predicted class and estimated spam/ham probabilities through a REST API.
- Provide a web interface for selecting models, analysing messages, and reviewing model performance.
- Deploy the application so it can be accessed through a public web address.

## 🌐 Live Application and Verification

| Resource | Link |
|---|---|
| Live website | [Open Spam Guard](https://spam-guard-protection.vercel.app/) |
| API health check | [Open health endpoint](https://spam-guard-protection.vercel.app/api/health) |
| Interactive API documentation | [Open Swagger UI](https://spam-guard-protection.vercel.app/docs) |
| Model evaluation metrics | [Open metrics endpoint](https://spam-guard-protection.vercel.app/api/metrics) |
| Available model information | [Open models endpoint](https://spam-guard-protection.vercel.app/api/models) |
| Source code | [GitHub repository](https://github.com/balushetty07/spam-guard) |

### Production health check

The deployed `/api/health` endpoint was tested successfully. It reported that the API was running and that all three trained classifiers were available.

```json
{
  "status": "ok",
  "service": "Spam Guard API",
  "models_ready": true,
  "available_models": [
    "naive_bayes",
    "logistic_regression",
    "mlp"
  ],
  "runtime_python": "3.13.18",
  "runtime_scikit_learn": "1.9.1"
}
```

The live frontend was also manually tested with a normal message, a promotional message, and a bank-alert-style message. The selected models returned predictions through the deployed API.

## ✨ Features

### Message classification

- Analyse SMS text through the web interface.
- Select one of the three trained classifiers.
- Receive a `SPAM` or `HAM` prediction.
- View estimated spam and ham probabilities.
- View the selected model name and message length information.

### Model insights

- Compare accuracy, spam precision, spam recall, and F1-score.
- Review the saved held-out test results.
- Inspect each model's confusion matrix.
- View dataset statistics and model configuration information.

### User interface and history

- Responsive dark-themed interface.
- Model selection controls for Naive Bayes, Logistic Regression, and MLP.
- Example messages for a personal SMS, promotion, and bank alert.
- Copyable prediction summary.
- Recent prediction history stored in the current browser.
- Download prediction history as a CSV file.
- API/model readiness indicator in the website header.

The browser history stores up to the **40 most recent scans** in LocalStorage. It is local to the browser and is not a shared account-based history.

## 🏗️ System Architecture

Spam Guard follows a frontend → API → preprocessing → feature extraction → model → response workflow.

```mermaid
flowchart TD
    A[User enters an SMS] --> B[HTML, CSS and JavaScript frontend]
    B --> C[FastAPI REST API]
    C --> D[Shared text preprocessing]
    D --> E[Saved TF-IDF vectorizer]
    E --> F{Selected classifier}
    F --> G[Multinomial Naive Bayes]
    F --> H[Logistic Regression]
    F --> I[MLP Neural Network]
    G --> J[Spam probability and class decision]
    H --> J
    I --> J
    J --> K[JSON response]
    K --> L[Display prediction in browser]
    L --> M[Browser LocalStorage history]
```

### Main processing stages

1. The user enters a message and chooses a model in the browser.
2. JavaScript sends the message and selected model key to the FastAPI prediction endpoint.
3. The backend validates the request and normalizes the message with `clean_text()`.
4. The saved TF-IDF vectorizer transforms the cleaned text into a sparse feature vector.
5. The selected model calculates class probabilities.
6. The configured decision threshold determines whether the message is labelled `SPAM` or `HAM`.
7. FastAPI returns the classification, probabilities, model information, and message statistics as JSON.
8. JavaScript displays the result and optionally adds it to the browser's local history.

## 🧰 Technology Stack

| Technology | Role in the project |
|---|---|
| Python 3.13 | Backend programming language and model training |
| FastAPI | REST API and request/response validation |
| Uvicorn | Local ASGI development server |
| Scikit-learn 1.9.1 | TF-IDF and machine learning algorithms |
| Pandas | Reading and preparing the dataset |
| NumPy | Numerical computation dependency |
| SciPy | Scientific-computing dependency |
| Joblib | Saving and loading trained model artifacts |
| HTML5 | Frontend page structure |
| CSS3 | Layout, styling, and responsive interface |
| JavaScript | API requests, prediction display, and browser history |
| LocalStorage | Client-side prediction history |
| Git and GitHub | Version control and source-code hosting |
| Vercel | Hosting the static frontend and Python API function |

## 📂 Repository Structure

```text
spam-guard/
│
├── app.py                         # FastAPI backend and inference endpoints
├── classifier.py                  # Dataset loading, training, evaluation, export
├── preprocessing.py               # Shared SMS text-cleaning function
├── settings.py                    # Shared model labels and decision threshold
│
├── models/
│   ├── naive_bayes.joblib          # Trained Multinomial Naive Bayes model
│   ├── logistic_regression.joblib  # Trained Logistic Regression model
│   ├── mlp.joblib                  # Trained MLP neural network
│   ├── vectorizer.joblib           # Fitted TF-IDF vectorizer
│   ├── evaluation_metrics.json     # Latest training/evaluation report
│   └── README.md                  # Model artifact notes
│
├── public/
│   ├── index.html                  # Main frontend page
│   ├── assets/
│   │   ├── app.js                  # Frontend behaviour and API integration
│   │   ├── styles.css              # Website styling
│   │   └── favicon.svg             # Website icon
│   └── data/
│       └── evaluation_metrics.json # Bundled evaluation report for the frontend
│
├── .env.example                   # Example environment-file template
├── .gitignore                     # Files excluded from version control
├── .python-version                # Python runtime selection
├── .vercelignore                  # Files excluded from Vercel deployment
├── DEPLOYMENT.md                  # Additional deployment notes
├── pyproject.toml                 # Project metadata and Vercel entry point
├── requirements.txt               # Python dependencies
├── vercel.json                    # Vercel function configuration
└── README.md                      # Project documentation
```

### Important implementation files

| File | Responsibility |
|---|---|
| `app.py` | Creates the FastAPI app, loads trusted model artifacts, exposes health/metrics/models/prediction endpoints, and serves the frontend locally. |
| `classifier.py` | Loads and validates `spam.csv`, cleans messages, splits the dataset, fits TF-IDF, trains the models, evaluates them, and exports `.joblib` files and metrics. |
| `preprocessing.py` | Defines `clean_text()`, used for both training messages and new prediction requests. |
| `settings.py` | Defines the common spam decision level and display names/descriptions for the three models. |
| `models/` | Contains the fitted vectorizer, three trained models, and evaluation report used by the deployed API. |
| `public/assets/app.js` | Checks API readiness, calls endpoints, renders results/metrics/confusion matrices, and manages browser history. |
| `public/assets/styles.css` | Defines the visual design and responsive layout. |
| `public/index.html` | Defines the website sections and user interface. |

**Dataset and environment files:** `spam.csv`, `.venv/`, Python cache files, and local environment secrets are excluded from Git using `.gitignore`. The dataset is needed to retrain the models but is not required for ordinary prediction when the saved model artifacts are already present.

## 📚 Dataset

The project is based on the **SMS Spam Collection** dataset, a public collection of SMS messages labelled as `ham` (legitimate) or `spam`.

- Dataset source: [UCI Machine Learning Repository — SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- Original dataset citation: Almeida, T. and Hidalgo, J. (2011), *SMS Spam Collection*, UCI Machine Learning Repository.
- DOI: [10.24432/C5CC84](https://doi.org/10.24432/C5CC84)

The training script expects a CSV file named `spam.csv` in the project root, with these columns:

| Column | Meaning |
|---|---|
| `v1` | Message label: `ham` or `spam` |
| `v2` | SMS message text |

The script selects these two columns, removes rows with missing values, keeps only the `ham` and `spam` labels, and converts the labels to numeric values (`ham = 0`, `spam = 1`).

### Dataset distribution used in the reported training run

The processed dataset used for the reported training run contained **5,572 usable messages**.

| Class | Messages | Approximate share |
|---|---:|---:|
| HAM | 4,825 | 86.6% |
| SPAM | 747 | 13.4% |
| **Total** | **5,572** | **100%** |

The dataset is imbalanced: legitimate messages make up most of the records. The training pipeline uses stratified splitting and balanced training weights for Logistic Regression and MLP to account for the class distribution.

### Preparing the dataset file

The original UCI download is distributed as a tab-separated text file. The training script in this repository expects a comma-separated file named `spam.csv` with `v1` and `v2` headers. To convert the original tab-separated `SMSSpamCollection` file, place it in the project folder and run:

```python
import pandas as pd

messages = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["v1", "v2"],
    encoding="utf-8",
)

messages.to_csv("spam.csv", index=False)
```

The generated `spam.csv` should be placed next to `classifier.py`. It is intentionally not committed to this repository.

## 🧹 Text Preprocessing

The same `clean_text()` function is applied during model training and during live predictions. This keeps the input representation consistent.

### Cleaning operations

1. **Lowercase conversion:** converts message text to lowercase.
2. **URL normalization:** replaces detected full URLs and domain-like text with the neutral token `urltoken`.
3. **Punctuation and symbol removal:** replaces non-alphanumeric characters with spaces.
4. **Digit preservation:** keeps numeric characters because numbers can be useful message features.
5. **Whitespace normalization:** collapses repeated whitespace and trims leading/trailing spaces.

### Example

**Original message**

```text
URGENT! Your bank account will be suspended today.
Verify your account immediately using this link: http://example.com
```

**After preprocessing**

```text
urgent your bank account will be suspended today verify your account immediately using this link urltoken
```

The token `urltoken` indicates that a URL-like pattern was present. It does **not** mean that the application has checked or confirmed that the URL is malicious.

## 🔢 TF-IDF Feature Extraction

Machine learning models require numerical input. Spam Guard uses **TF-IDF (Term Frequency–Inverse Document Frequency)** to transform cleaned SMS text into sparse numerical feature vectors.

TF-IDF reflects how frequently a term appears in a message while reducing the relative importance of terms that appear throughout many messages.

### TF-IDF configuration

| Parameter | Value |
|---|---|
| Vectorizer | `TfidfVectorizer` |
| Maximum features | `5,000` |
| Stop words | English |
| N-gram range | `(1, 1)` — unigrams |
| Normalization | L2 |
| Use inverse document frequency | `True` |
| Smooth IDF | `True` |
| Sublinear term frequency | `False` |
| Binary counts | `False` |

The dataset is split **before** fitting the vectorizer. The vectorizer learns its vocabulary and IDF values from the training messages only. The test messages are transformed using the already-fitted vectorizer. This helps prevent information leakage from the test set into feature fitting.

The fitted vectorizer is saved as `models/vectorizer.joblib` and reused for live inference.

## 🤖 Machine Learning Models

All three algorithms use the same cleaned message and TF-IDF feature representation. Each model is trained and saved separately.

### 1. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classifier based on Bayes' theorem. It estimates class probabilities using the feature values observed during training.

**Why it is used:**

- Computationally efficient.
- Commonly used for text classification.
- Works with sparse text feature matrices.
- Provides class-probability estimates through `predict_proba()`.

**Configured parameters:**

| Parameter | Value |
|---|---|
| Estimator | `MultinomialNB` |
| `alpha` | `1.0` |
| `fit_prior` | `True` |
| `class_prior` | `None` |

### 2. Logistic Regression

Logistic Regression is a supervised linear classification algorithm. It learns feature weights and maps the resulting score to a class-probability estimate.

**Why it is used:**

- Provides a strong linear baseline for text classification.
- Supports probability estimates.
- Can use class weights to compensate for an imbalanced dataset.

**Configured parameters:**

| Parameter | Value |
|---|---|
| Estimator | `LogisticRegression` |
| `class_weight` | `balanced` |
| `max_iter` | `1000` |
| `solver` | `lbfgs` |
| `C` | `1.0` |
| `random_state` | `42` |

### 3. Multi-Layer Perceptron (MLP) Neural Network

The Multi-Layer Perceptron is a feed-forward artificial neural network. It learns patterns through weighted connections between an input layer, a hidden layer, and an output layer.

**Architecture:**

- **Input:** TF-IDF vector with up to 5,000 features.
- **Hidden layer:** 32 neurons.
- **Activation:** ReLU.
- **Output:** Two classes — HAM and SPAM.

**Configured parameters:**

| Parameter | Value |
|---|---|
| Estimator | `MLPClassifier` |
| `hidden_layer_sizes` | `(32,)` |
| `activation` | `relu` |
| `solver` | `adam` |
| `alpha` | `0.0001` |
| `batch_size` | `128` |
| `learning_rate_init` | `0.001` |
| `max_iter` | `60` |
| `early_stopping` | `True` |
| `validation_fraction` | `0.10` |
| `n_iter_no_change` | `6` |
| `random_state` | `42` |
| Sample weighting | Balanced |

### Why compare three algorithms?

- **Naive Bayes** provides a probabilistic text-classification baseline.
- **Logistic Regression** provides a linear classification approach with balanced class weighting.
- **MLP** provides a neural-network approach that can learn non-linear relationships between input features.

Comparing their results helps show the trade-offs between overall accuracy, spam precision, and spam recall.

## 🧪 Training and Evaluation Method

The training and evaluation pipeline is implemented in `classifier.py`.

1. Read `spam.csv` and validate the `v1` and `v2` columns.
2. Remove unusable rows and map `ham` to `0` and `spam` to `1`.
3. Apply the shared `clean_text()` preprocessing function.
4. Split the messages into training and testing sets using a stratified 80:20 split.
5. Fit the TF-IDF vectorizer only on the training messages.
6. Transform the training and testing messages into TF-IDF features.
7. Train Naive Bayes, Logistic Regression, and MLP.
8. Apply the same spam decision threshold used by the application.
9. Calculate accuracy, spam precision, spam recall, spam F1-score, and confusion matrices.
10. Export the vectorizer, trained models, and evaluation report to `models/`.

### Split details

| Item | Value |
|---|---:|
| Total usable messages | 5,572 |
| Training records | 4,457 |
| Testing records | 1,115 |
| Training proportion | 80% |
| Testing proportion | 20% |
| Split method | Stratified |
| Random state | 42 |
| Maximum TF-IDF features | 5,000 |

Stratification preserves approximately the same class proportion in the training and test subsets.

## 📊 Evaluation Results

The following results are from the saved evaluation report generated by `classifier.py` on **2 December 2026**. The metrics are calculated on the held-out test set of 1,115 messages, using the project's configured decision threshold.

### Model comparison

| Model | Accuracy | Spam precision | Spam recall | Spam F1-score |
|---|---:|---:|---:|---:|
| **Multinomial Naive Bayes** | **97.31%** | **98.37%** | 81.21% | 88.97% |
| Logistic Regression | 96.50% | 81.98% | **94.63%** | **87.85%** |
| MLP Neural Network | 96.05% | 79.66% | **94.63%** | 86.50% |

### Key observations

- **Highest accuracy:** Multinomial Naive Bayes — 97.31%.
- **Highest spam precision:** Multinomial Naive Bayes — 98.37%.
- **Highest spam recall:** Logistic Regression and MLP — 94.63% each.
- Naive Bayes produced fewer false positives in this test run, while Logistic Regression and MLP detected more of the actual spam messages.

Accuracy alone does not describe the full behaviour of an imbalanced classifier. Precision, recall, and the confusion matrix are also important when evaluating spam detection.

### Confusion matrices

Rows represent the **actual class** and columns represent the **predicted class**.

#### Multinomial Naive Bayes

| Actual class | Predicted HAM | Predicted SPAM |
|---|---:|---:|
| HAM | 964 | 2 |
| SPAM | 28 | 121 |

#### Logistic Regression

| Actual class | Predicted HAM | Predicted SPAM |
|---|---:|---:|
| HAM | 935 | 31 |
| SPAM | 8 | 141 |

#### MLP Neural Network

| Actual class | Predicted HAM | Predicted SPAM |
|---|---:|---:|
| HAM | 930 | 36 |
| SPAM | 8 | 141 |

### Metric definitions

| Metric | Meaning |
|---|---|
| Accuracy | Fraction of all test messages classified correctly. |
| Spam precision | Of the messages predicted as spam, the fraction that were actually spam. |
| Spam recall | Of all actual spam messages, the fraction detected by the model. |
| Spam F1-score | Harmonic mean of spam precision and spam recall. |
| True positive (TP) | Spam correctly predicted as spam. |
| True negative (TN) | Ham correctly predicted as ham. |
| False positive (FP) | Ham incorrectly predicted as spam. |
| False negative (FN) | Spam incorrectly predicted as ham. |

These are results from one held-out test run. They are not a guarantee of performance on unseen messages, different languages, or future spam campaigns.

## ⚖️ Classification Decision Rule

The backend uses a shared spam decision level defined in `settings.py`:

```python
SPAM_DECISION_LEVEL = 0.35
```

The decision rule is:

- If the estimated spam probability is **greater than or equal to 0.35 (35%)**, classify the message as `SPAM`.
- Otherwise, classify the message as `HAM`.

This operating point is set lower than the common 0.50 cutoff to increase sensitivity to the minority spam class. It can also increase false positives, so the probability score should be interpreted with care.

**Example:** A Naive Bayes spam probability of `45.57%` is classified as `SPAM` because it is above the configured 35% decision level.

The spam probability is the model's estimate. It is not proof that a message is fraudulent, and it may not be perfectly calibrated.

## 🔄 Application Workflow

### User workflow

1. Open the [Spam Guard website](https://spam-guard-protection.vercel.app/).
2. Check that the API status indicates that the models are online.
3. Select Naive Bayes, Logistic Regression, or MLP.
4. Enter an SMS message or choose one of the built-in examples.
5. Select **Analyse message**.
6. Review the predicted class, spam probability, ham probability, and selected model.
7. Review model performance and confusion matrices in the Model Insights section.
8. View, clear, or download the recent browser history.

### Examples manually tested on the deployed application

These example predictions were returned by the live application during manual testing. The probabilities vary by model.

| Example message type | Naive Bayes | Logistic Regression | MLP |
|---|---:|---:|---:|
| Normal lunch conversation | HAM — 0.30% spam | HAM — 5.04% spam | HAM — 2.96% spam |
| Promotional gift-card message | SPAM — 80.07% spam | SPAM — 93.59% spam | SPAM — 91.81% spam |
| Bank account suspension warning | SPAM — 45.57% spam | SPAM — 75.17% spam | SPAM — 84.07% spam |

These are demonstrations using selected messages, not an additional accuracy evaluation.

## 🔌 REST API Reference

The backend is implemented with FastAPI. All prediction requests and responses use JSON.

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api` | Basic API information and documentation paths. |
| `GET` | `/api/health` | Reports API status, model-artifact readiness, Python version, and scikit-learn version. |
| `GET` | `/api/metrics` | Returns the saved evaluation metrics for the website. |
| `GET` | `/api/models` | Returns model keys, names, and descriptions. |
| `POST` | `/api/predict` | Analyses a message using the selected model. |
| `GET` | `/docs` | Interactive Swagger documentation provided by FastAPI. |

### Health check

**Request**

```http
GET /api/health
```

**Example response**

```json
{
  "status": "ok",
  "service": "Spam Guard API",
  "models_ready": true,
  "available_models": [
    "naive_bayes",
    "logistic_regression",
    "mlp"
  ],
  "runtime_python": "3.13.18",
  "runtime_scikit_learn": "1.9.1"
}
```

### Prediction endpoint

**Request**

```http
POST /api/predict
Content-Type: application/json
```

**Request body**

```json
{
  "message": "Congratulations! You have won a special reward. Claim your free gift card today!",
  "model": "mlp"
}
```

Supported model keys:

- `naive_bayes`
- `logistic_regression`
- `mlp`

The message must contain 1–10,000 characters after request validation. The model key must be one of the three supported values.

**Response fields**

| Field | Description |
|---|---|
| `prediction` | Predicted class: `SPAM` or `HAM`. |
| `spam_probability` | Estimated probability for the spam class, from 0 to 1. |
| `ham_probability` | Complementary estimated probability for the ham class, from 0 to 1. |
| `model_key` | Selected model identifier. |
| `model_name` | Display name of the selected model. |
| `explanation` | Short explanation associated with the classification. |
| `characters` | Number of characters in the submitted message. |
| `words` | Number of whitespace-separated words in the submitted message. |

**Illustrative response structure**

```json
{
  "prediction": "SPAM",
  "spam_probability": 0.9181,
  "ham_probability": 0.0819,
  "model_key": "mlp",
  "model_name": "MLP Neural Network",
  "explanation": "The selected model found text patterns associated with spam. Treat unexpected links and requests cautiously.",
  "characters": 78,
  "words": 13
}
```

The response values above illustrate the schema; actual probabilities and message counts depend on the submitted message and model.

## 💻 Run Locally on Windows

### Prerequisites

- Windows 10 or Windows 11.
- Python 3.13 (64-bit).
- Visual Studio Code or another code editor.
- Internet connection for installing the Python dependencies.

### 1. Clone the repository

Open a terminal and run:

```bash
git clone https://github.com/balushetty07/spam-guard.git
cd spam-guard
```

### 2. Prepare the dataset

For **retraining**, put a CSV file named `spam.csv` in the project root. It must contain:

- `v1` — `ham` or `spam` label.
- `v2` — message text.

See [Preparing the dataset file](#preparing-the-dataset-file) for converting the original tab-separated UCI file.

> The dataset is not included in this GitHub repository. The committed trained model artifacts are enough to run predictions without the dataset; the dataset is needed only when training the models again.

### 3. Create a virtual environment

```powershell
py -3.13 -m venv .venv
```

### 4. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 5. Start the application

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload --port 8000
```

### 6. Open the local website

- Website: http://127.0.0.1:8000/
- API health: http://127.0.0.1:8000/api/health
- API documentation: http://127.0.0.1:8000/docs
- Model metrics: http://127.0.0.1:8000/api/metrics

For local development, `app.py` mounts the `public/` folder at the root path when the application is not running in the Vercel environment.

## 🧠 Retrain the Models

Retraining is optional when using the model files already committed in `models/`. It is required when changing the dataset or training configuration.

After preparing `spam.csv` and installing dependencies, run from the repository root:

```powershell
.\.venv\Scripts\python.exe classifier.py
```

The script:

1. Loads and validates the dataset.
2. Cleans the messages using `clean_text()`.
3. Creates the stratified train/test split.
4. Fits the TF-IDF vectorizer on the training subset.
5. Trains all three classifiers.
6. Evaluates the models using the shared 35% spam decision level.
7. Saves the fitted vectorizer, three trained models, and evaluation report in `models/`.

### Generated model artifacts

```text
models/
├── vectorizer.joblib
├── naive_bayes.joblib
├── logistic_regression.joblib
├── mlp.joblib
└── evaluation_metrics.json
```

The training script writes a complete set of artifacts into a temporary staging directory and then promotes the saved files into `models/`. It does not overwrite the legacy root-level `.pkl` artifacts from the earlier project version.

**Important:** Use trusted model files only. Joblib loads Python objects and should not be used to load artifacts from unknown or untrusted sources.

## ☁️ Vercel Deployment

The production application is deployed on Vercel.

### Deployment layout

- **Frontend:** Static HTML, CSS, and JavaScript in `public/`, served by Vercel's static delivery layer.
- **Backend:** FastAPI application exposed as a Python Function through `app.py`.
- **Model artifacts:** Four trusted `.joblib` artifacts in `models/` — one TF-IDF vectorizer and three trained classifiers.
- **Runtime:** Python 3.13.
- **Machine learning library:** Scikit-learn 1.9.1.

### Main deployment configuration files

| File | Purpose |
|---|---|
| `vercel.json` | Sets the Vercel Python function configuration and maximum duration. |
| `pyproject.toml` | Defines project metadata, Python version requirement, dependencies, and `app:app` entry point. |
| `requirements.txt` | Lists the Python dependencies. |
| `.python-version` | Selects Python 3.13. |
| `.vercelignore` | Excludes unnecessary files from the deployment upload. |

### Deployment outline

1. Push the project files and trained model artifacts to GitHub.
2. Import the GitHub repository into Vercel.
3. Set the project root directory to the repository root.
4. Use the repository's Python project configuration and dependency declarations.
5. Deploy the project.
6. Open `/api/health` and confirm that `models_ready` is `true` and all three model keys are listed.
7. Open the website and run test messages through each classifier.

**Production URL:** [https://spam-guard-protection.vercel.app/](https://spam-guard-protection.vercel.app/)

## 🗂️ Prediction History and Data Handling

- Messages entered in the website are sent to the FastAPI backend for analysis.
- The frontend stores up to 40 recent prediction records in the visitor's browser using LocalStorage.
- The history can be cleared from the interface or downloaded as a CSV file.
- LocalStorage history is browser-specific. It is not synchronized across devices and is not a server-side user account database.
- The application does not need the original training dataset to make predictions when its saved model artifacts are present.

Do not enter passwords, one-time passwords (OTPs), banking credentials, or other private information into the demo.

## ⚠️ Limitations and Responsible Use

- The models learn from a specific English-language SMS dataset and may not generalize to every language, region, message style, or new scam pattern.
- A `SPAM` prediction is a model classification, not proof of fraud.
- A `HAM` prediction does not guarantee that a message or link is safe.
- Probability estimates are model outputs and may not be perfectly calibrated.
- The 35% decision threshold increases sensitivity to spam but can increase false positives.
- The system analyses message text; it does not authenticate the sender or open and inspect URLs.
- The evaluation scores describe one held-out test split and do not guarantee future performance.
- The website is an academic demonstration and should not be used as the only protection against phishing, fraud, or malicious messages.

## 🚀 Possible Future Improvements

- Add a larger and more diverse SMS dataset.
- Evaluate multilingual message support.
- Perform threshold tuning using a separate validation set.
- Add probability calibration analysis.
- Add automated unit and integration tests.
- Add model explainability for influential words and features.
- Improve API monitoring and deployment checks.
- Explore additional classical ML and neural-network models.
- Add optional authenticated accounts and synchronized history if server-side storage is introduced.

## 🎓 Academic Project Information

| Item | Details |
|---|---|
| Project title | **Spam Guard — Intelligent SMS Spam Detection System** |
| Domain | Machine Learning and Natural Language Processing |
| Department | Electronics and Communication Engineering |
| Institution | SJCE, Mysuru |
| Main language | Python |
| Frontend | HTML, CSS, JavaScript |
| Backend | FastAPI |
| Deployment | Vercel |

### Project contributors

- **Balu S** — Project implementation
- **Vijaya Kumar**
- **Ganesh SP**

## 🙌 Acknowledgements and Dataset Citation

We acknowledge the creators and contributors of the SMS Spam Collection dataset and the developers of the open-source tools used in this project, including Python, Scikit-learn, Pandas, NumPy, SciPy, FastAPI, Uvicorn, and Joblib.

**Dataset citation**

Almeida, T. and Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5CC84](https://doi.org/10.24432/C5CC84).

The UCI dataset page identifies the dataset licence as [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Please retain the dataset attribution when redistributing or adapting the dataset.

---

## 🛡️ Spam Guard

**Message Intelligence — applying NLP and machine learning to SMS spam classification.**

[Visit the live application](https://spam-guard-protection.vercel.app/) · [View the source code on GitHub](https://github.com/balushetty07/spam-guard)
