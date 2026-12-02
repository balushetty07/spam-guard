# 🛡️ Spam Guard — Intelligent SMS Spam Detection System

\<p align="center">
&#x20; \<strong>Message Intelligence · Machine Learning · Natural Language Processing\</strong>
\</p>

\<p align="center">   \<a href="[https://spam-guard-protection.vercel.app/](https://spam-guard-protection.vercel.app/)">\<strong>🌐 Live Demo\</strong>\</a> •   \<a href="[https://github.com/balushetty07/spam-guard](https://github.com/balushetty07/spam-guard)">\<strong>💻 GitHub Repository\</strong>\</a> •   \<a href="[https://spam-guard-protection.vercel.app/api/health](https://spam-guard-protection.vercel.app/api/health)">\<strong>⚙️ API Health\</strong>\</a> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.13-blue?logo=python](https://img.shields.io/badge/Python-3.13-blue?logo=python)" alt="Python 3.13">   \<img src="[https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)" alt="FastAPI">   \<img src="[https://img.shields.io/badge/Scikit--learn-1.9.1-orange?logo=scikitlearn](https://img.shields.io/badge/Scikit--learn-1.9.1-orange?logo=scikitlearn)" alt="Scikit-learn">   \<img src="[https://img.shields.io/badge/Models-3-purple](https://img.shields.io/badge/Models-3-purple)" alt="Three ML models">   \<img src="[https://img.shields.io/badge/Deployment-Vercel-black?logo=vercel](https://img.shields.io/badge/Deployment-Vercel-black?logo=vercel)" alt="Vercel">   \<img src="[https://img.shields.io/badge/Status-Deployed-success](https://img.shields.io/badge/Status-Deployed-success)" alt="Deployed"> \</p>

---

## 📌 1. Project Overview

**Spam Guard** is a web-based SMS spam detection system that uses Natural Language Processing (NLP) and Machine Learning (ML) to classify text messages into two categories:

- **SPAM:** Unwanted, promotional, suspicious, or potentially fraudulent messages.
- **HAM:** Normal and legitimate messages.

The system uses three different machine learning algorithms to analyse messages independently and compare their predictions:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Multi-Layer Perceptron (MLP) Neural Network

A TF-IDF feature extraction pipeline converts text messages into numerical representations that can be processed by the machine learning models.

The application provides an interactive web interface, model comparison, spam probability estimates, evaluation metrics, and recent prediction history.

The backend is developed using FastAPI, while the frontend uses HTML, CSS, and JavaScript. The complete application is deployed on Vercel.

### 🎯 Project Objective

The primary objective is to develop and deploy an intelligent SMS classification system that:

- Automatically identifies spam and legitimate messages.
- Applies NLP techniques to prepare text for machine learning.
- Implements and compares multiple classification algorithms.
- Evaluates model performance using standard classification metrics.
- Displays prediction results and estimated spam probabilities.
- Provides an accessible web interface for real-time message analysis.
- Demonstrates the complete machine learning workflow, from dataset preparation to deployment.

---

## 🌐 2. Live Application

| Resource          | Link                                                                       |
| ----------------- | -------------------------------------------------------------------------- |
| Live Website      | [Spam Guard](https://spam-guard-protection.vercel.app/)                    |
| GitHub Repository | [balushetty07/spam-guard](https://github.com/balushetty07/spam-guard)      |
| API Health Check  | [Check API Status](https://spam-guard-protection.vercel.app/api/health)    |
| API Documentation | [FastAPI Documentation](https://spam-guard-protection.vercel.app/docs)     |
| Model Metrics API | [Evaluation Metrics](https://spam-guard-protection.vercel.app/api/metrics) |

**Deployment status:** The production API has been tested successfully. All three trained models are detected and available for predictions.

---

## ✨ 3. Key Features

### 🧠 Multiple Machine Learning Models

The application integrates three classification algorithms and allows their predictions to be compared.

### 🔍 Real-Time SMS Classification

Users can enter a message and analyse it through the web interface.

### 📊 Model Comparison

Compare the performance of Naive Bayes, Logistic Regression, and MLP using accuracy, precision, recall, and F1-score.

### 📈 Spam Probability Estimation

Each model provides an estimated probability that the entered message belongs to the spam class.

### 🧹 Text Preprocessing

Messages are normalized using a shared preprocessing function before feature extraction.

### 📚 Model Insights

View model information and evaluation results to understand how the algorithms perform.

### 🕘 Prediction History

Recent prediction results can be viewed through the application's history interface.

History is stored locally in the visitor's browser using LocalStorage rather than a central database.

### 📱 Responsive Interface

The frontend is designed to provide a consistent experience across desktop and smaller screens.

### ☁️ Cloud Deployment

The frontend and FastAPI backend are deployed through Vercel, making the application accessible through a public URL.

---

## 🏗️ 4. System Architecture

Spam Guard follows a frontend-backend-machine-learning architecture.

```mermaid
flowchart TD
    A["User enters SMS message"] --> B["Frontend: HTML, CSS, JavaScript"]
    B --> C["FastAPI Prediction API"]
    C --> D["Text Preprocessing"]
    D --> E["TF-IDF Vectorizer"]
    E --> F["Trained ML Models"]
    F --> G["Multinomial Naive Bayes"]
    F --> H["Logistic Regression"]
    F --> I["MLP Neural Network"]
    G --> J["Prediction and Spam Probability"]
    H --> J
    I --> J
    J --> K["Frontend displays results"]
    K --> L["Prediction History"]
```

### Workflow Explanation

1. The user enters an SMS message in the web interface.
2. JavaScript sends the message to the FastAPI backend.
3. The backend receives the message through the prediction endpoint.
4. The shared preprocessing function cleans and normalizes the text.
5. The trained TF-IDF vectorizer converts the processed text into numerical features.
6. The selected machine learning model analyses those features.
7. The model generates a classification and estimated spam probability.
8. The backend returns the result to the frontend in JSON format.
9. The frontend displays the prediction and probability to the user.
10. The recent result can be retained in the browser's local prediction history.

---

## 🧰 5. Technology Stack

| Technology   | Purpose                                     |
| ------------ | ------------------------------------------- |
| Python 3.13  | Main programming language                   |
| FastAPI      | Backend REST API                            |
| Uvicorn      | Local ASGI server                           |
| Scikit-learn | Machine learning algorithms                 |
| Pandas       | Dataset loading and manipulation            |
| NumPy        | Numerical operations                        |
| SciPy        | Scientific computing dependency             |
| Joblib       | Saving and loading trained models           |
| TF-IDF       | Text feature extraction                     |
| HTML5        | Frontend structure                          |
| CSS3         | Interface styling and responsive layout     |
| JavaScript   | Frontend interactions and API communication |
| LocalStorage | Browser-based prediction history            |
| Git & GitHub | Version control and source code hosting     |
| Vercel       | Cloud deployment                            |

---

## 📂 6. Project Structure

```text
spam-guard/
│
├── app.py
│
├── classifier.py
│
├── preprocessing.py
│
├── settings.py
│
├── models/
│   ├── naive_bayes.joblib
│   ├── logistic_regression.joblib
│   ├── mlp.joblib
│   ├── vectorizer.joblib
│   ├── evaluation_metrics.json
│   └── README.md
│
├── public/
│   ├── index.html
│   │
│   ├── assets/
│   │   ├── app.js
│   │   ├── styles.css
│   │   └── favicon.svg
│   │
│   └── data/
│       └── evaluation_metrics.json
│
├── .env.example
├── .gitignore
├── .python-version
├── .vercelignore
│
├── DEPLOYMENT.md
├── pyproject.toml
├── requirements.txt
├── vercel.json
└── README.md
```

### Important Files

| File                       | Description                                                                 |
| -------------------------- | --------------------------------------------------------------------------- |
| `app.py`                   | FastAPI application, model loading, health checks, and prediction endpoints |
| `classifier.py`            | Dataset processing, model training, evaluation, and model saving            |
| `preprocessing.py`         | Shared text cleaning and normalization functions                            |
| `settings.py`              | Shared backend classification configuration                                 |
| `models/`                  | Saved trained models, TF-IDF vectorizer, and evaluation results             |
| `public/index.html`        | Main website structure                                                      |
| `public/assets/styles.css` | Website styling and responsive design                                       |
| `public/assets/app.js`     | Frontend functionality and API communication                                |
| `requirements.txt`         | Python package dependencies                                                 |
| `pyproject.toml`           | Python project configuration and dependency declarations                    |
| `vercel.json`              | Vercel function configuration                                               |
| `.python-version`          | Python runtime selection                                                    |
| `DEPLOYMENT.md`            | Additional deployment instructions                                          |

**Dataset note:** The original `spam.csv` dataset is intentionally excluded from GitHub. It is needed locally when retraining the models, but it is not required for normal inference when the trained model artifacts are already available.

---

## 📚 7. Dataset Description

The project uses the **SMS Spam Collection Dataset**, containing labelled SMS messages.

The dataset contains two important columns:

| Column | Description                       |
| ------ | --------------------------------- |
| `v1`   | Message category: `ham` or `spam` |
| `v2`   | Actual SMS message text           |

### Dataset Distribution

The final reported dataset contains 5,572 messages.

| Category  | Number of Messages | Percentage |
| --------- | -----------------: | ---------: |
| HAM       |              4,825 |     86.60% |
| SPAM      |                747 |     13.40% |
| **Total** |          **5,572** |   **100%** |

The dataset is imbalanced because legitimate messages significantly outnumber spam messages.

To reduce the impact of this imbalance, the project uses stratified splitting and balanced training weights where configured.

### Training and Testing Split

The dataset is divided using an 80:20 stratified train-test split.

| Dataset      | Messages |
| ------------ | -------: |
| Training set |    4,457 |
| Testing set  |    1,115 |
| Total        |    5,572 |

The random state is set to `42` to make the split reproducible.

The TF-IDF vectorizer is fitted only on the training data. The testing data is transformed using that already-fitted vectorizer to avoid information leakage from the test set.

---

## 🧹 8. Natural Language Processing and Preprocessing

Raw SMS messages contain uppercase letters, punctuation, URLs, and unnecessary whitespace.

Preprocessing makes the messages more consistent before feature extraction.

Spam Guard uses one shared `clean_text()` function for both training and prediction.

### Preprocessing Steps

**1. Lowercase Conversion**

All text is converted to lowercase.

Example:

```text
"CONGRATULATIONS You WON!"
```

becomes:

```text
"congratulations you won"
```

**2. URL Normalization**

Detected URLs and common domain names are replaced with a common token:

```text
"http://example.com"
```

becomes:

```text
"urltoken"
```

This preserves the presence of a URL without treating every URL as a separate vocabulary item.

**3. Punctuation Removal**

Non-alphanumeric punctuation is removed while retaining digits.

**4. Whitespace Normalization**

Repeated spaces and unnecessary whitespace are collapsed into a single space.

### Example

Original message:

```text
URGENT! Your bank account will be suspended today.
Verify your account immediately using this link:
http://example.com
```

After preprocessing:

```text
urgent your bank account will be suspended today
verify your account immediately using this link urltoken
```

---

## 🔢 9. Feature Extraction Using TF-IDF

Machine learning algorithms cannot directly understand raw text. Text must first be converted into numerical features.

Spam Guard uses **TF-IDF (Term Frequency–Inverse Document Frequency)**.

TF-IDF gives numerical importance to words based on their occurrence in a message and their distribution across the document collection.

The project uses:

| Parameter                 | Value             |
| ------------------------- | ----------------- |
| Feature extraction method | TF-IDF            |
| Maximum features          | 5,000             |
| Stop words                | English           |
| N-gram range              | Unigrams `(1, 1)` |
| Normalization             | L2                |
| IDF weighting             | Enabled           |

### Why TF-IDF?

- Converts text into numerical feature vectors.
- Gives greater importance to informative words.
- Reduces the influence of words that appear frequently throughout the dataset.
- Provides a common feature representation for all three models.

The same fitted vectorizer is used during inference to ensure that incoming messages are represented consistently with the training data.

---

## 🤖 10. Machine Learning Algorithms

Spam Guard implements three classification algorithms.

### 10.1 Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem.

It estimates the probability of a message belonging to a particular class based on the features present in that message.

**Advantages:**

- Computationally efficient.
- Suitable for text classification.
- Works effectively with sparse TF-IDF features.
- Provides probability estimates through `predict_proba()`.

**Configuration:**

- Algorithm: `MultinomialNB`
- Smoothing parameter: `alpha = 1.0`
- Prior fitting: Enabled

### 10.2 Logistic Regression

Logistic Regression is a supervised classification algorithm that estimates the probability of a message belonging to a class.

It uses a logistic function to map model scores into probability estimates.

**Advantages:**

- Effective for text classification.
- Provides probability estimates.
- Offers a useful comparison with probabilistic and neural-network approaches.
- Supports balanced class weights.

**Configuration:**

| Parameter                  | Value               |
| -------------------------- | ------------------- |
| Algorithm                  | Logistic Regression |
| Maximum iterations         | 1,000               |
| Solver                     | LBFGS               |
| Regularization parameter C | 1.0                 |
| Class weight               | Balanced            |
| Random state               | 42                  |

### 10.3 Multi-Layer Perceptron (MLP) Neural Network

The MLP is a feed-forward artificial neural network.

It learns patterns in numerical input features using interconnected neurons and a hidden layer.

**Architecture:**

- Input layer: TF-IDF feature vector with up to 5,000 features.
- Hidden layer: 32 neurons.
- Activation function: ReLU.
- Output layer: Two classes, HAM and SPAM.

**Configuration:**

| Parameter               | Value           |
| ----------------------- | --------------- |
| Algorithm               | `MLPClassifier` |
| Hidden layer size       | `(32,)`         |
| Activation              | ReLU            |
| Solver                  | Adam            |
| Learning rate           | 0.001           |
| Batch size              | 128             |
| Maximum iterations      | 60              |
| Early stopping          | Enabled         |
| Validation fraction     | 0.10            |
| Random state            | 42              |
| Training sample weights | Balanced        |

### Why Use Three Models?

Using multiple algorithms makes it possible to compare different approaches to the same classification problem.

- Naive Bayes provides a probabilistic baseline.
- Logistic Regression provides a linear classification approach.
- MLP provides a neural-network-based approach.

The comparison helps identify differences in accuracy, spam precision, recall, and F1-score.

---

## 📊 11. Model Evaluation and Results

The models were evaluated using a held-out test dataset containing 1,115 messages.

The following metrics were calculated:

| Metric    | Meaning                                                       |
| --------- | ------------------------------------------------------------- |
| Accuracy  | Overall proportion of correct predictions                     |
| Precision | Proportion of predicted spam messages that were actually spam |
| Recall    | Proportion of actual spam messages correctly detected         |
| F1-score  | Harmonic mean of precision and recall                         |

### Final Reported Performance

| Model                   |   Accuracy | Spam Precision | Spam Recall | Spam F1-score |
| ----------------------- | ---------: | -------------: | ----------: | ------------: |
| Multinomial Naive Bayes | **97.31%** |     **98.37%** |      81.21% |        88.97% |
| Logistic Regression     |     96.50% |         81.98% |  **94.63%** |        87.85% |
| MLP Neural Network      |     96.05% |         79.66% |  **94.63%** |        86.50% |

**Best accuracy:** Multinomial Naive Bayes — 97.31%.

**Best spam recall:** Logistic Regression and MLP — 94.63%.

**Best spam precision:** Multinomial Naive Bayes — 98.37%.

These results demonstrate that different algorithms have different strengths. Naive Bayes achieved the highest overall accuracy and spam precision, while Logistic Regression and MLP detected a larger proportion of the spam messages in the test set.

### Confusion Matrices

A confusion matrix compares actual labels with predicted labels.

Rows represent actual classes and columns represent predicted classes.

#### Multinomial Naive Bayes

```text
                  Predicted
                HAM    SPAM
Actual HAM      964      2
Actual SPAM      28    121
```

#### Logistic Regression

```text
                  Predicted
                HAM    SPAM
Actual HAM      935     31
Actual SPAM       8    141
```

#### MLP Neural Network

```text
                  Predicted
                HAM    SPAM
Actual HAM      930     36
Actual SPAM       8    141
```

**Interpretation:**

- True Positive: Spam correctly identified as spam.
- True Negative: Ham correctly identified as ham.
- False Positive: Ham incorrectly identified as spam.
- False Negative: Spam incorrectly identified as ham.

The evaluation results are based on the reported local training run dated 2 December 2026. They should not be interpreted as a guarantee of performance on every new message.

---

## ⚙️ 12. How Classification Works

When a user submits a message, the backend uses the selected model to calculate its estimated spam probability.

The system applies the configured spam decision level from `settings.py`.

The output is:

- `SPAM` when the estimated spam probability meets the configured decision level.
- `HAM` otherwise.

The application also returns the complementary ham probability.

For example:

```text
Message:
Congratulations! You have won a free gift card.

Model:
MLP Neural Network

Prediction:
SPAM

Estimated Spam Probability:
91.81%
```

The probability is a model estimate, not a guarantee that the message is malicious.

---

## 🔌 13. Backend API Documentation

The backend is implemented using FastAPI.

### Available Endpoints

| Method | Endpoint       | Purpose                               |
| ------ | -------------- | ------------------------------------- |
| GET    | `/api`         | API information                       |
| GET    | `/api/health`  | Check backend and model availability  |
| GET    | `/api/metrics` | Retrieve model evaluation metrics     |
| GET    | `/api/models`  | Retrieve available model information  |
| POST   | `/api/predict` | Classify a message                    |
| GET    | `/docs`        | Interactive Swagger API documentation |

### Health Check

Request:

```http
GET /api/health
```

Example response:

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

### Prediction API

Request:

```http
POST /api/predict
Content-Type: application/json
```

Example request body:

```json
{
  "message": "Congratulations! You have won a free gift card.",
  "model": "mlp"
}
```

Supported model keys:

- `naive_bayes`
- `logistic_regression`
- `mlp`

The response includes:

- Predicted class.
- Spam probability.
- Ham probability.
- Model name and key.
- Explanation.
- Message character count.
- Message word count.

### API Documentation

The deployed FastAPI application provides interactive documentation at:

[https://spam-guard-protection.vercel.app/docs](https://spam-guard-protection.vercel.app/docs)

---

## 💻 14. Run the Project Locally

Follow these steps to run Spam Guard on a Windows computer.

### Prerequisites

Install:

- Python 3.13 (64-bit)
- Visual Studio Code
- Git (optional, for version control)

### Step 1: Clone the Repository

Open the VS Code terminal:

```bash
git clone https://github.com/balushetty07/spam-guard.git
```

Move into the project directory:

```bash
cd spam-guard
```

### Step 2: Prepare the Dataset

Place the SMS Spam Collection dataset file named `spam.csv` in the root project directory, alongside `classifier.py`.

The CSV must contain the columns `v1` and `v2`.

The dataset is intentionally not included in this GitHub repository.

### Step 3: Create a Virtual Environment

```bash
py -3.13 -m venv .venv
```

### Step 4: Install Dependencies

```bash
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

```bash
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 5: Train the Models

```bash
.\.venv\Scripts\python.exe classifier.py
```

This generates the trained model artifacts inside the `models/` directory:

```text
models/
├── naive_bayes.joblib
├── logistic_regression.joblib
├── mlp.joblib
├── vectorizer.joblib
└── evaluation_metrics.json
```

### Step 6: Start the Backend

```bash
.\.venv\Scripts\python.exe -m uvicorn app:app --reload --port 8000
```

### Step 7: Open the Website

Visit:

```text
http://127.0.0.1:8000
```

Check the API:

```text
http://127.0.0.1:8000/api/health
```

Open interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## ☁️ 15. Deployment on Vercel

Spam Guard is deployed using Vercel.

### Deployment Architecture

- Frontend: Static HTML, CSS, and JavaScript files served from `public/`.
- Backend: FastAPI application running as a Python Function.
- Model artifacts: Trained `.joblib` files stored in the repository's `models/` directory.
- Runtime: Python 3.13.
- Machine learning library: Scikit-learn 1.9.1.

### Deployment Steps

1. Push the project source code and trusted trained model artifacts to GitHub.
2. Import the GitHub repository into Vercel.
3. Select the project root as the root directory.
4. Configure the Python runtime using the included project configuration.
5. Deploy the application.
6. Verify the health, metrics, and prediction endpoints.

The repository includes `vercel.json`, `pyproject.toml`, `.python-version`, and the required dependency declarations.

### Production URL

[https://spam-guard-protection.vercel.app/](https://spam-guard-protection.vercel.app/)

The production API health endpoint confirms that all three models are available.

---

## 🔐 16. Security, Privacy and Limitations

Spam Guard is an academic machine learning project intended for demonstration and learning.

Important considerations:

- The system classifies message text based on patterns learned from its training dataset.
- A SPAM prediction does not independently prove that a sender or URL is malicious.
- A HAM prediction does not guarantee that a message is safe.
- Spam probability estimates may not be perfectly calibrated.
- The model may perform differently on languages, message formats, or scam patterns not adequately represented in the training data.
- Messages submitted for prediction are sent to the backend API for analysis.
- Recent prediction history is stored in browser LocalStorage, not in a shared server-side database.
- The application does not authenticate SMS senders or independently verify URLs.
- Only trusted model artifacts generated by the project's own training pipeline should be loaded. Joblib model files use Python object deserialization and must not be obtained from untrusted sources.

This project should be treated as a classification and educational tool, not as a replacement for security software or independent verification.

---

## 🚀 17. Future Enhancements

Possible future improvements include:

- Adding larger and more diverse SMS datasets.
- Improving detection of new phishing and scam patterns.
- Supporting multiple languages.
- Exploring additional machine learning algorithms.
- Improving probability calibration.
- Adding automated unit and integration tests.
- Introducing user accounts and cloud-based prediction history.
- Adding model explainability to show which text patterns influence predictions.
- Adding continuous model evaluation and retraining.
- Improving API monitoring and deployment automation.

---

## 🎓 18. Academic Project Information

**Project Title:** Spam Guard — Intelligent SMS Spam Detection System

**Domain:** Machine Learning and Natural Language Processing

**Programming Language:** Python

**Department:** Electronics and Communication Engineering

**Institution:** SJCE, Mysuru

### Project Contributors

- **Balu S** — Project implementation
- **Vijaya Kumar**
- **Ganesh SP**

---

## 📖 19. Key Learning Outcomes

Through this project, the following concepts and technologies are demonstrated:

1. Understanding and handling a labelled text dataset.
2. Applying NLP preprocessing techniques.
3. Converting text into numerical features using TF-IDF.
4. Implementing supervised machine learning algorithms.
5. Training and evaluating multiple classification models.
6. Understanding accuracy, precision, recall, F1-score, and confusion matrices.
7. Saving and loading trained models using Joblib.
8. Developing REST APIs using FastAPI.
9. Connecting a JavaScript frontend to a Python backend.
10. Deploying a machine learning application using Vercel.
11. Managing project source code using Git and GitHub.

---

## 🙌 20. Acknowledgements

We acknowledge the contributors of the SMS Spam Collection Dataset and the developers of the open-source Python machine learning ecosystem, particularly Scikit-learn, Pandas, NumPy, FastAPI, and Joblib.

We also acknowledge the tools and platforms used for development, version control, and deployment.

---

\<p align="center">
&#x20; \<strong>🛡️ Spam Guard — Making Message Classification Smarter.\</strong>
&#x20; \<br>
&#x20; \<sub>Built with Python, Machine Learning, NLP, and FastAPI.\</sub>
\</p>
