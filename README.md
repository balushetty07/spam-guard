# Spam Guard — Message Intelligence

A premium dark, responsive frontend (HTML/CSS/JavaScript) backed by FastAPI and the project's three scikit-learn models: Multinomial Naive Bayes, Logistic Regression, and an MLP Neural Network.

**This is a separate Vercel project.** It does not modify the existing Streamlit app.

## Quick start

1. Install Python 3.13 and copy `spam.csv` into this folder.
2. Create an environment and install requirements:

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Train the models:

   ```powershell
   .\.venv\Scripts\python.exe classifier.py
   ```

4. Start locally:

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app:app --reload --port 8000
   ```

5. Open `http://127.0.0.1:8000`.

Read [DEPLOYMENT.md](DEPLOYMENT.md) before deploying to Vercel. It contains the model parameters, results, API notes, Python version requirements, and deployment steps.

## Important

The generated ZIP cannot include your personal `spam.csv` or the actual trained `.joblib` files because those files were not uploaded in this conversation. The website includes the last evaluation numbers you supplied, but live prediction remains disabled until you train the models in this separate folder. Do not mistake the displayed saved evaluation report for a newly retrained result.

## Contributors

- Balu S — Project implementation · [GitHub](https://github.com/balushetty07)
- Vijaya Kumar
- Ganesh SP

Department of Electronics and Communication Engineering · SJCE, Mysuru.
