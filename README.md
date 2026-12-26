# Fake News Detector
### An Integrated Machine Learning, Natural Language Processing & Intelligent News Retrieval Platform

<p align="center">

**Detect · Analyze · Retrieve · Recommend**

</p>

An end-to-end intelligent news analysis platform that combines Machine Learning, Natural Language Processing (NLP), Information Retrieval, and recommendation techniques to classify news articles as **Real or Fake**, retrieve relevant content, and provide an interactive user experience.

The system is designed with a modular architecture that separates dataset management, model development, inference, information retrieval, and web application functionality.

---

## Overview

Fake News Detector is more than a binary classification model. It integrates multiple intelligent components into a unified application:

- **Fake News Classification:** Machine learning-based identification of potentially fake and real news.
- **Text Processing:** Text normalization, cleaning, and feature extraction.
- **Machine Learning:** Character-level TF-IDF and Linear Support Vector Machine (SVM).
- **Neural Network Components:** Additional RNN and LSTM implementations.
- **Information Retrieval:** Inverted indexing, Boolean retrieval, and ranked search.
- **Similarity Analysis:** TF-IDF-based document representation with Cosine and Jaccard similarity.
- **News Recommendation:** Retrieval of related articles.
- **Conversational Interface:** A lightweight hybrid rule-based and retrieval-based chatbot.
- **Web Application:** A Flask-based interface connecting the system components.

## System Architecture

The final presentation architecture is organized into four main units. The Classification unit contains Preprocessing, Embedding / Feature Extraction, Simple RNN, and LSTM. Information Retrieval, Recommendation, and Chatbot are separate integrated components connected through the Flask application.

![Fake News Detector — System Architecture](Architecture_Images/FakeNews_System_Architecture.svg)

**Open the [full-size system architecture diagram](Architecture_Images/FakeNews_System_Architecture.svg).**

| Architecture unit | Notebook / explanation | Python implementation |
|---|---|---|
| Classification — Preprocessing | [preprocessing.ipynb](python_project/notebooks/preprocessing.ipynb) | [preprocessing.py](python_project/preprocessing.py) |
| Classification — Embedding & Research Model | [embedding.ipynb](python_project/notebooks/embedding.ipynb) | [embedding.py](python_project/embedding.py) |
| Classification — Simple RNN | [rnn.ipynb](python_project/notebooks/rnn.ipynb) | [rnn.py](python_project/rnn.py) |
| Classification — LSTM | [lstm.ipynb](python_project/notebooks/lstm.ipynb) | [lstm.py](python_project/lstm.py) |
| Chatbot | [chatbot.ipynb](python_project/notebooks/chatbot.ipynb) | [chatbot.py](python_project/chatbot.py) |
| Recommendation System | [recommendation.ipynb](python_project/notebooks/recommendation.ipynb) | [recommendation.py](python_project/recommendation.py) |
| Ranked List / Information Retrieval | [ranked_list.ipynb](python_project/notebooks/ranked_list.ipynb) | [ranked_list.py](python_project/ranked_list.py) |

The live Flask integration is in [app.py](app.py). The website files are [index.html](web/index.html), [app.js](web/app.js), and [styles.css](web/styles.css). Saved models and evaluation artifacts are stored in [python_project/models/](python_project/models/).

### Core Architecture Layers

| Layer | Responsibility |
|---|---|
| Data Layer | Stores and organizes the original news datasets. |
| Preprocessing Layer | Cleans, normalizes, and prepares text. |
| Model Layer | Trains and loads machine learning models. |
| Retrieval Layer | Builds inverted indexes and retrieves relevant documents. |
| Intelligence Layer | Handles recommendations and chatbot interactions. |
| Application Layer | Exposes the system through Flask and API endpoints. |

---

## Repository Structure

The repository follows the requested seven-person presentation layout. Notebook filenames are intentionally kept **without numeric prefixes** so they match the team handout exactly.

```text
FakeNews/
│
├── .vscode/
├── data/
│   └── ISOT/
│       ├── Fake.csv
│       ├── True.csv
│       └── README.md
│
├── python_project/
│   ├── models/
│   ├── notebooks/
│   │   ├── preprocessing.ipynb
│   │   ├── embedding.ipynb
│   │   ├── rnn.ipynb
│   │   ├── lstm.ipynb
│   │   ├── chatbot.ipynb
│   │   ├── recommendation.ipynb
│   │   └── ranked_list.ipynb
│   │
│   ├── preprocessing.py
│   ├── embedding.py
│   ├── rnn.py
│   ├── lstm.py
│   ├── chatbot.py
│   ├── recommendation.py
│   └── ranked_list.py
│
├── web/
├── app.py
├── README.md
└── Architecture_Images/
    ├── FakeNews_System_Architecture.svg
    └── README.md
```

`python_project/requirements.txt` is also retained for installing the Python dependencies. Existing trained model files remain inside `python_project/models/`.

### Directory Responsibilities

| Directory / File | Description |
|---|---|
| `data/ISOT/` | Original Fake and Real news datasets. |
| `experiments/` | Model training and experimental workflows. |
| `python_project/models/` | Trained models, checkpoints, and evaluation artifacts. |
| `preprocessing.py` | Text cleaning and preprocessing utilities. |
| `embedding.py` | Text representation and embedding functionality. |
| `lstm.py` | LSTM-based neural network implementation. |
| `rnn.py` | Recurrent neural network components. |
| `ranked_list.py` | Information retrieval and ranked document search. |
| `recommendation.py` | Related-news recommendation functionality. |
| `chatbot.py` | Conversational logic and retrieval-based responses. |
| `app.py` | Main Flask application and component integration. |

---

## Dataset & Data Preparation

The project uses the **ISOT Fake News Dataset**, containing two original CSV files:

| Dataset File | Label | Description |
|---|---:|---|
| `True.csv` | 0 | Real news articles. |
| `Fake.csv` | 1 | Fake news articles. |

The original files are merged programmatically into a unified dataset during the retraining workflow.

### Dataset Preparation Pipeline

1. Load real and fake news articles.
2. Assign binary labels.
3. Apply text cleaning and normalization.
4. Remove duplicate records.
5. Organize related samples into groups.
6. Split the dataset into training, calibration, validation, and testing subsets.

### Evaluation Data Strategy

| Subset | Purpose |
|---|---|
| Training | Learning model parameters. |
| Calibration | Calibrating prediction probabilities. |
| Validation | Comparing configurations and selecting the model. |
| Testing | Evaluating final generalization performance. |

A group-aware stratified splitting strategy is used to reduce information leakage between related samples while maintaining class distribution.

---

## Machine Learning & Classification

### Character-Level TF-IDF + Linear SVM

The improved classification experiment uses character-level TF-IDF features combined with a Linear Support Vector Machine.

This approach captures character patterns and writing structures rather than relying exclusively on complete words.

**Feature extraction configuration:**

```python
TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=5,
    max_features=120_000,
    sublinear_tf=True
)
```

### Model Training Workflow

The retraining pipeline includes:

1. Dataset loading and preparation.
2. Text preprocessing and duplicate removal.
3. Group-aware stratified data splitting.
4. Character-level TF-IDF feature extraction.
5. Linear SVM training.
6. Hyperparameter comparison using multiple C values.
7. Probability calibration.
8. Validation-based model selection.
9. Final evaluation on the held-out test set.
10. Saving trained artifacts and evaluation reports.

### Model Selection

Multiple regularization settings are evaluated:

```text
C = 0.1
C = 0.3
C = 1.0
```

The selected configuration is determined using validation performance rather than test-set results.

### Neural Network Components

The repository retains an RNN notebook and implementation for the team's separate presentation section. The live web detector currently loads LSTM and the research-extended Character TF-IDF + Linear SVM; RNN is not part of the live prediction architecture. The LSTM provides the active recurrent neural-network comparison.

---

## Information Retrieval Engine

The retrieval component provides document search independently of the classification pipeline.

### Main Components

**1. Text Processing**

- Tokenization.
- Stop-word removal.
- Text normalization.

**2. Term-Document Representation**

Documents are represented using TF-IDF weighting.

**3. Inverted Index**

Each term is associated with a sorted posting list containing the IDs of documents in which it appears.

**4. Boolean Retrieval**

Supports:

- AND: Intersection of posting lists.
- OR: Union of posting lists.
- NOT: Difference / exclusion.
- Parenthesized expressions and operator precedence.

**5. Ranked Retrieval**

Retrieved documents can be ranked using:

- Cosine Similarity.
- Jaccard Similarity.

The retrieval engine separates document matching from similarity-based ranking.

---

## News Recommendation

The recommendation component uses the retrieval engine to identify articles related to a given query or news item.

Its purpose is to help users explore related content rather than perform another independent fake-news classification.

---

## Conversational Assistant

The project includes a lightweight hybrid chatbot.

Its architecture combines:

- Rule-based response handling.
- Retrieval-based matching.
- Context-aware interactions.
- Lightweight task and conversation state management.

The chatbot is not presented as a generative large language model or a guaranteed fact-checking service.

---

## Web Application & API

The application is built using Flask and integrates the backend components into a unified interface.

### Available API Endpoints

| Endpoint | Function |
|---|---|
| `/api/health` | Application and model availability status. |
| `/api/metrics` | Model evaluation metrics. |
| `/api/sample` | Sample news retrieval. |
| `/api/predict` | Fake/Real news classification. |
| `/api/search` | News retrieval and similarity ranking. |
| `/api/recommendations` | Related-news recommendations. |
| `/api/chat` | Chatbot interaction. |

### Prediction Workflow

```text
News Input
    |
    v
Text Preprocessing
    |
    v
Feature Extraction
    |
    v
Trained Classification Model
    |
    v
Prediction & Confidence Information
    |
    v
Web Application Response
```

---

## Installation & Environment Setup

### Requirements

- Python 3.10 or later, subject to dependency compatibility.
- pip.
- The required project dependencies.
- Trained model artifacts.
- Dataset files for training and retrieval operations.

### 1. Clone the Repository

```bash
git clone https://github.com/Fake-news-detector-or/fake-news-detector-2.git

cd fake-news-detector-2
```

### 2. Install Dependencies

```bash
python -m pip install -r python_project/requirements.txt
```

### 3. Verify Project Files

Ensure that the required model artifacts are available in:

```text
python_project/models/
```

For training and data preparation, ensure that the original dataset files are available in:

```text
data/ISOT/
```

---

## Running the Application

Start the application from the repository root:

```bash
python app.py
```

Open the local application:

**http://127.0.0.1:5097**

The application loads its available components and exposes the corresponding web functionality.

---

## Model Retraining & Experiments

The project provides a dedicated retraining script:

```bash
python experiments/retrain_char_svm.py
```

This script is intended for model development and evaluation, not routine application startup.

It generates model artifacts and evaluation outputs according to its configured paths.

**Important:** Retraining is optional. Existing trained models can be reused without retraining every time the application starts.

Back up existing model artifacts before replacing them with newly trained versions.

---

## Evaluation & Performance

The project supports evaluation using standard classification metrics, including:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Macro F1.
- Confusion Matrix.

Evaluation artifacts are generated by the corresponding training workflow.

Actual performance values should be reported from the saved evaluation results rather than assumed or hardcoded.

---

## Technical Considerations & Limitations

- Classification results are model predictions, not definitive verification of factual accuracy.
- Dataset quality and representativeness directly affect model performance.
- Similarity scores indicate textual similarity, not factual correctness.
- Retrieval and classification are separate system functionalities.
- Probability calibration does not guarantee that predicted probabilities are perfectly reliable.
- Performance on the ISOT dataset does not automatically establish generalization to every news source or domain.
- OCR-based image text extraction is not documented as an integrated feature in this repository version.

---

## Documentation

For additional implementation details, model evaluation, known limitations, and retraining instructions, see:

- [Python Project Documentation](https://github.com/Fake-news-detector-or/fake-news-detector-2/blob/main/python_project/README.md)
- [Repository Source Code](https://github.com/Fake-news-detector-or/fake-news-detector-2)

---

## Project Objectives

The project demonstrates the integration of several core concepts in Machine Learning and NLP:

1. Binary text classification.
2. Character-level feature engineering.
3. Model training and evaluation.
4. Text preprocessing and representation.
5. Inverted indexing and Boolean retrieval.
6. Similarity-based document ranking.
7. Content recommendation.
8. Hybrid conversational systems.
9. Backend and API integration.

The overall objective is to build a modular, extensible news analysis platform that combines classification, retrieval, and intelligent content exploration.

---

**Fake News Detector**

*An Integrated Machine Learning & Natural Language Processing Project.*


## Team responsibility and presentation map

The project is divided into seven presentation responsibilities. Each member owns the matching notebook and its corresponding Python component.

| Team member | Responsibility | Notebook | Runtime module |
|---|---|---|---|
| Member 1 | Text preprocessing | `preprocessing.ipynb` | `preprocessing.py` |
| Member 2 | Embedding & Research Model (primary model) | `embedding.ipynb` | `embedding.py` |
| Member 3 | RNN presentation component (separate from live app) | `rnn.ipynb` | `rnn.py` |
| Member 4 | LSTM | `lstm.ipynb` | `lstm.py` |
| Member 5 | Chatbot | `chatbot.ipynb` | `chatbot.py` |
| Member 6 | Recommendation System | `recommendation.ipynb` | `recommendation.py` |
| Member 7 | Ranked List / Information Retrieval | `ranked_list.ipynb` | `ranked_list.py` |

### Model and component ownership

| Model / component | Presentation notebook |
|---|---|
| Text cleaning, tokenization, stop-word handling, stemming and lemmatization | `preprocessing.ipynb` |
| TF-IDF and Character N-grams | `embedding.ipynb` |
| Linear SVM and Research Paper Extension | `embedding.ipynb` |
| RNN presentation component, embedding layer, hidden states and sequence classification | `rnn.ipynb` |
| LSTM gates and cell state | `lstm.ipynb` |
| FAQ, rule-based responses and retrieval chatbot | `chatbot.ipynb` |
| Content-Based and Collaborative Filtering | `recommendation.ipynb` |
| Boolean Retrieval and Inverted Index | `ranked_list.ipynb` |
| TF-IDF ranking, Cosine Similarity and Jaccard Similarity | `ranked_list.ipynb` |

### Shared application components

| Component | Responsible files |
|---|---|
| Model evaluation and comparison | `app.py` and `web/app.js` |
| Model loading and prediction API | `app.py` |
| Website interface | `web/index.html` |
| Website styling | `web/styles.css` |
| API integration | `app.py` |
| Trained model weights and evaluation artifacts | `python_project/models/` |

### Final presentation structure

```text
FakeNews/
├── data/
│   └── ISOT/
├── python_project/
│   ├── models/
│   ├── notebooks/
│   │   ├── preprocessing.ipynb
│   │   ├── embedding.ipynb
│   │   ├── rnn.ipynb
│   │   ├── lstm.ipynb
│   │   ├── chatbot.ipynb
│   │   ├── recommendation.ipynb
│   │   └── ranked_list.ipynb
│   ├── preprocessing.py
│   ├── embedding.py
│   ├── rnn.py
│   ├── lstm.py
│   ├── chatbot.py
│   ├── recommendation.py
│   └── ranked_list.py
├── web/
├── app.py
├── README.md
└── Architecture_Images/
```

### Model selection and implementation note

The live application architecture uses **LSTM + Character TF-IDF + Linear SVM**. The RNN notebook is retained as a separate presentation component and is not loaded by the live app.

The research comparison belongs inside `embedding.ipynb`: compare the paper-based SVM approach with the project's extended SVM. Do not present the RNN or LSTM as the research-paper extension.

The saved RNN checkpoint (`best_model.pt.zip`) and vocabulary (`birnn_vocab.json`) are loaded by the live app as **Simple RNN**. The model is shown as a third live predictor alongside LSTM and Character TF-IDF + SVM. The UI labels this model Simple RNN while loading the existing saved BiRNN checkpoint. The comparison section displays its live prediction beside LSTM and Character SVM for the same article; the static accuracy table remains limited to models with verified saved aggregate test metrics.

All seven notebooks are the presentation and code-explanation locations for their respective components. The web application uses the Python modules and saved model artifacts; running a notebook is not required to start the website.
