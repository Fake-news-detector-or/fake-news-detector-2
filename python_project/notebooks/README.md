# Team Presentation Notebooks

These are the **seven notebooks** used by the seven team members. Their filenames intentionally match the requested structure exactly (no numeric prefixes).

| Team member | Responsibility | Notebook | Python module |
|---|---|---|---|
| 1 | Preprocessing | [preprocessing.ipynb](preprocessing.ipynb) | `preprocessing.py` |
| 2 | Embedding & Research Model (Primary) | [embedding.ipynb](embedding.ipynb) | `embedding.py` |
| 3 | Bidirectional Simple RNN | [rnn.ipynb](rnn.ipynb) | `rnn.py` |
| 4 | LSTM | [lstm.ipynb](lstm.ipynb) | `lstm.py` |
| 5 | Chatbot | [chatbot.ipynb](chatbot.ipynb) | `chatbot.py` |
| 6 | Recommendation System | [recommendation.ipynb](recommendation.ipynb) | `recommendation.py` |
| 7 | Ranked List / Information Retrieval | [ranked_list.ipynb](ranked_list.ipynb) | `ranked_list.py` |

Each notebook is a walkthrough of the corresponding runtime module in `python_project/`. The Embedding notebook is retained as the dedicated second team member's section.

## Matching Python modules

- `preprocessing.py`
- `embedding.py`
- `rnn.py`
- `lstm.py`
- `chatbot.py`
- `recommendation.py`
- `ranked_list.py`

The Flask application loads the saved artifacts from `python_project/models/`. Do not retrain or overwrite model weights just to run the website.


## Model and feature ownership (where to present each part)

| Model / component | Presentation notebook | Runtime file / training source |
|---|---|---|
| Text cleaning, tokenization, lemmatization and stemming | `preprocessing.ipynb` | `preprocessing.py` |
| TF-IDF + Logistic Regression (baseline) | `embedding.ipynb` | `embedding.py` |
| SBERT embeddings + SVM | `embedding.ipynb` | `embedding.py` |
| Character TF-IDF + SVM (cased / improved SVM) | `embedding.ipynb` | `embedding.py` |
| Current subject-held-out Character TF-IDF + SVM | `embedding.ipynb` for inference and feature explanation | Training/evaluation: `experiments/retrain_char_svm.py`; metrics: `models/char_svm_subject_holdout_metrics.json` |
| Bidirectional Simple RNN live classifier | `rnn.ipynb` | `rnn.py` + `models/best_model.pt.zip` + `models/birnn_vocab.json` |
| LSTM sequence classifier | `lstm.ipynb` | `lstm.py` |
| Hybrid FAQ chatbot (rules + retrieval) | `chatbot.ipynb` | `chatbot.py` |
| Content-based and collaborative news recommendations | `recommendation.ipynb` | `recommendation.py` |
| Boolean search, inverted index, TF-IDF ranking, Cosine and Jaccard | `ranked_list.ipynb` | `ranked_list.py` |

**Important for the presentation:** the live primary model is the subject-held-out Character TF-IDF + SVM when its three subject-holdout artifact files are present. It is not a separate eighth notebook. Explain its inference in `embedding.ipynb`, and cite `experiments/retrain_char_svm.py` when asked how the final subject-held-out training split and evaluation were produced. The other model rows in the website's historical comparison use the earlier evaluation split, so do not compare those numbers directly with the subject-held-out test.


## Model and component map for the presentation

| Component | Notebook |
|---|---|
| Text cleaning, tokenization, stopwords, stemming, lemmatization | `preprocessing.ipynb` |
| TF-IDF, Character N-grams, Linear SVM, Research Paper Extension | `embedding.ipynb` |
| Bidirectional Simple RNN, Embedding Layer, Hidden States, Sequence Classification | `rnn.ipynb` |
| LSTM gates and Cell State | `lstm.ipynb` |
| FAQ, Rule-based Responses and Retrieval | `chatbot.ipynb` |
| Content-Based and Collaborative Filtering | `recommendation.ipynb` |
| Boolean Retrieval, Inverted Index, TF-IDF Ranking, Cosine and Jaccard | `ranked_list.ipynb` |

## Shared application components

- Model evaluation and comparison: `app.py` + `web/app.js`
- Model loading and prediction API: `app.py`
- Website interface: `web/index.html`
- Website styling: `web/styles.css`
- Model weights and evaluation artifacts: `models/`

**Research comparison:** keep the paper-based SVM versus the project's extended SVM comparison in `embedding.ipynb`. RNN and LSTM are separate sequence-model components, not the research-paper extension.

The saved checkpoint is loaded by the live Flask application as the third predictor, displayed as **Bidirectional Simple RNN** (no framework prefix in the UI). The checkpoint currently has no verified aggregate test metrics in the repository; the website therefore displays per-article predictions and marks aggregate accuracy/Macro F1 as not recorded.
