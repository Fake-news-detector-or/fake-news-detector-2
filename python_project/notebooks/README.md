# Team Presentation Notebooks

These are the **seven notebooks** used by the seven team members. Their filenames intentionally match the requested structure exactly (no numeric prefixes).

| Team member | Notebook | Topic |
|---|---|---|
| 1 | [preprocessing.ipynb](preprocessing.ipynb) | Preprocessing |
| 2 | [embedding.ipynb](embedding.ipynb) | Embedding |
| 3 | [rnn.ipynb](rnn.ipynb) | RNN / BiRNN |
| 4 | [lstm.ipynb](lstm.ipynb) | LSTM |
| 5 | [chatbot.ipynb](chatbot.ipynb) | Chatbot |
| 6 | [recommendation.ipynb](recommendation.ipynb) | Recommendation System |
| 7 | [ranked_list.ipynb](ranked_list.ipynb) | Ranked List |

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
| BiRNN sequence classifier | `rnn.ipynb` | `rnn.py` |
| LSTM sequence classifier | `lstm.ipynb` | `lstm.py` |
| Hybrid FAQ chatbot (rules + retrieval) | `chatbot.ipynb` | `chatbot.py` |
| Content-based and collaborative news recommendations | `recommendation.ipynb` | `recommendation.py` |
| Boolean search, inverted index, TF-IDF ranking, Cosine and Jaccard | `ranked_list.ipynb` | `ranked_list.py` |

**Important for the presentation:** the live primary model is the subject-held-out Character TF-IDF + SVM when its three subject-holdout artifact files are present. It is not a separate eighth notebook. Explain its inference in `embedding.ipynb`, and cite `experiments/retrain_char_svm.py` when asked how the final subject-held-out training split and evaluation were produced. The other model rows in the website's historical comparison use the earlier evaluation split, so do not compare those numbers directly with the subject-held-out test.
