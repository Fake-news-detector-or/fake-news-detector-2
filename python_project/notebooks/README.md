# Seven numbered presentation notebooks

These are the seven notebooks to use for the project walkthrough. They are numbered in presentation order.

| # | Notebook | Topic |
|---|---|---|
| 01 | [01_preprocessing.ipynb](01_preprocessing.ipynb) | Preprocessing |
| 02 | [02_embedding.ipynb](02_embedding.ipynb) | Embedding |
| 03 | [03_rnn.ipynb](03_rnn.ipynb) | RNN |
| 04 | [04_lstm.ipynb](04_lstm.ipynb) | LSTM |
| 05 | [05_chatbot.ipynb](05_chatbot.ipynb) | Chatbot |
| 06 | [06_recommendation.ipynb](06_recommendation.ipynb) | Recommendation |
| 07 | [07_ranked_list.ipynb](07_ranked_list.ipynb) | Ranked List |

## Runtime Python modules

The application imports runtime code from the `python_project/` package:

- `python_project/preprocessing.py` — preprocessing functions used by the application.
- `python_project/embedding.py` — embedding/model loading and prediction helpers used by the application.

The numbered notebooks are for walkthrough and explanation. The Flask app runs the Python modules and loads existing saved model files from `python_project/models/`.

**Important:** Do not run notebook cells that train or save models as part of the normal application startup. No model training is required to launch the website.
