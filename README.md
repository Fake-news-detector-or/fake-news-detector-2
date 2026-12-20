# Fake News Detector (ISOT)

End-to-end fake news detection on the ISOT dataset: leakage-aware preprocessing, embedding and RNN experiments,
a trained LSTM, a TF-IDF baseline, SBERT + SVM, our paper-based improvement (cased character n-gram TF-IDF + SVM),
a web app with a built-in offline chat assistant in the main page.

## Start here if you are a beginner

1. Read **`PAPER_SIMPLE_GUIDE.md`** (English) or **`PAPER_SIMPLE_GUIDE.ar.md`** (Arabic): the 2026 paper,
   our one-change improvement, and concrete ideas for how to improve it further.
2. Read and run **`simple_paper_demo.py`**: one small file, heavily commented, that trains the baseline and
   our improved model on the same split and prints the comparison (~2 minutes).
   ```bash
   python simple_paper_demo.py
   ```
3. **`TEAM_TASKS.md`** / **`TEAM_TASKS.ar.md`**: the 7-person task split, commands, and presentation order.
4. **`REPORT.md`** / **`REPORT.ar.md`**: the full final report (English / Arabic) - real data, NLP2 lesson map,
   paper + improvement results, architecture diagrams, limitations, bonus checklist and viva Q&A.
5. **Presentation:** **`Fake_News_Detection_NLP2_Presentation.pptx`** (17 slides, 16:9, speaker notes included;
   PDF preview: `Fake_News_Detection_NLP2_Presentation.pdf`). Rebuild with `python docs/make_presentation.py`.
6. **`NLP2_COURSE_MAP.md`**: short answer to "does it fit NLP2 and the bonus?" plus the lecture-to-file map
   and **three tiny standalone `lesson_demos/`** for IR/recommender, chatbots, and encoder-decoder.
7. The full application stays simple to run:

**One command runs everything:**

```bash
pip install -r requirements.txt     # Python 3.10 - 3.12
python app.py
```

`python app.py` will: (1) get `Fake.csv` / `True.csv` (uses `data/raw/` if present, otherwise downloads them),
(2) clean the text and build chronological, title-grouped train/validation/test splits, (3) train the LSTM and
word/character TF-IDF baseline, train SBERT + SVM, and evaluate each model on the held-out test set,
(4) start the web app at http://127.0.0.1:5057 without opening a browser tab.
Open that URL in your existing tab. Add `--open-browser` only if you want Python to launch a browser.
If the app was already running before you copied the latest files, stop it (Ctrl+C) and run `python app.py`
again so the new `/api/chat` endpoint and the always-visible chat panel in the main page are served.
Existing outputs are reused only when they match the current split manifest and text fingerprints.
The first startup can take a few minutes while the recommendation index is built.
The TF-IDF baseline is stored as `models/baseline.pkl`; the LSTM stays in Keras' native
`models/lstm_model.keras` format. Only load pickle/joblib model files from a trusted source.

| Command | What it does |
|---|---|
| `python simple_paper_demo.py` | beginner version: baseline vs cased character TF-IDF + SVM (~2 min) |
| `python app.py` | full pipeline, evaluates all available models, then starts the app |
| `python app.py --demo` | 1-minute check on synthetic data (kept in `demo_run/`, the UI shows a demo banner, scores are meaningless) |
| `python app.py --retrain --epochs 15` | train again (e.g. more epochs) |
| `python -m src.improved_svm` | train/evaluate only the improved char TF-IDF + SVM model (70/15/15 split) |
| `python -m src.sbert_svm --reuse-existing-embeddings` | train and evaluate calibrated SVM on the existing SBERT vectors |
| `python research_paper/paper_replication.py` | full 2026-paper replication + ablation (seed 42, 60/20/20) |
| `python research_paper/paper_replication.py --seeds 43 44 45 46` | add the extra split seeds for the SVM comparison |
| `python docs/make_presentation.py` | rebuild the 17-slide PowerPoint presentation (requires `python-pptx`, `matplotlib`) |
| `python app.py --rebuild-data` | redo cleaning and splits |
| `python app.py --open-browser` | open the app in your default browser |
| `python app.py --port 8000` | run on another port without opening a browser |
| `python app.py --no-serve` | prepare data and train only |
| `python -m pytest tests` | unit + API tests (83 tests) |
| `python -m src.chatbot "How accurate is the model?"` | ask the project chatbot from the terminal (`python -m src.chatbot` alone = interactive) |

On the current machine, the full CPU run took about 7 minutes for the LSTM; first-time SBERT
embedding generation adds several more minutes. Timing depends on hardware and whether the verified
embedding cache already exists.

## Run all research notebooks
The `python app.py` pipeline does not run the comparison notebooks or the lesson demos. Three small,
standalone course demos (they do not touch the web app or the reported results):

```bash
python lesson_demos/01_ir_and_recommender.py   # inverted index, Boolean AND, TF-IDF cosine, recommender (+ toy CF)
python lesson_demos/02_chatbot.py              # rule-based ELIZA, retrieval FAQ bot, frame/slot helper (--interactive works)
python lesson_demos/03_encoder_decoder.py      # toy GRU encoder–decoder reversing 3 digits (~20 s, ~92% exact match)
```

`NLP2_COURSE_MAP.md` maps every available NLP2 lecture (`محاضرات المنصة`) to the project or one of these demos.

To execute notebooks manually, open `notebooks/` in VS Code and use **Run All** in this order: 01, 02, 03, 04,
then `research_paper/notebooks/05_research_paper_2026.ipynb` (already executed; reads saved results).
Notebook 02 downloads GloVe and SBERT weights when enabled; Notebook 03 trains several RNN models. Run
`python app.py` afterward to build the final serving models and start the web app.

## If the dataset download fails
Download `Fake.csv` and `True.csv` from
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset, put them in `data/raw/`, and run `python app.py` again.

## Structure
```
index.html               complete UI (HTML, CSS, and JavaScript in one file), including the always-visible chat panel in the main field + round shortcut button
app.py                   one-command pipeline, Flask API, and model prediction
simple_paper_demo.py     beginner-friendly paper experiment (baseline vs our improvement)
PAPER_SIMPLE_GUIDE.md    the paper, the improvement, and how to improve it (English)
PAPER_SIMPLE_GUIDE.ar.md same guide in Arabic
TEAM_TASKS.md / .ar.md   7-person task plan and presentation guide
REPORT.md / .ar.md       full final report (English / Arabic)
Fake_News_Detection_NLP2_Presentation.pptx  final 17-slide presentation (speaker notes included)
Fake_News_Detection_NLP2_Presentation.pdf   PDF preview of the final presentation
NLP2_COURSE_MAP.md       real-data answer, NLP2 lecture map, bonus checklist
lesson_demos/            3 tiny standalone demos: 01 IR+recommender, 02 chatbot, 03 encoder-decoder
src/preprocessing.py     cleaning (removes Reuters datelines, links, boilerplate to avoid label leakage)
src/data.py              dataset download + chronological, title-grouped splits
src/encoding.py          word/character TF-IDF and LSTM token encoding
src/train.py             regularized LSTM + TF-IDF/LogReg training, metrics, plots
src/demo_data.py         synthetic data for --demo
src/birnn.py             retained team-model loader (not loaded by the web app)
src/recommender.py       hybrid TF-IDF/SBERT recommendations and random test samples
src/sbert_svm.py         SBERT + SVM training and prediction
src/improved_svm.py      our improvement: cased character TF-IDF + calibrated Linear SVM
src/chatbot.py           offline project chatbot: rules + FAQ retrieval + session frame + latest-analysis context
notebooks/               the four team/model notebooks retained from the ZIP
research_paper/          2026 paper replication, notebook, and comparison results
docs/                    architecture diagrams, report material, presentation generator (make_presentation.py, ppt_kit.py)
data/  models/  results/ generated files (big files are git-ignored)
tests/                   unit + API tests (test_core.py, test_chatbot.py)
```

The four team notebooks and `research_paper/` are retained because they contain the team's experiments and the
2026 research-bonus replication/results. The extra standalone BiRNN notebook was removed; its existing
checkpoint/metrics are retained, but the web app does not load or display BiRNN. The separate `src/` modules
are active pipeline components; the old ZIP is a simpler snapshot and does not include all current serving
and research features.

## What the app shows
Verdicts from the LSTM, SBERT + SVM, the TF-IDF baseline, and our improved cased character TF-IDF + SVM, a warning
when they disagree, the words that pushed the baseline toward fake or real, the character n-grams that pushed the
improved model, and held-out test-set metrics for each available model.
Use **Load random test article** to fill the form with an article from the held-out test split. **Find similar news**
gets a ranked list of cleaned ISOT articles using word-bigram TF-IDF and, when a verified cache is available,
Sentence-BERT similarity. This is content-based retrieval; the displayed real/fake labels are dataset labels,
not a fact-check, and match scores are not probabilities.
Collaborative filtering is not used because this dataset has no user-item ratings or interaction history.

**Project assistant (chatbot).** The chat box sits right at the top of the main field of the page, always
visible and ready — no button needed: type a question and press Enter. The round blue button at the
bottom-right (with a "Questions about the project? Ask the assistant" teaser pill) is a shortcut that scrolls
back to the chat and focuses the input. It answers questions about the project in **English or Arabic** —
no LLM, no API key, no internet:

1. **Rules** — greetings, thanks and goodbye (ELIZA style).
2. **Retrieval** — TF-IDF cosine similarity against 328 English + 123 Arabic FAQ examples covering the paper,
   improvement, results, dataset, code, team roles, presentation and lesson demos.
3. **Session frame** — remembers the last topic, so follow-ups like "tell me more" or "why?" work; the refresh
   button in the chat header starts a new chat.
4. **Latest-analysis context** — after you press **Analyze article**, ask "Explain my last analysis" (or
   "اشرح آخر تحليل") and the bot explains the verdict, each model's score and whether the models agreed.
5. Anything unknown gets a friendly fallback with clickable suggested questions.

The conversation lives only in the browser tab (nothing is stored on the server). Open
`http://127.0.0.1:5057/` and use the chat panel at the top of the main field, add `#chat` to the URL
(`http://127.0.0.1:5057/#chat`) to scroll to and focus it, or run `python -m src.chatbot` in a terminal.
It also covers the NLP2 Chatbots lecture (Lecture 7): ELIZA rules, retrieval bots and frame/slot memory.

## API
- `GET /api/health`, `GET /api/metrics`, `GET /api/sample`
- `POST /api/predict` with `{"title": "...", "text": "..."}` returns the verdict, per-model probabilities and top words
- `POST /api/recommendations` with `{"title": "...", "text": "..."}` returns up to five similar dataset articles,
  with ranking method and lexical/semantic score details where available
- `POST /api/chat` with `{"message": "...", "state": {...}, "context": {...}}` returns the assistant's `reply`,
  `source` (`rule` / `retrieval` / `followup` / `session` / `context` / `fallback` / `empty`), `intent`, `matched`,
  `confidence`, `lang`, `suggestions` and the updated `state`. `state` and `context` are optional: the chat panel sends
  the previous `state` (`{"topic": ..., "turns": ...}`) and its latest `/api/predict` result; the server validates
  both and ignores anything unexpected. Messages are limited to 500 characters; bad requests return `400` with `error`.

The split groups normalized duplicate headlines and assigns date groups chronologically; exact 70/15/15 sizes
are approximate. Model selection, thresholds, and calibration use validation data only. The test set is held out
for final reporting. This reduces common leakage and tuning errors, but cannot eliminate overfitting or prove
performance on publishers or datasets not represented in ISOT.

## Embedding experiments (test set, from notebook 02)
| Embedding | Accuracy | F1 | ROC-AUC | MCC |
|---|---:|---:|---:|---:|
| Word2Vec (mean) | 0.9592 | 0.9544 | 0.9929 | 0.9177 |
| SBERT (all-MiniLM-L6-v2) | 0.9591 | 0.9540 | 0.9924 | 0.9174 |
| SBERT + SVM (all-MiniLM-L6-v2) | 0.9591 | 0.9541 | 0.9925 | 0.9173 |
| Word2Vec (TF-IDF weighted) | 0.9484 | 0.9421 | 0.9894 | 0.8957 |
| GloVe 100d (mean) | 0.9261 | 0.9168 | 0.9772 | 0.8506 |

LSTM, baseline, and SBERT + SVM results are written to `results/final_results.csv`
and `models/metrics.json`. The SBERT-SVM training command selects scaling, regularization, and its
fake-news decision threshold on the validation split, then evaluates once on the held-out test split.
It saves `models/sbert_svm.joblib`; the web app loads it when present. The first run without
`--reuse-existing-embeddings` encodes the articles with `all-MiniLM-L6-v2` (network access may be
needed once). Reuse the legacy `.npy` vectors only when they were produced from the current splits.

## Research paper (2026)
The paper replication and its comparison against our SVM improvement use a separate 60/20/20 protocol.
Start with [the simple guide](./PAPER_SIMPLE_GUIDE.md) ([Arabic](./PAPER_SIMPLE_GUIDE.ar.md)), then see
[the replication notes](./research_paper/README.md) and
[research notebook](./research_paper/notebooks/05_research_paper_2026.ipynb).

Result in one line: the paper-style TF-IDF + SVM gets test F1 **0.9824** (122 errors), while our single change
— cased character n-gram TF-IDF + the same linear SVM family — gets **0.9981** (**13 errors**) on the same
7,718-article test split (F1 gain +0.0157, 95 % CI [+0.0127, +0.0189], McNemar p ≈ 9.2 × 10⁻²⁹; 5-seed mean
F1 **0.9985 ± 0.0006** vs 0.9817 ± 0.0018). These scores are on leakage-cleaned ISOT and are not directly
comparable to the paper's raw-ISOT table, and they do not establish cross-dataset performance.

## Limits
ISOT is easy: real articles come from Reuters, fake ones from flagged sites, so the classes differ in topic and style.
High scores here do not mean the models detect falsehood in general. The models score writing style and do not check facts.
"# fake-news-detector-2" 
