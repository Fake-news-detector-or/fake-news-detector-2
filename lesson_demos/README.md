# Lesson demos (simple, standalone)

Three short files that connect the fake-news project to the rest of the NLP2 lectures.
They do **not** change the web app or the reported paper results. (The web app has its own built-in chat
assistant in `src/chatbot.py` + `POST /api/chat`; `02_chatbot.py` below is the small standalone lecture version.)

| File | Lecture(s) | What it demonstrates |
|---|---|---|
| `01_ir_and_recommender.py` | 4, 5–6, 3 | Inverted index + Boolean AND; TF-IDF cosine ranked search; content-based recommendation on real cleaned ISOT articles; a tiny toy user-user collaborative-filtering example (and why ISOT cannot train CF) |
| `02_chatbot.py` | 7 | Rule-based ELIZA-style replies; retrieval-based FAQ using TF-IDF cosine; GUS-style frame/slot task helper |
| `03_encoder_decoder.py` | 8 | A tiny GRU encoder–decoder (seq2seq) that learns to reverse 3-digit sequences, showing the encoder → context vector → decoder architecture and its bottleneck |

Run them from the project folder:

```bash
python lesson_demos/01_ir_and_recommender.py
python lesson_demos/02_chatbot.py
python lesson_demos/03_encoder_decoder.py
```

Interactive FAQ chatbot:

```bash
python lesson_demos/02_chatbot.py --interactive
```

See `NLP2_COURSE_MAP.md` for the full lesson map, bonus checklist, and presentation order.
