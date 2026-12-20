"""NLP2 lesson demo 3 — Encoder-Decoder (Seq2Seq) from Lecture 8 (Machine Translation).

The lecture explains neural machine translation with an encoder-decoder:
  * ENCODER reads the source sequence and compresses it into a context vector (its final hidden state).
  * DECODER starts from a <BOS> token and generates the target sequence one token at a time,
    using the encoder state as its starting point.

To keep the code short and fast we use a TOY task: reverse a 3-digit sequence
(1 2 3 -> 3 2 1).  This is NOT a translation system, but it has the exact same
encoder -> context vector -> decoder structure.  The toy uses all 125 possible
3-digit sequences (100 train, 25 test), so training takes only a few seconds on CPU.

Run:
    python lesson_demos/03_encoder_decoder.py
"""

import itertools
import time

import keras
import numpy as np
from keras import layers

# ---------------------------------------------------------------------------
# 1. Settings and toy data
# ---------------------------------------------------------------------------
DIGITS = [1, 2, 3, 4, 5]        # token values in the sequences
SEQ_LEN = 3                     # fixed sequence length for this toy
BOS = 6                         # beginning-of-sequence token for the decoder
VOCAB_SIZE = 7                  # tokens 0..6 (0 is unused padding slot)
HIDDEN_SIZE = 64
EPOCHS = 150
SEED = 42

keras.utils.set_random_seed(SEED)
start_time = time.time()

# All 5 x 5 x 5 = 125 sequences: e.g. [1, 4, 2].
all_sequences = [list(seq) for seq in itertools.product(DIGITS, repeat=SEQ_LEN)]
# Shuffle with a fixed seed, then make an 80% train / 20% test split.
rng = np.random.default_rng(SEED)
all_sequences = [all_sequences[i] for i in rng.permutation(len(all_sequences))]
split = int(0.8 * len(all_sequences))
train_sequences = all_sequences[:split]
test_sequences = all_sequences[split:]


def build_arrays(sequences):
    """Create encoder input, decoder input and target arrays.

    Example: sequence [1, 4, 2]
      encoder_input = [1, 4, 2]
      target        = [2, 4, 1]          (the desired output)
      decoder_input = [BOS, 2, 4]        (BOS followed by the previous target tokens)
    """
    encoder_input = np.array(sequences, dtype="int32")
    targets = np.array([list(reversed(seq)) for seq in sequences], dtype="int32")
    decoder_input = np.zeros_like(targets)
    decoder_input[:, 0] = BOS
    decoder_input[:, 1:] = targets[:, :-1]
    return encoder_input, decoder_input, targets


enc_train, dec_train, y_train = build_arrays(train_sequences)
enc_test, dec_test, y_test = build_arrays(test_sequences)

print("=" * 78)
print("ENCODER-DECODER (SEQ2SEQ) — toy task: reverse a 3-digit sequence")
print("=" * 78)
print(f"Train sequences: {len(train_sequences)} | Test sequences: {len(test_sequences)}")
print("Example pair -> source:", [1, 4, 2], " target:", [2, 4, 1])
print("Decoder input for that pair:", [BOS, 2, 4], "(BOS = beginning-of-sequence token)\n")

# ---------------------------------------------------------------------------
# 2. Build the encoder-decoder model
# ---------------------------------------------------------------------------
# Shared embedding: maps each digit id to a small dense vector.
embedding = layers.Embedding(VOCAB_SIZE, 16, name="token_embedding")

# ENCODER: reads the source sequence and returns its final hidden state (the context vector).
encoder_inputs = keras.Input(shape=(None,), name="source_sequence")
encoder_embedded = embedding(encoder_inputs)
_, encoder_state = layers.GRU(HIDDEN_SIZE, return_state=True, name="encoder_gru")(encoder_embedded)

# DECODER: starts from the encoder state, reads the target prefix, predicts the next token.
decoder_inputs = keras.Input(shape=(None,), name="target_prefix")
decoder_embedded = embedding(decoder_inputs)
decoder_outputs = layers.GRU(HIDDEN_SIZE, return_sequences=True, name="decoder_gru")(
    decoder_embedded, initial_state=encoder_state
)
next_token_probabilities = layers.Dense(VOCAB_SIZE, activation="softmax", name="next_token")(decoder_outputs)

model = keras.Model([encoder_inputs, decoder_inputs], next_token_probabilities, name="toy_encoder_decoder")
model.summary()
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01),
              loss="sparse_categorical_crossentropy")

# ---------------------------------------------------------------------------
# 3. Train (teacher forcing: we give the decoder the correct previous tokens)
# ---------------------------------------------------------------------------
history = model.fit([enc_train, dec_train], y_train, epochs=EPOCHS, batch_size=16, verbose=0)
print(f"\nTraining done in {time.time() - start_time:.1f}s | "
      f"loss: first epoch {history.history['loss'][0]:.3f} -> last epoch {history.history['loss'][-1]:.4f}")

# ---------------------------------------------------------------------------
# 4. Generate output one token at a time (no cheating: use our own previous predictions)
# ---------------------------------------------------------------------------
def reverse_with_model(sequence):
    """Encoder reads `sequence`; decoder generates tokens until SEQ_LEN tokens are produced."""
    encoder_input = np.array([sequence], dtype="int32")
    decoder_input = np.array([[BOS]], dtype="int32")      # start with <BOS>
    output = []
    for _ in range(SEQ_LEN):
        probabilities = model([encoder_input, decoder_input], training=False).numpy()[0, -1]
        next_token = int(probabilities.argmax())
        output.append(next_token)
        decoder_input = np.concatenate([decoder_input, [[next_token]]], axis=1)
    return output


def exact_match_score(sequences):
    correct = 0
    for sequence in sequences:
        predicted = reverse_with_model(sequence)
        if predicted == list(reversed(sequence)):
            correct += 1
    return correct


print("\nExamples from the test set (source -> model output | expected):")
shown = 0
for sequence in test_sequences:
    predicted = reverse_with_model(sequence)
    if predicted != list(reversed(sequence)) and shown < 3:
        print(f"  {sequence} -> {predicted}  | expected {list(reversed(sequence))}   <-- mistake")
    elif shown < 5 and predicted == list(reversed(sequence)):
        print(f"  {sequence} -> {predicted}  | expected {list(reversed(sequence))}   correct")
        shown += 1
    if shown >= 5:
        break

correct = exact_match_score(test_sequences)
print(f"\nTest exact-match accuracy: {correct}/{len(test_sequences)} = {correct / len(test_sequences):.2%}")

print("\n" + "=" * 78)
print("What you just built (same idea as Lecture 8 Machine Translation):")
print("  source -> [ENCODER GRU] -> context vector (final hidden state)")
print("                              |")
print("  <BOS> -> [DECODER GRU] <---+  -> next token -> feed it back -> next token ...")
print("\nLimitation from the lecture: the single context vector is a bottleneck.")
print("Seq2Seq with ATTENTION lets the decoder look at every encoder step, not only the last one.")
print("Real machine translation replaces the toy digits with words/subwords and uses parallel sentences.")
print("=" * 78)
