import json
import re
import torch

def load_vocabulary(folder):
    path = folder / "birnn_vocab.json"
    words = json.loads(path.read_text(encoding="utf8"))
    vocabulary = {}
    for index, word in enumerate(words):
        vocabulary[word] = index
    return vocabulary

def encode(texts, vocabulary, max_length):
    sequences = []
    for text in texts:
        words = re.findall(r"\w+", text.lower())
        ids = []
        for word in words[:max_length]:
            ids.append(vocabulary.get(word, 1))
        sequences.append(ids or [1])

    length_list = []
    for ids in sequences:
        length_list.append(len(ids))
    lengths = torch.tensor(length_list)
    width = int(lengths.max())
    batch = torch.zeros((len(texts), width), dtype=torch.long)
    for row, ids in enumerate(sequences):
        batch[row, :len(ids)] = torch.tensor(ids)
    return batch, lengths


def _make_model(config, checkpoint_state, torch):
    from torch.nn.utils.rnn import pack_padded_sequence

    class BiRNNClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if config["cell"] == "RNN":
                rnn_class = torch.nn.RNN
            elif config["cell"] == "GRU":
                rnn_class = torch.nn.GRU
            elif config["cell"] == "LSTM":
                rnn_class = torch.nn.LSTM
            else:
                raise KeyError(config["cell"])
            if config["num_layers"] > 1:
                rnn_dropout = config["dropout"]
            else:
                rnn_dropout = 0.0
            self.cell = config["cell"]
            self.emb = torch.nn.Embedding(config["vocab"], config["emb"], padding_idx=0)
            self.rnn = rnn_class(config["emb"], config["hid"], num_layers=config["num_layers"],
                                 bidirectional=True, batch_first=True,
                                 dropout=rnn_dropout)
            self.drop = torch.nn.Dropout(config["dropout"])
            self.fc = torch.nn.Linear(config["hid"] * 2, 1)

        def forward(self, x, lengths):
            embedded = self.drop(self.emb(x))
            packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, hidden = self.rnn(packed)
            if self.cell == "LSTM":
                hidden = hidden[0]
            features = torch.cat([hidden[-2], hidden[-1]], dim=1)
            return self.fc(self.drop(features)).squeeze(1)

    model = BiRNNClassifier()
    model.load_state_dict(checkpoint_state)
    model.eval()
    return model


def load(folder):
    file = folder / "best_model.pt.zip"
    data = torch.load(file, map_location="cpu", weights_only=True)
    config = data["config"]
    model = _make_model(config, data["state_dict"], torch)
    vocabulary = load_vocabulary(folder)
    return model, vocabulary, config["max_len"]

def predict(bundle, text):
    model, vocabulary, length = bundle
    batch, lengths = encode([text], vocabulary, length)
    with torch.inference_mode():
        score = model(batch, lengths)
        return torch.sigmoid(score).item()


phrases = {
    "likely real news": "الخبر على الأرجح حقيقي",
    "likely fake news": "الخبر على الأرجح مزيف",
    "models agree": "النماذج متفقة",
    "models disagree": "النماذج مختلفة"
}
words = ["<start>", "<end>"]
for phrase in list(phrases) + list(phrases.values()):
    for word in phrase.split():
        if word not in words:
            words.append(word)

def ids(text):
    result = []
    for word in text.split():
        result.append(words.index(word))
    return result

class Translator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(len(words), 16)
        self.encoder = torch.nn.GRU(16, 32, batch_first=True)
        self.decoder = torch.nn.GRU(16, 32, batch_first=True)
        self.output = torch.nn.Linear(64, len(words))

    def attend(self, hidden, encoded):
        scores = hidden @ encoded.transpose(1, 2)
        weights = torch.softmax(scores / hidden.size(-1) ** 0.5, dim=-1)
        context = weights @ encoded
        combined = torch.cat([hidden, context], dim=-1)
        return self.output(combined), weights

    @torch.inference_mode()
    def translate(self, phrase):
        source = torch.tensor([ids(phrase)])
        encoded, state = self.encoder(self.embedding(source))
        token = 0
        result = []
        attention = []
        for step in range(8):
            current = torch.tensor([[token]])
            hidden, state = self.decoder(self.embedding(current), state)
            scores, weights = self.attend(hidden, encoded)
            token = scores.argmax().item()
            if token == 1:
                break
            result.append(words[token])
            attention.append(weights[0, 0].tolist())
        return " ".join(result), attention

def train_translator():
    torch.manual_seed(42)
    model = Translator()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = torch.nn.CrossEntropyLoss()
    for epoch in range(60):
        for english, arabic in phrases.items():
            source = torch.tensor([ids(english)])
            start = torch.tensor([[0] + ids(arabic)])
            target = torch.tensor(ids(arabic) + [1])
            encoded, state = model.encoder(model.embedding(source))
            hidden, _ = model.decoder(model.embedding(start), state)
            scores, _ = model.attend(hidden, encoded)
            loss = loss_function(scores[0], target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model

def load_translator(folder):
    model = Translator()
    weights = torch.load(folder / "translator.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(weights)
    return model.eval()
