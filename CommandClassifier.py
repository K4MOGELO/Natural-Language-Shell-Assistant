import os
import numpy as np
import pandas as pd
import spacy

class CommandClassifier:
    def __init__(self, lr=1e-2):
        self.nlp = spacy.load("en_core_web_lg")
        self.intents = []
        self.W = None
        self.b = None
        self.lr = lr
        self.dim = self.nlp.vocab.vectors_length

    def softmax(self, z):
        e = np.exp(z - np.max(z))
        return e / np.sum(e)

    def train(self, training_data_file, epochs=200, batch_size=16):
        df = pd.read_csv(training_data_file, usecols=["label", "text"], engine="python", on_bad_lines="skip")
        texts = df['text'].tolist()
        labels = df['label'].tolist()

        self.intents = sorted(set(labels))
        idx_of = {label: i for i, label in enumerate(self.intents)}
        C = len(self.intents)
        D = self.dim

        self.W = np.random.randn(C, D) * 0.01
        self.b = np.zeros(C)

        X = np.stack([self.nlp(text).vector for text in texts])
        y = np.array([idx_of[label] for label in labels])
        N = len(y)

        for _ in range(epochs):
            perm = np.random.permutation(N)
            X_shuffled, y_shuffled = X[perm], y[perm]
            for i in range(0, N, batch_size):
                xb = X_shuffled[i:i+batch_size]
                yb = y_shuffled[i:i+batch_size]

                logits = xb.dot(self.W.T) + self.b
                probs = np.apply_along_axis(self.softmax, 1, logits)

                probs[np.arange(len(yb)), yb] -= 1
                dW = probs.T.dot(xb) / len(yb)
                db = probs.mean(axis=0)

                self.W -= self.lr * dW
                self.b -= self.lr * db

    def predict(self, text):
        vec = self.nlp(text).vector
        logits = self.W.dot(vec) + self.b
        probs = self.softmax(logits)
        idx = int(np.argmax(probs))
        return self.intents[idx], float(probs[idx])

    def save(self, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, 'classifier_model.npz')
        np.savez(path,
                 W=self.W,
                 b=self.b,
                 intents=np.array(self.intents, dtype=object))

    @classmethod
    def load(cls, model_dir):
        path = os.path.join(model_dir, 'classifier_model.npz')
        data = np.load(path, allow_pickle=True)
        obj = cls()
        obj.W = data['W']
        obj.b = data['b']
        obj.intents = data['intents'].tolist()
        return obj
