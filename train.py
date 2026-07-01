import os
import sys
import pandas as pd
import spacy

from CommandClassifier import CommandClassifier

def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_CSV = os.path.join(BASE_DIR, "Data", "classifier_data.csv")
    MODEL_DIR = os.path.join(BASE_DIR, "models")

    if not os.path.exists(DATA_CSV):
        print(f"Training data not found: {DATA_CSV}")
        sys.exit(1)

    try:
        nlp = spacy.load("en_core_web_lg")
    except OSError:
        print("Please `python -m spacy download en_core_web_lg` first.")
        sys.exit(1)

    clf = CommandClassifier()
    clf.train(DATA_CSV)
    clf.save(MODEL_DIR)

    sys.exit(0)


if __name__ == "__main__":
    main()
