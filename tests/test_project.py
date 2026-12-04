"""Unit and artifact integration tests for sentiment inference."""

import unittest

from src.config import ID2LABEL
from src.inference import BaselinePredictor, BertPredictor
from src.preprocess import Vocabulary, clean_text


class PreprocessingTests(unittest.TestCase):
    def test_cleaning_preserves_financial_terms(self):
        self.assertEqual(clean_text("$AAPL #Gains https://example.com @trader"), "$aapl gains")

    def test_vocabulary_build_and_empty_input(self):
        vocabulary = Vocabulary(min_freq=1)
        vocabulary.build(["$TSLA rises", "$TSLA falls"])
        self.assertIn("$tsla", vocabulary.token2idx)
        with self.assertRaises(ValueError):
            vocabulary.encode("  ", 10)

    def test_label_mapping(self):
        self.assertEqual(ID2LABEL, {0: "Bearish", 1: "Bullish", 2: "Neutral"})


class BaselineIntegrationTests(unittest.TestCase):
    def test_existing_models_load_and_predict(self):
        for name in ("rnn", "lstm", "gru", "best"):
            result = BaselinePredictor(name).predict("Company shares rally after strong earnings")
            self.assertIn(result["label"], set(ID2LABEL.values()))
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)

    def test_empty_text_rejected(self):
        predictor = BaselinePredictor("best")
        with self.assertRaises(ValueError):
            predictor.predict("")

    def test_long_text_is_truncated_and_missing_bert_is_clear(self):
        result = BaselinePredictor("gru").predict("growth " * 200)
        self.assertIn(result["label"], set(ID2LABEL.values()))
        with self.assertRaisesRegex(FileNotFoundError, "BERT artifacts not found"):
            BertPredictor("models/no_such_bert_model")


if __name__ == "__main__":
    unittest.main()
