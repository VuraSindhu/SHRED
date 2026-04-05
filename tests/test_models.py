import unittest
from src.models.cnn_model import create_cnn_model

class TestModels(unittest.TestCase):
    def test_cnn_model_creation(self):
        model = create_cnn_model(vocab_size=1000, embedding_dim=50, max_length=100)
        self.assertIsNotNone(model)

if __name__ == '__main__':
    unittest.main()
