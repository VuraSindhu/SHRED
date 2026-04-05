import unittest
from fastapi.testclient import TestClient
from src.api.app import app

class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_predict_endpoint(self):
        response = self.client.post("/predict", json={"text": "This is a test email"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("is_spam", response.json())

if __name__ == '__main__':
    unittest.main()
