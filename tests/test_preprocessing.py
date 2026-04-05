import unittest
from src.data_preprocessing import clean_data
import pandas as pd

class TestPreprocessing(unittest.TestCase):
    def test_clean_data(self):
        data = {'text': ['Hello World', 'Spam Email'], 'label': [0, 1]}
        df = pd.DataFrame(data)
        cleaned_df = clean_data(df)
        self.assertEqual(len(cleaned_df), 2)

if __name__ == '__main__':
    unittest.main()
