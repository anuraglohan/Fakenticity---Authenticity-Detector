"""
Comprehensive data preprocessing pipeline for fake review detection.
Handles text cleaning, label encoding, data validation, and exploratory analysis.
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class ReviewPreprocessor:
    """Data preprocessing pipeline for review classification."""
    
    def __init__(self, input_file='fake_reviews_dataset.csv', output_file='processed_reviews.csv'):
        # Automatically detect project root (parent of the /data folder)
        BASE_DIR = Path(__file__).resolve().parent.parent
        DATA_DIR = BASE_DIR / "data"

        self.input_file = DATA_DIR / input_file
        self.output_file = DATA_DIR / output_file
        self.df = None
        
    def load_data(self):
        """Load raw CSV file."""
        print(f"Loading data from {self.input_file}...")
        self.df = pd.read_csv(self.input_file)
        print(f"✓ Loaded {len(self.df)} reviews")
        return self
    
    def check_data_quality(self):
        """Validate data structure and identify issues."""
        print("\n=== DATA QUALITY CHECK ===")
        
        # Check required columns
        required_cols = ['text_', 'label']
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        
        if missing_cols:
            print(f"✗ Missing columns: {missing_cols}")
            return False
        
        print(f"✓ Required columns present: {required_cols}")
        
        # Check for missing values
        missing_counts = self.df[required_cols].isnull().sum()
        if missing_counts.sum() > 0:
            print(f"⚠ Missing values:\n{missing_counts}")
            self.df = self.df.dropna(subset=required_cols)
            print(f"✓ Removed {missing_counts.sum()} rows with missing values")
        
        # Check label distribution
        print(f"\nLabel distribution:\n{self.df['label'].value_counts()}")
        
        # Check text length statistics
        self.df['text_length'] = self.df['text_'].str.len()
        print(f"\nText length stats:\n{self.df['text_length'].describe()}")
        
        return True
    
    def clean_text(self, text):
        """Clean individual review text."""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\s.!?,-]', '', text)
        
        return text
    
    def preprocess_text(self):
        """Apply text cleaning to all reviews."""
        print("\n=== TEXT PREPROCESSING ===")
        print("Cleaning review text...")
        self.df['text_clean'] = self.df['text_'].apply(self.clean_text)
        
        # Remove empty reviews
        before = len(self.df)
        self.df = self.df[self.df['text_clean'].str.len() > 5]
        removed = before - len(self.df)
        if removed > 0:
            print(f"✓ Removed {removed} reviews that were too short after cleaning")
        
        print(f"✓ Text cleaning complete")
        return self
    
    def encode_labels(self):
        """Convert label strings to binary (0=real, 1=fake)."""
        print("\n=== LABEL ENCODING ===")
        print(f"Unique labels: {self.df['label'].unique()}")
        
        self.df['label_encoded'] = (self.df['label'] == 'CG').astype(int)
        
        print(f"✓ Labels encoded:")
        print(f"  - Fake (1): {(self.df['label_encoded'] == 1).sum()} reviews")
        print(f"  - Real (0): {(self.df['label_encoded'] == 0).sum()} reviews")
        
        return self
    
    def remove_duplicates(self):
        """Remove duplicate reviews."""
        print("\n=== DUPLICATE REMOVAL ===")
        before = len(self.df)
        self.df = self.df.drop_duplicates(subset=['text_clean'], keep='first')
        removed = before - len(self.df)
        if removed > 0:
            print(f"✓ Removed {removed} duplicate reviews")
        else:
            print("✓ No duplicates found")
        
        return self
    
    def generate_statistics(self):
        """Generate exploratory statistics."""
        print("\n=== DATASET STATISTICS ===")
        
        print(f"\nTotal reviews: {len(self.df)}")
        print(f"Fake reviews: {(self.df['label_encoded'] == 1).sum()} ({(self.df['label_encoded'] == 1).sum()/len(self.df)*100:.1f}%)")
        print(f"Real reviews: {(self.df['label_encoded'] == 0).sum()} ({(self.df['label_encoded'] == 0).sum()/len(self.df)*100:.1f}%)")
        
        print(f"\nAverage review length:")
        print(f"  - Fake: {self.df[self.df['label_encoded']==1]['text_clean'].str.len().mean():.0f} chars")
        print(f"  - Real: {self.df[self.df['label_encoded']==0]['text_clean'].str.len().mean():.0f} chars")
        
        if 'rating' in self.df.columns:
            print(f"\nRating distribution (if available):")
            print(self.df['rating'].value_counts().sort_index())
        
        return self
    
    def save_processed_data(self):
        """Save cleaned data to new CSV."""
        print(f"\n=== SAVING PROCESSED DATA ===")
        
        # Keep only necessary columns for training
        output_df = self.df[['text_clean', 'label_encoded']].copy()
        output_df.columns = ['text_', 'label']
        
        output_df.to_csv(self.output_file, index=False)
        print(f"✓ Saved {len(output_df)} processed reviews to {self.output_file}")
        
        return self
    
    def run_pipeline(self):
        """Execute full preprocessing pipeline."""
        print("=" * 50)
        print("REVIEW DATA PREPROCESSING PIPELINE")
        print("=" * 50)
        
        try:
            self.load_data()
            self.check_data_quality()
            self.clean_text
            self.preprocess_text()
            self.encode_labels()
            self.remove_duplicates()
            self.generate_statistics()
            self.save_processed_data()
            
            print("\n" + "=" * 50)
            print("✓ PREPROCESSING COMPLETE!")
            print("=" * 50)
            print(f"\nNext step: Use '{self.output_file}' for training")
            print("Command: python scripts/train_reviewdetector.py")
            
        except Exception as e:
            print(f"\n✗ ERROR: {str(e)}")
            raise


if __name__ == "__main__":
    # Initialize and run preprocessing
    preprocessor = ReviewPreprocessor(
        input_file='fake_reviews_dataset.csv',
        output_file='processed_reviews.csv'
    )
    preprocessor.run_pipeline()
