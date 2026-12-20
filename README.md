# Amazon Product Review Sentiment Analysis

## Project Overview
This project uses Machine Learning and Natural Language Processing (NLP) to classify Amazon product reviews into Positive and Negative sentiments.

## Objectives
- Analyze customer product reviews.
- Identify positive and negative opinions.
- Train a machine learning sentiment classification model.
- Evaluate model performance using standard metrics.
- Predict sentiment for new customer reviews.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Google Colab
- Visual Studio Code

## Dataset
- Source: Amazon Review Polarity Dataset (Hugging Face).
- Training reviews: 20,000
- Testing reviews: 5,000
- Sentiment classes: Positive and Negative.

## Model Performance
- Accuracy: 87.14%
- Weighted F1-score: 0.87
- Algorithm: Logistic Regression
- Feature extraction: TF-IDF with unigrams and bigrams.

## Project Structure
```text
Amazon_Product_Review_Sentiment_Analysis/
│
├── main.py
├── requirements.txt
├── README.md
├── improved_sentiment_model.joblib
├── amazon_train_reviews.csv
├── amazon_test_reviews.csv
└── Amazon_Product_Review_Sentiment_Analysis.ipynb
```

## How to Run
1. Install Python.
2. Install dependencies:
   `pip install -r requirements.txt`
3. Run the project:
   `python main.py`

## Sample Predictions
- "Amazing product with excellent quality." → Positive
- "Worst purchase. Completely waste of money." → Negative
- "Good performance and fast delivery." → Positive

## Conclusion
The project successfully classifies Amazon product reviews into positive and negative sentiments, achieving approximately 87% accuracy on the test dataset.