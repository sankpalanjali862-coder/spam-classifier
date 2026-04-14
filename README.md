# Spam Email Classifier 🚫📧

A machine learning project that classifies emails as spam or not spam using Python and Naive Bayes algorithm.

## Accuracy
Achieved **99.19% accuracy** on the test dataset of 1115 emails.

## Tech Stack
- Python 3.11
- Pandas
- Scikit-learn
- Naive Bayes (MultinomialNB)
- CountVectorizer (Bag of Words)

## How it works
1. Loads 5572 real SMS/email messages from a public dataset
2. Converts text into numerical features using CountVectorizer
3. Trains a Multinomial Naive Bayes model
4. User can type any email and get instant spam prediction

## How to run
Clone the repo:
git clone https://github.com/sankpalanjali862-coder/spam-classifier.git
cd spam-classifier

Install dependencies:
pip install pandas scikit-learn

Run the classifier:
python spam.py

## Sample output
Enter email: You have won 1000 dollars click here
Result: SPAM

Enter email: Can we meet at 5pm today?
Result: NOT SPAM

Enter email: FREE FREE FREE claim your prize now!!!
Result: SPAM

## Dataset
SMS Spam Collection Dataset — 5572 labeled messages
Source: UCI Machine Learning Repository

## Author
Anjali Sankpal | TY Engineering Student
GitHub: https://github.com/sankpalanjali862-coder