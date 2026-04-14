import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Load dataset from URL
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])

# Step 2: See what the data looks like
print("Dataset shape:", df.shape)
print(df.head())

# Step 3: Convert labels to numbers (spam=1, ham=0)
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# Step 4: Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label_num'], test_size=0.2, random_state=42
)

# Step 5: Convert text to numbers
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 6: Train the model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Step 7: Test the model
y_pred = model.predict(X_test_vec)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))

# Step 8: Try your own email!
def predict_email(email_text):
    vec = vectorizer.transform([email_text])
    result = model.predict(vec)[0]
    return "SPAM" if result == 1 else "NOT SPAM"

# Test it
# Interactive mode
print("\n--- Spam Classifier Ready ---")
print("Type an email message and press Enter to check it.")
print("Type 'quit' to exit.\n")

while True:
    user_input = input("Enter email: ")
    if user_input.lower() == 'quit':
        print("Bye!")
        break
    print("Result:", predict_email(user_input), "\n")