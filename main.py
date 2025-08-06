import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import tkinter as tk
from tkinter import ttk

# Load the Sentiment140 dataset
# This file should be in the same folder as this script
df = pd.read_csv('training.1600000.processed.noemoticon.csv', encoding='latin-1', header=None)

# We're only interested in the sentiment label and the tweet text
df = df[[0, 5]]
df.columns = ['polarity', 'text']
print("Sample data:")
print(df.head())

# We’ll only keep tweets labeled as positive (4) or negative (0)
df = df[df.polarity != 2]
df['polarity'] = df['polarity'].map({0: 0, 4: 1})
print("\nLabel distribution:")
print(df['polarity'].value_counts())

# A simple function to clean the tweet text
def clean_text(text):
    return text.lower()

# Apply the cleaning function
df['clean_text'] = df['text'].apply(clean_text)

# Show a few examples of raw and cleaned text
print("\nOriginal and Cleaned Text:")
print(df[['text', 'clean_text']].head())

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['polarity'], test_size=0.2, random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Convert the text into TF-IDF features
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f"TF-IDF shape (train): {X_train_tfidf.shape}")
print(f"TF-IDF shape (test): {X_test_tfidf.shape}")

# Train and evaluate Bernoulli Naive Bayes
bnb = BernoulliNB()
bnb.fit(X_train_tfidf, y_train)
bnb_pred = bnb.predict(X_test_tfidf)
print("\nBernoulli Naive Bayes Accuracy:", accuracy_score(y_test, bnb_pred))

# Train and evaluate a Linear Support Vector Machine
svm = LinearSVC(max_iter=1000)
svm.fit(X_train_tfidf, y_train)
svm_pred = svm.predict(X_test_tfidf)
print("SVM Accuracy:", accuracy_score(y_test, svm_pred))

# Train and evaluate Logistic Regression
logreg = LogisticRegression(max_iter=100)
logreg.fit(X_train_tfidf, y_train)
logreg_pred = logreg.predict(X_test_tfidf)
print("Logistic Regression Accuracy:", accuracy_score(y_test, logreg_pred))

# Print detailed classification metrics for each model
print("\nBernoulliNB Classification Report:")
print(classification_report(y_test, bnb_pred))

print("SVM Classification Report:")
print(classification_report(y_test, svm_pred))

print("Logistic Regression Classification Report:")
print(classification_report(y_test, logreg_pred))

# Test the models on some custom sample tweets
sample_tweets = ["I love this!", "I hate that!", "It was okay, not great."]
sample_vec = vectorizer.transform(sample_tweets)

print("\nPredictions on sample tweets:")
print("Tweet List:", sample_tweets)
print("BernoulliNB Predictions:", bnb.predict(sample_vec))
print("SVM Predictions:", svm.predict(sample_vec))
print("Logistic Regression Predictions:", logreg.predict(sample_vec))


# --- New GUI Code Starts Here ---
def predict_sentiment_gui():
    """Predicts the sentiment of the text from the GUI entry box."""
    user_tweet = tweet_entry.get()
    if user_tweet:
        # Clean and vectorize the user's input
        cleaned_input = clean_text(user_tweet)
        input_vec = vectorizer.transform([cleaned_input])

        # Make predictions
        bnb_pred = bnb.predict(input_vec)
        svm_pred = svm.predict(input_vec)
        logreg_pred = logreg.predict(input_vec)

        # Convert prediction to readable text
        def sentiment_label(prediction):
            return "Positive" if prediction == 1 else "Negative"

        bnb_result.set(f"Bernoulli Naive Bayes: {sentiment_label(bnb_pred[0])}")
        svm_result.set(f"Linear SVM: {sentiment_label(svm_pred[0])}")
        logreg_result.set(f"Logistic Regression: {sentiment_label(logreg_pred[0])}")
    else:
        bnb_result.set("Please enter a tweet.")
        svm_result.set("")
        logreg_result.set("")

# Setup the main application window
root = tk.Tk()
root.title("Interactive Sentiment Analyzer")
root.geometry("600x300")
style = ttk.Style(root)
style.theme_use('clam')

# Create and place widgets
ttk.Label(root, text="Enter your tweet below:").pack(pady=(10, 5))
tweet_entry = ttk.Entry(root, width=80)
tweet_entry.pack(pady=5, padx=10)

predict_button = ttk.Button(root, text="Predict Sentiment", command=predict_sentiment_gui)
predict_button.pack(pady=10)

# Result labels
bnb_result = tk.StringVar()
svm_result = tk.StringVar()
logreg_result = tk.StringVar()

ttk.Label(root, textvariable=bnb_result, font=('Helvetica', 12, 'bold')).pack(pady=2)
ttk.Label(root, textvariable=svm_result, font=('Helvetica', 12, 'bold')).pack(pady=2)
ttk.Label(root, textvariable=logreg_result, font=('Helvetica', 12, 'bold')).pack(pady=2)

# Run the application
root.mainloop()