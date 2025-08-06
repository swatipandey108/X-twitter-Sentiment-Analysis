X-Twitter Sentiment Analysis 


This project is a machine learning-based sentiment analyzer that classifies tweets as either positive or negative. It uses a robust pipeline for data processing, model training, and provides an interactive GUI for real-time predictions.

Features ✨
Data Processing: Cleans and prepares a dataset of over 1.6 million tweets using pandas.

Feature Extraction: Converts raw text into numerical features using TF-IDF (Term Frequency-Inverse Document Frequency).

Multiple Models: Trains and evaluates three different classifiers from scikit-learn:

Bernoulli Naive Bayes

Linear Support Vector Machine (LinearSVC)

Logistic Regression

Interactive GUI: A simple, aesthetic user interface built with tkinter allows for real-time sentiment analysis of any tweet you enter.

Technologies Used 💻
Python

scikit-learn: For machine learning models.

pandas: For data manipulation.

tkinter: For the graphical user interface.

Git LFS: To manage the large dataset file.

Getting Started 🚀
Prerequisites
Python 3.x

Git and Git LFS installed on your system.

Installation
Clone the repository to your local machine.

Bash

git clone https://github.com/swatipandey108/X-twitter-Sentiment-Analysis.git
Navigate to the project directory.

Bash

cd X-twitter-Sentiment-Analysis
Install the required Python libraries.

Bash

pip install -r requirements.txt
Note: A requirements.txt file is not in the provided output, so you'll need to create one with pip freeze > requirements.txt after installing the libraries.

Data
The dataset training.1600000.processed.noemoticon.csv is over 100MB and is managed by Git LFS. It will be automatically downloaded when you clone the repository.

Execution
Run the main script from your terminal.

Bash

python main.py
The terminal will first display the model training and evaluation reports. After the training is complete, the interactive GUI window will appear.

Usage ⌨️
Once the GUI window is open:

Type or paste a tweet into the text box.

Click the "Predict Sentiment" button.

The results from all three models will be displayed instantly, classifying the tweet as "Positive" or "Negative".

Model Performance 📊
The models were trained on 1.28 million tweets and evaluated on a test set of 320,000 tweets. The final accuracy scores were:

Bernoulli Naive Bayes: ~77% Accuracy

Linear SVC: ~80% Accuracy

Logistic Regression: ~80% Accuracy

Author 👩‍💻
Swati Pandey - GitHub Profile
