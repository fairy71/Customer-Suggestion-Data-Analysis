customer_suggestion_analysis/
│
├── customer_suggestions.csv
├── customer_suggestion_analysis.py
└── README.txt

CustomerID,Age,Gender,Suggestion
1,25,Male,The app is very easy to use and fast
2,32,Female,Customer support should be improved
3,29,Male,Great service but delivery is slow
4,41,Female,I love the user interface
5,36,Male,Payment process is confusing
6,23,Female,Excellent experience overall
7,45,Male,Too many ads in the app
8,34,Female,App crashes sometimes


# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob

# Load Dataset
df = pd.read_csv("customer_suggestions.csv")

print("First 5 Rows:")
print(df.head())

# ---------------------------
# Data Cleaning
# ---------------------------
df.dropna(inplace=True)
df['Suggestion'] = df['Suggestion'].str.lower()

# ---------------------------
# Sentiment Analysis Function
# ---------------------------
def get_sentiment(text):
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity
    
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Apply Sentiment Analysis
df['Sentiment'] = df['Suggestion'].apply(get_sentiment)

print("\nSentiment Distribution:")
print(df['Sentiment'].value_counts())

# ---------------------------
# Visualization
# ---------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Sentiment', data=df, palette='coolwarm')
plt.title("Customer Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# ---------------------------
# Gender-wise Sentiment
# ---------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Gender', hue='Sentiment', data=df)
plt.title("Gender-wise Sentiment Distribution")
plt.show()

# ---------------------------
# Age Distribution
# ---------------------------
plt.figure(figsize=(6,4))
sns.histplot(df['Age'], bins=10, kde=True)
plt.title("Customer Age Distribution")
plt.show()

# ---------------------------
# Insights
# ---------------------------
positive = df[df['Sentiment'] == 'Positive'].shape[0]
negative = df[df['Sentiment'] == 'Negative'].shape[0]

print("\nInsights:")
print("Positive Suggestions:", positive)
print("Negative Suggestions:", negative)

if positive > negative:
    print("Overall customer feedback is positive.")
else:
    print("Customer experience needs improvement.")
