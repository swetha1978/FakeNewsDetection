# Fake News Detection Project

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os

import nltk
nltk.download('stopwords')


plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (10, 6)

print("=" * 60)
print("FAKE NEWS DETECTION SYSTEM")
print("=" * 60)


print("Checking for dataset files...")
current_files = [f for f in os.listdir('.') if f.endswith('.csv')]
print(f"CSV files in current directory: {current_files}")


dataset_locations = [
    '.',  
    'C:/Users/Public/Downloads/',
    'C:/Users/Public/Documents/',
    'C:/Downloads/'
]


true_csv_path = None
fake_csv_path = None

for location in dataset_locations:
    try:
        if os.path.exists(os.path.join(location, 'True.csv')):
            true_csv_path = os.path.join(location, 'True.csv')
        if os.path.exists(os.path.join(location, 'Fake.csv')):
            fake_csv_path = os.path.join(location, 'Fake.csv')
    except:
        continue

if true_csv_path and fake_csv_path:
    print(f"Found True.csv at: {true_csv_path}")
    print(f"Found Fake.csv at: {fake_csv_path}")
    
    
    real_news = pd.read_csv(true_csv_path)
    fake_news = pd.read_csv(fake_csv_path)
    
    print("✅ Dataset loaded successfully!")
    print(f"True.csv shape: {real_news.shape}")
    print(f"Fake.csv shape: {fake_news.shape}")
    
  
    real_news['label'] = 'REAL'
    fake_news['label'] = 'FAKE'
    
   
    df = pd.concat([real_news, fake_news], ignore_index=True)
    
    
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"📊 Total articles: {len(df)}")
    print(f"   Real news: {len(real_news)}")
    print(f"   Fake news: {len(fake_news)}")
    
else:
    print("❌ Could not find True.csv and Fake.csv files.")
    print("Please download the dataset from:")
    print("https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
    print("\nExtract the ZIP file and place True.csv and Fake.csv in:")
    print("1. The same folder as this Jupyter notebook, OR")
    print("2. Your Downloads folder")
    print("\nFor now, let's create sample data to demonstrate the code...")
    
    sample_data = {
        'title': [
            "Scientists confirm climate change is real",
            "Aliens have landed in New York",
            "New vaccine proven effective",
            "Government adding mind control drugs to water",
            "Economic growth continues",
            "Celebrity spotted with alien baby",
            "Breakthrough in renewable energy technology",
            "Moon landing was faked by NASA",
            "Global pandemic response saves millions",
            "5G towers causing coronavirus spread"
        ],
        'text': [
            "Scientists from leading universities worldwide have confirmed that climate change is real and primarily caused by human activities.",
            "Reports indicate that aliens have landed in New York and are currently living among humans in disguise.",
            "Clinical trials show that the new vaccine is 95% effective in preventing the disease with minimal side effects.",
            "Secret documents reveal that government agencies are adding mind control substances to public water supplies.",
            "Despite global challenges, the economy continues to show growth with unemployment rates dropping.",
            "Eyewitnesses claim to have seen a famous celebrity with a three-headed alien baby in Los Angeles.",
            "Engineering journals publish breakthrough research on solar panel efficiency that could revolutionize renewable energy.",
            "Conspiracy theories claim the Apollo moon landing was staged in a television studio despite overwhelming evidence.",
            "World Health Organization reports confirm that coordinated global responses to the pandemic prevented millions of deaths.",
            "False claims circulate online that 5G cellular technology transmits radiation that causes coronavirus infections."
        ],
        'label': ['REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE']
    }
    df = pd.DataFrame(sample_data)
    print("Using sample dataset for demonstration. For better results, use the real dataset.")


print("\n" + "=" * 60)
print("DATA EXPLORATION")
print("=" * 60)

print(f"Dataset Shape: {df.shape}")
print("\nDataset Columns:")
print(df.columns.tolist())


print("\nLabel Distribution:")
label_counts = df['label'].value_counts()
print(label_counts)

plt.figure(figsize=(8, 6))
bars = plt.bar(label_counts.index, label_counts.values, color=['green', 'red'])
plt.title('Distribution of News Labels')
plt.xlabel('Label')
plt.ylabel('Count')
for bar, count in zip(bars, label_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
             str(count), ha='center', va='bottom')
plt.savefig('label_distribution.png', bbox_inches='tight')
plt.show()


print("\nMissing Values:")
print(df.isnull().sum())


print("\n" + "=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)


initial_size = len(df)
df.dropna(inplace=True)
print(f"Dropped {initial_size - len(df)} rows with missing values")
print(f"Dataset shape after dropping missing values: {df.shape}")


if 'text' in df.columns:
    text_column = 'text'
elif 'content' in df.columns:
    text_column = 'content'
elif 'article' in df.columns:
    text_column = 'article'
else:
    text_column = df.columns[0]  
    print(f"Using column '{text_column}' for text analysis")

print(f"Using column '{text_column}' for text analysis")


def preprocess_text(text):
    """
    Preprocess text by:
    1. Converting to lowercase
    2. Removing special characters and digits
    3. Removing stopwords
    4. Stemming
    """
    if pd.isna(text):
        return ""
    
   
    text = str(text).lower()
    
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
   
    words = text.split()
    
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words and len(word) > 2]
    
   
    stemmer = PorterStemmer()
    words = [stemmer.stem(word) for word in words]
    
    return ' '.join(words)

print("Preprocessing text data...")
df['cleaned_text'] = df[text_column].apply(preprocess_text)


initial_size = len(df)
df = df[df['cleaned_text'].str.len() > 10]
print(f"Removed {initial_size - len(df)} rows with empty text after preprocessing")
print(f"Final dataset size: {len(df)} articles")


print("\n" + "=" * 60)
print("DATA VISUALIZATION")
print("=" * 60)

df['text_length'] = df['cleaned_text'].apply(lambda x: len(x.split()))
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.histplot(data=df, x='text_length', hue='label', bins=20, alpha=0.6, kde=True)
plt.title('Text Length Distribution by Label')
plt.xlabel('Number of Words')

plt.subplot(1, 2, 2)
sns.boxplot(data=df, x='label', y='text_length')
plt.title('Text Length by Label')
plt.xlabel('Label')
plt.ylabel('Number of Words')

plt.tight_layout()
plt.savefig('text_analysis.png', bbox_inches='tight')
plt.show()


print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)


X = df['cleaned_text']
y = df['label']

print(f"Total samples for training: {len(X)}")


print("Converting text to features using TF-IDF...")
vectorizer = TfidfVectorizer(max_features=2000, stop_words='english')
X_vectorized = vectorizer.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")


print("\nTraining Logistic Regression model...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)


y_pred_lr = lr_model.predict(X_test)


lr_accuracy = accuracy_score(y_test, y_pred_lr)
print(f"Logistic Regression Accuracy: {lr_accuracy:.4f}")


print("\nLogistic Regression Classification Report:")
print(classification_report(y_test, y_pred_lr))


plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['FAKE', 'REAL'], yticklabels=['FAKE', 'REAL'])
plt.title('Confusion Matrix - Logistic Regression')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.png', bbox_inches='tight')
plt.show()

print("Training Random Forest model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)


y_pred_rf = rf_model.predict(X_test)


rf_accuracy = accuracy_score(y_test, y_pred_rf)
print(f"Random Forest Accuracy: {rf_accuracy:.4f}")


models = ['Logistic Regression', 'Random Forest']
accuracies = [lr_accuracy, rf_accuracy]

plt.figure(figsize=(8, 6))
bars = plt.bar(models, accuracies, color=['blue', 'orange'])
plt.title('Model Comparison')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{acc:.4f}', ha='center', va='bottom')
plt.savefig('model_comparison.png', bbox_inches='tight')
plt.show()


def predict_news(text):
    """
    Predict whether a news article is real or fake
    """
   
    cleaned_text = preprocess_text(text)
   
    text_vectorized = vectorizer.transform([cleaned_text])
    

    prediction = lr_model.predict(text_vectorized)
    probability = lr_model.predict_proba(text_vectorized)
    
    return prediction[0], probability[0], cleaned_text


print("\n" + "=" * 60)
print("EXAMPLE PREDICTIONS")
print("=" * 60)

test_samples = [
  
    "Scientists at NASA have confirmed the discovery of a new exoplanet that could potentially support life based on data from the Kepler telescope.",
    "The Federal Reserve announced a quarter-point interest rate hike today in response to ongoing inflation concerns in the US economy.",
    "Clinical trials for the new cancer treatment show promising results with a 75% success rate in phase 3 testing according to medical journal publications.",

    "The government is secretly implanting microchips in COVID vaccines to track citizens movements according to anonymous sources.",
    "Celebrities are participating in underground satanic rituals that involve child sacrifice according to leaked documents.",
    "5G towers are causing coronavirus outbreaks through radiation emissions that weaken immune systems according to health experts."
]

print("Testing the model with sample news headlines:\n")

for i, sample in enumerate(test_samples, 1):
    prediction, probability, cleaned_text = predict_news(sample)
    
    print(f"Sample {i}:")
    print(f"Original: {sample[:100]}...")
    print(f"Prediction: {prediction}")
    print(f"Confidence: FAKE {probability[0]:.3f} | REAL {probability[1]:.3f}")
    

    if prediction == 'REAL' and probability[1] > 0.7:
        print("✓ Likely REAL news (high confidence)")
    elif prediction == 'FAKE' and probability[0] > 0.7:
        print("✗ Likely FAKE news (high confidence)")
    elif probability[0] > 0.6 or probability[1] > 0.6:
        print("~ Probably " + prediction + " news (moderate confidence)")
    else:
        print("~ Uncertain prediction (low confidence)")
    print("-" * 80)


print("\n" + "=" * 60)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 60)


feature_names = vectorizer.get_feature_names_out()
coefficients = lr_model.coef_[0]


feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': coefficients
}).sort_values('importance', ascending=False)


print("Top 10 words indicating REAL news:")
for i, row in feature_importance.head(10).iterrows():
    print(f"  {row['feature']}: {row['importance']:.4f}")

print("\nTop 10 words indicating FAKE news:")
for i, row in feature_importance.tail(10).iterrows():
    print(f"  {row['feature']}: {row['importance']:.4f}")


print("\n" + "=" * 60)
print("PROJECT SUMMARY")
print("=" * 60)
print(f"Dataset: {len(df)} news articles")
print(f"Best Model: Logistic Regression ({lr_accuracy:.4f} accuracy)")
print(f"Models Tested: {len(models)}")
print(f"Features Extracted: {len(feature_names)} words")
print("\nVisualizations saved:")
print("- label_distribution.png")
print("- text_analysis.png")
print("- confusion_matrix.png")
print("- model_comparison.png")

print("\n" + "=" * 60)
print("FAKE NEWS DETECTION PROJECT COMPLETED!")
print("=" * 60)