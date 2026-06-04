import pandas as pd
from sklearn.model_selection import train_test_split 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report


# load data 
print("1. Loading the Nepali Emotion Dataset...")
df = pd.read_csv("data.csv")


X = df["Sentence"]
y = df["Emotion"]
# print(X)
# print(y)

#split data into testing and training 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# building and tetsing ai pipeline 
model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2,4)), MultinomialNB())


# training
model.fit(X_train, y_train)

# testing
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, zero_division=0))


custom_sentences = [
    "aaja dherai ramyalo vayo yar",          
    "kasto jhoor kura garya tait",           
    "mero exam bigriyo k garne aaba",        
    "ma bholi bhetxu la",                   
    "nabol kukur"                          
]

predictions = model.predict(custom_sentences)

for sentence, emotion in zip(custom_sentences, predictions):
    print(f"Sentence: '{sentence}'")
    print(f"Predicted Emotion: -> **{emotion}**\n")