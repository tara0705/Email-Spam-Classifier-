import joblib
import os
import re
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")
model = joblib.load(os.path.join(MODEL_DIR, "spam_model.pkl"))
vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z]', ' ', text)
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

def predict_with_confidence(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    prob = model.predict_proba(vec)[0][1]
    label = "Spam" if prob > 0.5 else "Ham"
    return label, prob

def get_top_spam_words(n=7):
    feature_names = vectorizer.get_feature_names_out()
    spam_log_probs = model.feature_log_prob_[1]
    top_indices = np.argsort(spam_log_probs)[-n:]
    return [feature_names[i] for i in top_indices]

def highlight_words(text, keywords):
    highlighted = text
    for word in keywords:
        pattern = re.compile(rf'\b{word}\b', re.IGNORECASE)
        highlighted = pattern.sub(f"[{word.upper()}]", highlighted)
    return highlighted

SPAM_PATTERNS = {
    "Phishing": [
        r'bank', r'account', r'verify', r'password',
        r'login', r'credit card', r'otp'
    ],
    "Scam": [
        r'won', r'lottery', r'prize', r'reward', r'claim'
    ],
    "Promotional": [
        r'discount', r'sale', r'offer', r'free', r'promo'
    ],
    "Malware": [
        r'download', r'attachment', r'install', r'exe', r'zip'
    ]
}

def detect_spam_type(text):
    text = text.lower()
    scores = {}

    for category, patterns in SPAM_PATTERNS.items():
        scores[category] = sum(bool(re.search(p, text)) for p in patterns)

    detected = max(scores, key=scores.get)
    return detected if scores[detected] > 0 else "Unknown"

def contains_url(text):
    return bool(re.search(r'http[s]?://|www\.', text.lower()))

def contains_urgency(text):
    urgency_words = ['urgent', 'immediately', 'act now', 'limited', 'asap']
    return any(word in text.lower() for word in urgency_words)

def assess_risk(text, spam_type, confidence):
    risk_score = 0
    reasons = []

    if contains_url(text):
        risk_score += 2
        reasons.append("Suspicious URL detected")

    if contains_urgency(text):
        risk_score += 1
        reasons.append("Urgency language used")

    if spam_type in ["Phishing", "Malware"]:
        risk_score += 2
        reasons.append(f"{spam_type} content")

    if confidence > 0.85:
        risk_score += 1
        reasons.append("High model confidence")

    if risk_score >= 4:
        return "High", reasons
    elif risk_score >= 2:
        return "Medium", reasons
    else:
        return "Low", reasons

def full_email_analysis(text):
    label, confidence = predict_with_confidence(text)

    if label == "Ham":
        return {
            "Prediction": "Ham",
            "Confidence (%)": round(confidence * 100, 2),
            "Spam Type": "None",
            "Risk Level": "None",
            "Reason": ["Legitimate email"]
        }

    spam_type = detect_spam_type(text)
    risk, reasons = assess_risk(text, spam_type, confidence)
    top_words = get_top_spam_words()
    highlighted = highlight_words(text, top_words)

    return {
        "Prediction": "Spam",
        "Confidence (%)": round(confidence * 100, 2),
        "Spam Type": spam_type,
        "Risk Level": risk,
        "Top Indicators": top_words,
        "Highlighted Text": highlighted,
        "Reason": reasons
    }

if __name__ == "__main__":
    email = """
    Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat...
    """

    result = full_email_analysis(email)

    for k, v in result.items():
        print(f"\n{k}:\n{v}")
