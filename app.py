import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Dataset
# -----------------------------

courses = [
    {"Course":"Python Programming","Skills":"python programming coding beginner"},
    {"Course":"Machine Learning","Skills":"python machine learning ai"},
    {"Course":"Deep Learning","Skills":"python tensorflow neural network ai"},
    {"Course":"Data Science","Skills":"python pandas numpy statistics"},
    {"Course":"Web Development","Skills":"html css javascript frontend"},
    {"Course":"Backend Development","Skills":"python flask django api backend"},
    {"Course":"Android Development","Skills":"java kotlin android mobile"},
    {"Course":"Cyber Security","Skills":"network security hacking linux"},
    {"Course":"Cloud Computing","Skills":"aws azure cloud devops"},
    {"Course":"Artificial Intelligence","Skills":"ai machine learning python"},
    {"Course":"C++ Programming","Skills":"cpp c++ object oriented programming"},
    {"Course":"Java Programming","Skills":"java oop programming"},
    {"Course":"SQL Database","Skills":"sql mysql database"},
    {"Course":"Data Analytics","Skills":"excel tableau power bi python"},
    {"Course":"Computer Vision","Skills":"opencv image processing ai"},
    {"Course":"Natural Language Processing","Skills":"nlp chatbot text python"},
    {"Course":"Git & GitHub","Skills":"git github version control"},
    {"Course":"Linux","Skills":"linux shell bash terminal"},
    {"Course":"DevOps","Skills":"docker kubernetes ci cd"},
    {"Course":"Power BI","Skills":"dashboard analytics visualization"}
]

df = pd.DataFrame(courses)

print("="*50)
print("      AI COURSE RECOMMENDATION SYSTEM")
print("="*50)

interest = input("\nEnter your interests : ").lower()
# -----------------------------------
# TF-IDF Vectorization
# -----------------------------------

vectorizer = TfidfVectorizer()

course_vectors = vectorizer.fit_transform(df["Skills"])

user_vector = vectorizer.transform([interest])

# -----------------------------------
# Calculate Similarity
# -----------------------------------

similarity = cosine_similarity(user_vector, course_vectors)

scores = similarity.flatten()

df["Score"] = scores

recommendations = df.sort_values(by="Score", ascending=False)

print("\nTop 5 Recommended Courses\n")

for i in range(5):
    print(f"{i+1}. {recommendations.iloc[i]['Course']}")
    print(f"   Match Score : {recommendations.iloc[i]['Score']:.2f}")
    print()