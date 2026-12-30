import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Training data
training_data = [
    ("hello", "greeting"),
    ("hi", "greeting"),
    ("hey", "greeting"),
    ("good morning", "greeting"),
    ("how are you", "greeting"),

    ("what is your name", "name"),
    ("who are you", "name"),
    ("tell me your name", "name"),

    ("what is AI", "ai"),
    ("explain artificial intelligence", "ai"),
    ("define AI", "ai"),

    ("help me study", "study"),
    ("I want to learn", "study"),
    ("help with my studies", "study"),

    ("what is python", "python"),
    ("help me with programming", "python"),
    ("tell me about coding", "python"),

    ("thank you", "thanks"),
    ("thanks", "thanks"),
    ("thank you so much", "thanks"),

    ("bye", "goodbye"),
    ("goodbye", "goodbye"),
    ("see you later", "goodbye")
]

responses = {
    "greeting": [
        "Hello! How can I help you?",
        "Hi! Nice to meet you.",
        "Hey! How are you?"
    ],
    "name": [
        "I am an AI Chatbot developed using Python.",
        "My name is AI Chatbot."
    ],
    "ai": [
        "AI stands for Artificial Intelligence. It helps machines perform intelligent tasks.",
        "Artificial Intelligence enables computers to learn and solve problems."
    ],
    "study": [
        "Keep learning! Practice makes you better.",
        "I can help you with basic study questions."
    ],
    "python": [
        "Python is a popular programming language.",
        "Python is used in AI, Machine Learning and web development."
    ],
    "thanks": [
        "You're welcome!",
        "Happy to help!"
    ],
    "goodbye": [
        "Goodbye! Have a nice day!",
        "See you again!"
    ]
}

# Prepare training data
questions = [item[0] for item in training_data]
labels = [item[1] for item in training_data]

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)

# Train Machine Learning model
model = LogisticRegression()
model.fit(X, labels)

# Chatbot response function
def chatbot_response(user_message):

    message = vectorizer.transform([user_message])

    probabilities = model.predict_proba(message)[0]

    best_index = probabilities.argmax()
    confidence = probabilities[best_index]

    if confidence < 0.15:
        return "Sorry, I don't understand that. Please try another question."

    intent = model.classes_[best_index]

    return random.choice(responses[intent])


# Start chatbot
print("================================")
print("       WELCOME TO AI CHATBOT")
print("================================")
print("Type 'exit' to stop chatting.")

while True:

    user_input = input("\nYou: ").strip()

    if user_input.lower() == "exit":
        print("Bot: Goodbye! Have a nice day!")
        break

    if not user_input:
        print("Bot: Please enter a message.")
        continue

    answer = chatbot_response(user_input)

    print("Bot:", answer)
