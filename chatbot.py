import json
import pickle
import random


class Chatbot:
    def __init__(self):
        # Load model & vectorizer hasil training
        self.model = pickle.load(open("model.pkl", "rb"))
        self.vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

        # Load dataset intent (150+ pola)
        with open("intents.json", "r", encoding="utf-8") as f:
            self.intents = json.load(f)["intents"]

    def predict_intent(self, message):
        """
        Melakukan prediksi intent menggunakan model ML
        """
        message = message.lower()
        vector = self.vectorizer.transform([message])
        intent = self.model.predict(vector)[0]
        return intent

    def get_response(self, message):
        """
        Mengambil response berdasarkan intent hasil prediksi
        """
        intent = self.predict_intent(message)

        for item in self.intents:
            if item["tag"] == intent:
                return random.choice(item["responses"])

        # fallback (jarang terjadi)
        return "Maaf, aku belum bisa memahami pesanmu. Coba gunakan kalimat lain."


# ===============================
# TEST MANUAL (OPTIONAL)
# ===============================
if __name__ == "__main__":
    bot = Chatbot()
    print("Chatbot siap! (ketik 'exit' untuk keluar)\n")

    while True:
        user_input = input("Kamu : ")
        if user_input.lower() == "exit":
            break
        print("Bot  :", bot.get_response(user_input))
