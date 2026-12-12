
import urllib.request
import json

class Gemini:
    def __init__(self, api_key):
        self.api_key = "AQ.Ab8RN6LEXC9thKMEbamjJbCBKW5EhsGM4730bGscukQrBo7HkA"
        self.model = "gemini-2.5-flash"

    def prompt(self, question):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/"
            f"models/{self.model}:generateContent"
        )

        data = {
            "contents": [
                {
                    "parts": [{"text": question}]
                }
            ]
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key
            },
            method="POST"
        )

        try:
            response = urllib.request.urlopen(req)
            result = json.loads(response.read().decode("utf-8"))

            return result["candidates"][0]["content"]["parts"][0]["text"]

        except Exception as e:
            return str(e)
