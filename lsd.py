
import urllib.request
import urllib.error
import json

class Gemini:
    def __init__(self):
        self.api_key = "AQ.Ab8RN6LxeHRZ7JyGnzj3YqSuXLNf_STnPTlS85mEy4YiOG_rwA"
        self.model = "gemini-2.5-flash"

    def prompt(self, question):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"

        data = {
            "contents": [{"parts": [{"text": question}]}]
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode(),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key
            }
        )

        try:
            response = urllib.request.urlopen(req)
            result = json.loads(response.read().decode())
            return result["candidates"][0]["content"]["parts"][0]["text"]

        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

        except Exception as e:
            return str(e)
