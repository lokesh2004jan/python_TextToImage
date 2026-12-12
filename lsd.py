import os
import urllib.request
import json


class Gemini:

    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.model = "gemini-3.5-flash-lite"

        if not self.api_key:
            raise ValueError("Gemini API key not configured")

    def prompt(self, question):

        url = (
            f"https://generativelanguage.googleapis.com/"
            f"v1beta/models/{self.model}:generateContent"
        )

        data = {
            "contents": [
                {"parts": [{"text": question}]}
            ]
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode(),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key
            }
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode())

        return result["candidates"][0]["content"]["parts"][0]["text"]






# import urllib.request
# import urllib.error
# import json


# class Gemini:

#     def __init__(self):
#         # Put your NEW Gemini API key here
#         self.api_key = "AQ.Ab8RN6Lh4jzpf6OKNR8ZTLQwxd1UKYIY-fDZKjHd1JZJaBcF2Q"
#         self.model = "gemini-3.5-flash-lite"

#     def prompt(self, question):

#         if not isinstance(question, str) or not question.strip():
#             return "Error: Please enter a valid question."

#         url = (
#             f"https://generativelanguage.googleapis.com/"
#             f"v1beta/models/{self.model}:generateContent"
#         )

#         data = {
#             "contents": [
#                 {
#                     "parts": [{"text": question}]
#                 }
#             ]
#         }

#         req = urllib.request.Request(
#             url,
#             data=json.dumps(data).encode("utf-8"),
#             headers={
#                 "Content-Type": "application/json",
#                 "x-goog-api-key": self.api_key
#             }
#         )

#         try:
#             with urllib.request.urlopen(req, timeout=30) as response:
#                 result = json.loads(response.read().decode("utf-8"))

#             return result["candidates"][0]["content"]["parts"][0]["text"]

#         except urllib.error.HTTPError as e:
#             error = e.read().decode("utf-8")
#             return f"API Error {e.code}: {error}"

#         except Exception as e:
#             return f"Error: {e}"
