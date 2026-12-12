
from fastapi import FastAPI, Form
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
import requests
import os
import io
import time

app = FastAPI()

STABILITY_KEY = os.getenv("STABILITY_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = "gemini-3.5-flash-lite"


@app.get("/")
def health():
    return {"status": "API is running"}


# Existing image generation endpoint
@app.post("/generate-image")
async def generate_image(prompt: str = Form(...)):

    if not prompt.strip():
        return JSONResponse(
            {"error": "Prompt cannot be empty"},
            status_code=400
        )

    if not STABILITY_KEY:
        return JSONResponse(
            {"error": "Stability API key not configured"},
            status_code=500
        )

    url = "https://api.stability.ai/v2beta/stable-image/generate/sd3"

    headers = {
        "Authorization": f"Bearer {STABILITY_KEY}",
        "Accept": "image/*"
    }

    files = {
        "prompt": (None, prompt),
        "output_format": (None, "png"),
        "seed": (None, str(int(time.time()))),
        "steps": (None, "40"),
        "cfg_scale": (None, "7.5")
    }

    response = requests.post(
        url,
        headers=headers,
        files=files,
        timeout=60
    )

    if response.status_code != 200:
        return JSONResponse(
            {"error": response.text},
            status_code=response.status_code
        )

    return StreamingResponse(
        io.BytesIO(response.content),
        media_type="image/png"
    )


# Gemini request model
class GeminiRequest(BaseModel):
    question: str


# New Gemini endpoint
@app.post("/gemini")
async def gemini_chat(request: GeminiRequest):

    if not request.question.strip():
        return JSONResponse(
            {"error": "Question cannot be empty"},
            status_code=400
        )

    if not GEMINI_API_KEY:
        return JSONResponse(
            {"error": "Gemini API key not configured"},
            status_code=500
        )

    url = (
        f"https://generativelanguage.googleapis.com/"
        f"v1beta/models/{GEMINI_MODEL}:generateContent"
    )

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY
    }

    data = {
        "contents": [
            {
                "parts": [
                    {"text": request.question}
                ]
            }
        ]
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=data,
            timeout=60
        )

        if response.status_code != 200:
            return JSONResponse(
                {"error": response.text},
                status_code=response.status_code
            )

        result = response.json()

        answer = result["candidates"][0]["content"]["parts"][0]["text"]

        return {"answer": answer}

    except requests.RequestException:
        return JSONResponse(
            {"error": "Gemini service unavailable"},
            status_code=502
        )



# from fastapi import FastAPI, Form
# from fastapi.responses import StreamingResponse, JSONResponse
# import requests
# import os
# import io
# import time

# app = FastAPI()

# STABILITY_KEY = os.getenv("STABILITY_KEY")

# @app.get("/")
# def health():
#     return {"status": "API is running"}

# @app.post("/generate-image")
# async def generate_image(prompt: str = Form(...)):
#     if not prompt:
#         return JSONResponse(
#             {"error": "Prompt cannot be empty"},
#             status_code=400
#         )

#     url = "https://api.stability.ai/v2beta/stable-image/generate/sd3"

#     headers = {
#         "Authorization": f"Bearer {STABILITY_KEY}",
#         "Accept": "image/*"
#     }

#     files = {
#         "prompt": (None, prompt),
#         "output_format": (None, "png"),
#         "seed": (None, str(int(time.time()))),
#         "steps": (None, "40"),
#         "cfg_scale": (None, "7.5")
#     }

#     response = requests.post(
#         url,
#         headers=headers,
#         files=files,
#         timeout=60
#     )

#     if response.status_code != 200:
#         return JSONResponse(
#             {"error": response.text},
#             status_code=response.status_code
#         )

#     return StreamingResponse(
#         io.BytesIO(response.content),
#         media_type="image/png"
#     )
