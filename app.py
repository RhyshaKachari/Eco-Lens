import os
from flask import Flask, render_template, request, redirect, url_for
from dotenv import load_dotenv
import google.generativeai as genai
import json

# Load .env if present
load_dotenv()

app = Flask(__name__)
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set. Add it to .env or export it in your environment.")

# Configure Gemini SDK
genai.configure(api_key=API_KEY)

model = genai.GenerativeModel("gemini-flash-latest")

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return "No image file uploaded", 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return "No selected file", 400

    image_bytes = image_file.read()

    prompt = """
You are an image recognition and sustainability analysis assistant.

Task:
1. Look at the uploaded image and identify the main object in the image.
2. Identify the **material** of the main object (e.g., plastic, PET plastic, HDPE plastic, glass, metal, aluminum, paperboard, cardboard, etc.).
3. Identify the **brand / company name**. If no clear brand is visible, say “Unknown”.
4. Based on the identified company, generate a **short paragraph (4–5 lines)** describing the sustainability efforts.
5. Give the company an **Eco Score out of 100**, following the rules described.

Output Format (strict):
{
  "material": "<detected material>",
  "company": "<detected brand/company or 'Unknown'>",
  "sustainability_paragraph": "<4–5 line paragraph>",
  "eco_score": <number between 0 and 100>
}

Only return valid JSON. Do NOT add anything outside JSON.
"""

    try:
        response = model.generate_content(
            [
                prompt,
                {
                    "mime_type": image_file.mimetype,
                    "data": image_bytes
                }
            ],
            stream=False
        )

        raw = response.text.strip()

        # Remove Markdown-style code block delimiters if present
        def strip_code_block(text):
            if text.startswith("```"):
                first_newline = text.find("\n")
                if first_newline != -1:
                    content = text[first_newline + 1:]
                    if content.endswith("```"):
                        content = content[:-3]
                    return content.strip()
            return text
        
        raw = strip_code_block(raw)

        # Attempt JSON parse
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"error": "Invalid JSON from model", "raw_output": raw}, 500

    except Exception as e:
        return {"error": str(e)}, 500

    # IMPORTANT: return JSON for frontend
    from flask import jsonify
    return jsonify(parsed)

if __name__ == "__main__":
    app.run(debug=True)