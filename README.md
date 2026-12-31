# Cartoon-Character-Identifier

A beginner-friendly Python Flask web application that identifies cartoon characters from uploaded images using Google's Gemini AI (`gemini-3.5-flash-lite`).

## Features

- Upload **JPG**, **JPEG**, **PNG**, or **WEBP** images (max **12 MB**).
- Live image preview before identification.
- In-memory image processing using Pillow (validation, EXIF orientation correction, resizing to max 1024 px, JPEG conversion, and metadata/GPS stripping). Uploaded images are never permanently saved.
- Structured JSON responses using Pydantic and the `google-genai` library.
- Clean, responsive UI with confidence indicator, visual clues, possible alternatives, and friendly error handling.

## Project Structure

```text
Cartoon-Character-Identifier/
├── app.py
├── requirements.txt
├── .gitignore
├── .env          (create locally; never commit this file)
└── templates/
    └── index.html
```

## Setup & Run (Windows)

1. Create a virtual environment:
   ```cmd
   python -m venv .venv
   ```

2. Activate the virtual environment:
   ```cmd
   .venv\Scripts\activate
   ```

3. Install dependencies:
   ```cmd
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project folder and add your Gemini API key:
   ```text
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```

5. Run the Flask app:
   ```cmd
   python app.py
   ```

6. Open your browser and go to:
   ```text
   http://127.0.0.1:5000
   ```
