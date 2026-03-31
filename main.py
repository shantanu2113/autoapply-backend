from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from dotenv import load_dotenv
import os
load_dotenv()
import pdfplumber
import json
import io
import re
import os

# ── Config ────────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")   # ← replace this

client = Groq(api_key=GROQ_API_KEY)

app = FastAPI(title="AutoApply Resume Parser + ATS Analyzer", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── PDF Text Extractor ────────────────────────────────────────────────────────
def extract_text_from_pdf(file_bytes: bytes) -> str:
    text = ""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()

# ── Formatting Checker (rule-based, no AI needed) ─────────────────────────────
def check_formatting(resume_text: str) -> dict:
    issues = []
    score_deductions = 0

    # Check email presence
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    if not re.search(email_pattern, resume_text):
        issues.append("No email address found — ATS requires contact info.")
        score_deductions += 10

    # Check phone presence
    phone_pattern = r'[\+]?[\d\s\-\(\)]{10,}'
    if not re.search(phone_pattern, resume_text):
        issues.append("No phone number found — add your phone number.")
        score_deductions += 8

    # Check LinkedIn
    if "linkedin.com" not in resume_text.lower():
        issues.append("No LinkedIn URL found — ATS systems value professional profiles.")
        score_deductions += 5

    # Check length (too short)
    word_count = len(resume_text.split())
    if word_count < 200:
        issues.append(f"Resume is too short ({word_count} words) — aim for at least 300 words.")
        score_deductions += 15
    elif word_count > 1200:
        issues.append(f"Resume is too long ({word_count} words) — keep it under 800 words for ATS.")
        score_deductions += 5

    # Check for common sections
    sections = {
        "education": ["education", "academic", "qualification", "university", "college", "degree"],
        "experience": ["experience", "internship", "work", "employment", "project", "projects"],
        "skills": ["skills", "technologies", "tools", "technical"],
    }
    for section, keywords in sections.items():
        if not any(kw in resume_text.lower() for kw in keywords):
            issues.append(f"No '{section}' section detected — this is a critical ATS section.")
            score_deductions += 10

    # Check for tables/graphics warning
    if len(resume_text) < 500 and word_count > 100:
        issues.append("Resume may contain tables or graphics — ATS cannot read these. Use plain text.")
        score_deductions += 12

    # Check for action verbs
    action_verbs = ["developed", "built", "designed", "implemented", "led", "managed",
                    "created", "analyzed", "optimized", "improved", "achieved", "delivered"]
    found_verbs = [v for v in action_verbs if v in resume_text.lower()]
    if len(found_verbs) < 3:
        issues.append("Too few action verbs — use words like 'Built', 'Developed', 'Optimized' to describe work.")
        score_deductions += 8

    # Check for quantifiable achievements
    number_pattern = r'\b\d+[\%\+x]?\b'
    numbers_found = re.findall(number_pattern, resume_text)
    if len(numbers_found) < 3:
        issues.append("Few measurable achievements found — add numbers like '95% accuracy', '3x faster', '10K users'.")
        score_deductions += 10

    formatting_score = max(0, 100 - score_deductions)
    return {
        "formatting_score": formatting_score,
        "formatting_issues": issues if issues else ["No major formatting issues found ✓"]
    }

# ── AI Parser + ATS Analyzer ──────────────────────────────────────────────────
def parse_and_analyze_with_groq(resume_text: str) -> dict:
    prompt = f"""
You are an expert resume parser and ATS (Applicant Tracking System) analyzer.
Analyze the resume below and return ONLY a single valid JSON object.
No explanation, no markdown, no code blocks — just raw JSON.

Return this exact JSON structure:

{{
  "profile": {{
    "first_name": "",
    "last_name": "",
    "email": "",
    "phone": "",
    "city": "",
    "linkedin": "",
    "portfolio": "",
    "headline": "",
    "college": "",
    "degree": "",
    "grad_year": "",
    "cgpa": "",
    "skills": [],
    "target_role": "",
    "experience_level": "",
    "summary": ""
  }},
  "ats": {{
    "overall_score": 0,
    "score_breakdown": {{
      "keywords_score": 0,
      "skills_score": 0,
      "experience_score": 0,
      "education_score": 0
    }},
    "missing_keywords": [],
    "improvement_suggestions": [],
    "strengths": [],
    "verdict": ""
  }}
}}

Rules:
- overall_score: 0-100 integer based on ATS friendliness
- score_breakdown: each sub-score 0-100
- missing_keywords: list of important industry keywords missing from resume (max 8)
- improvement_suggestions: specific actionable tips to improve ATS score (max 6, each under 15 words)
- strengths: what the resume does well (max 4)
- verdict: one of "Excellent", "Good", "Needs Work", "Poor"
- experience_level: one of "Fresher / Entry Level", "0-1 Years", "1-3 Years", "3-5 Years"
- skills: technical skills only as array of strings

Resume text:
{resume_text}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You are a precise resume parser and ATS analyzer. Always return valid JSON only. No markdown, no explanation, no code blocks."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1,
        max_tokens=3000,
    )

    raw = response.choices[0].message.content.strip()

    # Clean markdown if model wraps it
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    return json.loads(raw)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status": "AutoApply Resume Parser + ATS Analyzer is running 🚀",
        "version": "4.0.0",
        "model": "llama-3.3-70b via Groq",
        "endpoints": ["/parse-resume", "/docs"]
    }

@app.post("/parse-resume")
async def parse_resume(file: UploadFile = File(...)):
    # Validate file type
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Read and size-check
    file_bytes = await file.read()
    if len(file_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Max size is 5MB.")

    # Extract text
    resume_text = extract_text_from_pdf(file_bytes)
    if not resume_text:
        raise HTTPException(status_code=422, detail="Could not extract text from PDF. Use a text-based PDF, not a scanned image.")

    # Rule-based formatting check
    formatting_result = check_formatting(resume_text)

    # AI parsing + ATS analysis
    try:
        ai_result = parse_and_analyze_with_groq(resume_text)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Model returned invalid JSON. Please try again.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Groq error: {str(e)}")

    # Merge formatting score into overall ATS score
    ai_ats_score = ai_result.get("ats", {}).get("overall_score", 70)
    fmt_score = formatting_result["formatting_score"]
    final_score = round((ai_ats_score * 0.7) + (fmt_score * 0.3))

    return {
        "success": True,
        "characters_extracted": len(resume_text),
        "profile": ai_result.get("profile", {}),
        "ats_report": {
            "overall_score": final_score,
            "verdict": ai_result.get("ats", {}).get("verdict", "Good"),
            "score_breakdown": {
                **ai_result.get("ats", {}).get("score_breakdown", {}),
                "formatting_score": fmt_score
            },
            "strengths": ai_result.get("ats", {}).get("strengths", []),
            "missing_keywords": ai_result.get("ats", {}).get("missing_keywords", []),
            "formatting_issues": formatting_result["formatting_issues"],
            "improvement_suggestions": ai_result.get("ats", {}).get("improvement_suggestions", []),
        }
    }

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
