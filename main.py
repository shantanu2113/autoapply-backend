from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
import pdfplumber
import razorpay
import json
import io
import os
import re
import smtplib
import tempfile
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
GROQ_API_KEY       = os.getenv("GROQ_API_KEY")
RAZORPAY_KEY_ID    = os.getenv("RAZORPAY_KEY_ID")
RAZORPAY_KEY_SECRET= os.getenv("RAZORPAY_KEY_SECRET")
GMAIL_USER         = os.getenv("GMAIL_USER")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD")

groq_client     = Groq(api_key=GROQ_API_KEY)
razorpay_client = razorpay.Client(auth=(RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET))

app = FastAPI(title="AutoApply Backend", version="5.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic Models ───────────────────────────────────────────────────────────
class OrderRequest(BaseModel):
    amount: int = 9900   # ₹99 in paise
    currency: str = "INR"
    receipt: str = "report_receipt"

class ReportRequest(BaseModel):
    payment_id: str
    order_id: str
    signature: str
    resume_data: dict
    user_email: str
    user_name: str

# ── PDF Text Extractor ────────────────────────────────────────────────────────
def extract_text_from_pdf(file_bytes: bytes) -> str:
    text = ""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()

# ── Formatting Checker ────────────────────────────────────────────────────────
def check_formatting(resume_text: str) -> dict:
    issues = []
    score_deductions = 0
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    if not re.search(email_pattern, resume_text):
        issues.append("No email address found.")
        score_deductions += 10
    phone_pattern = r'[\+]?[\d\s\-\(\)]{10,}'
    if not re.search(phone_pattern, resume_text):
        issues.append("No phone number found.")
        score_deductions += 8
    if "linkedin.com" not in resume_text.lower():
        issues.append("No LinkedIn URL found.")
        score_deductions += 5
    word_count = len(resume_text.split())
    if word_count < 200:
        issues.append(f"Resume too short ({word_count} words). Aim for at least 300 words.")
        score_deductions += 15
    elif word_count > 1200:
        issues.append(f"Resume too long ({word_count} words). Keep under 800 words.")
        score_deductions += 5
    sections = {
        "education": ["education", "academic", "qualification", "university", "college"],
        "experience": ["experience", "internship", "work", "employment", "project"],
        "skills":    ["skills", "technologies", "tools", "technical"],
    }
    for section, keywords in sections.items():
        if not any(kw in resume_text.lower() for kw in keywords):
            issues.append(f"No '{section}' section detected.")
            score_deductions += 10
    action_verbs = ["developed", "built", "designed", "implemented", "led", "managed",
                    "created", "analyzed", "optimized", "improved", "achieved", "delivered"]
    found_verbs = [v for v in action_verbs if v in resume_text.lower()]
    if len(found_verbs) < 3:
        issues.append("Too few action verbs. Use words like 'Built', 'Developed', 'Optimized'.")
        score_deductions += 8
    number_pattern = r'\b\d+[\%\+x]?\b'
    numbers_found = re.findall(number_pattern, resume_text)
    if len(numbers_found) < 3:
        issues.append("Few measurable achievements. Add numbers like '95% accuracy', '3x faster'.")
        score_deductions += 10
    formatting_score = max(0, 100 - score_deductions)
    return {
        "formatting_score": formatting_score,
        "formatting_issues": issues if issues else ["No major formatting issues found ✓"]
    }

# ── Groq AI Parser + ATS ──────────────────────────────────────────────────────
def parse_and_analyze_with_groq(resume_text: str) -> dict:
    prompt = f"""
You are an expert resume parser and ATS analyzer.
Analyze the resume below and return ONLY a single valid JSON object.
No explanation, no markdown, no code blocks — just raw JSON.

Return this exact structure:
{{
  "profile": {{
    "first_name": "", "last_name": "", "email": "", "phone": "",
    "city": "", "linkedin": "", "portfolio": "", "headline": "",
    "college": "", "degree": "", "grad_year": "", "cgpa": "",
    "skills": [], "target_role": "", "experience_level": "", "summary": ""
  }},
  "ats": {{
    "overall_score": 0,
    "score_breakdown": {{
      "keywords_score": 0, "skills_score": 0,
      "experience_score": 0, "education_score": 0
    }},
    "missing_keywords": [],
    "improvement_suggestions": [],
    "strengths": [],
    "verdict": "",
    "bullet_rewrites": [],
    "role_fit": "",
    "salary_benchmark": "",
    "top_companies": []
  }}
}}

Rules:
- overall_score: 0-100 integer
- verdict: one of "Excellent", "Good", "Needs Work", "Poor"
- bullet_rewrites: list of 3 objects with "original" and "improved" keys — rewrite weak bullet points
- role_fit: 2-sentence paragraph on how well this resume fits the target role
- salary_benchmark: one sentence on what salary range this profile should target
- top_companies: list of 5 company names that would be a good fit for this profile
- missing_keywords: max 8 important keywords missing
- improvement_suggestions: max 6 specific actionable tips, each under 15 words
- strengths: max 4 strengths
- experience_level: one of "Fresher / Entry Level", "0-1 Years", "1-3 Years", "3-5 Years"

Resume text:
{resume_text}
"""
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a precise resume parser and ATS analyzer. Return valid JSON only."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1,
        max_tokens=3000,
    )
    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())

# ── PDF Report Generator ──────────────────────────────────────────────────────
def generate_pdf_report(profile: dict, ats: dict, user_name: str) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4,
        leftMargin=16*mm, rightMargin=16*mm,
        topMargin=14*mm, bottomMargin=14*mm)

    ACCENT  = colors.HexColor("#1d4ed8")
    DARK    = colors.HexColor("#1a1a1a")
    GRAY    = colors.HexColor("#555555")
    LGRAY   = colors.HexColor("#888888")
    GREEN   = colors.HexColor("#16a34a")
    RED     = colors.HexColor("#dc2626")
    DIVIDER = colors.HexColor("#e2e8f0")
    BG_BLUE = colors.HexColor("#eff6ff")

    def S(name, **kwargs):
        defaults = dict(fontName="Helvetica", fontSize=9, textColor=DARK, leading=13, spaceAfter=3)
        defaults.update(kwargs)
        return ParagraphStyle(name, **defaults)

    title_s   = S("title", fontName="Helvetica-Bold", fontSize=20, textColor=ACCENT, alignment=TA_CENTER, spaceAfter=4, leading=26)
    sub_s     = S("sub", fontSize=9, textColor=GRAY, alignment=TA_CENTER, spaceAfter=2)
    section_s = S("section", fontName="Helvetica-Bold", fontSize=10, textColor=ACCENT, spaceBefore=10, spaceAfter=3)
    score_s   = S("score", fontName="Helvetica-Bold", fontSize=36, textColor=ACCENT, alignment=TA_CENTER, leading=44)
    verdict_s = S("verdict", fontName="Helvetica-Bold", fontSize=13, textColor=GREEN, alignment=TA_CENTER, spaceAfter=6)
    body_s    = S("body", fontSize=8.5, leading=13, alignment=TA_JUSTIFY)
    bullet_s  = S("bullet", fontSize=8.5, leading=13, leftIndent=10, firstLineIndent=-8)
    label_s   = S("label", fontName="Helvetica-Bold", fontSize=8.5, textColor=DARK)

    def HR():
        return HRFlowable(width="100%", thickness=0.4, color=DIVIDER, spaceAfter=4, spaceBefore=2)

    def SP(h=4):
        return Spacer(1, h)

    story = []

    # Header
    story.append(Paragraph("AutoApply — Full Resume Analysis Report", title_s))
    story.append(Paragraph(f"Prepared for: {user_name}", sub_s))
    story.append(Paragraph(f"Target Role: {profile.get('target_role', 'Not specified')}", sub_s))
    story.append(SP(4))
    story.append(HR())

    # ATS Score
    score = ats.get("overall_score", 0)
    verdict = ats.get("verdict", "Good")
    verdict_color = GREEN if score >= 75 else (colors.HexColor("#d97706") if score >= 50 else RED)

    story.append(Paragraph("ATS SCORE", section_s))
    story.append(HR())

    score_table = Table(
        [[Paragraph(f"{score}/100", score_s),
          Paragraph(f"Verdict: {verdict}", ParagraphStyle("v", fontName="Helvetica-Bold", fontSize=14, textColor=verdict_color, leading=18))]],
        colWidths=[60*mm, 113*mm],
        style=TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ])
    )
    story.append(score_table)
    story.append(SP())

    # Score Breakdown
    breakdown = ats.get("score_breakdown", {})
    bd_data = [
        [Paragraph("Category", label_s), Paragraph("Score", label_s), Paragraph("Status", label_s)],
    ]
    for cat, key in [("Keywords", "keywords_score"), ("Skills", "skills_score"),
                     ("Experience", "experience_score"), ("Education", "education_score")]:
        val = breakdown.get(key, 0)
        status = "✓ Strong" if val >= 75 else ("△ Average" if val >= 50 else "✗ Weak")
        status_color = GREEN if val >= 75 else (colors.HexColor("#d97706") if val >= 50 else RED)
        bd_data.append([
            Paragraph(cat, body_s),
            Paragraph(f"{val}/100", ParagraphStyle("bv", fontName="Helvetica-Bold", fontSize=9, textColor=ACCENT)),
            Paragraph(status, ParagraphStyle("bs", fontSize=9, textColor=status_color)),
        ])
    bd_table = Table(bd_data, colWidths=[60*mm, 40*mm, 73*mm],
        style=TableStyle([
            ('BACKGROUND', (0,0), (-1,0), BG_BLUE),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,-1), 8.5),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f8fafc")]),
            ('GRID', (0,0), (-1,-1), 0.3, DIVIDER),
            ('LEFTPADDING', (0,0), (-1,-1), 8),
            ('RIGHTPADDING', (0,0), (-1,-1), 8),
            ('TOPPADDING', (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ])
    )
    story.append(bd_table)
    story.append(SP())

    # Role Fit
    story.append(Paragraph("ROLE FIT ANALYSIS", section_s))
    story.append(HR())
    story.append(Paragraph(ats.get("role_fit", "Good fit for the target role."), body_s))
    story.append(SP())

    # Salary Benchmark
    story.append(Paragraph("SALARY BENCHMARK", section_s))
    story.append(HR())
    story.append(Paragraph(ats.get("salary_benchmark", "Salary data not available."), body_s))
    story.append(SP())

    # Strengths
    story.append(Paragraph("STRENGTHS", section_s))
    story.append(HR())
    for s in ats.get("strengths", []):
        story.append(Paragraph(f"✓ {s}", ParagraphStyle("str", fontSize=8.5, textColor=GREEN, leading=13, leftIndent=10, firstLineIndent=-10, spaceAfter=2)))
    story.append(SP())

    # Missing Keywords
    story.append(Paragraph("MISSING KEYWORDS", section_s))
    story.append(HR())
    keywords = ats.get("missing_keywords", [])
    if keywords:
        kw_data = [[Paragraph(f"• {kw}", ParagraphStyle("kw", fontSize=8.5, textColor=RED, leading=13)) for kw in keywords[i:i+3]] for i in range(0, len(keywords), 3)]
        for row in kw_data:
            while len(row) < 3:
                row.append(Paragraph("", body_s))
        kw_table = Table(kw_data, colWidths=[57*mm, 57*mm, 59*mm],
            style=TableStyle([
                ('LEFTPADDING', (0,0), (-1,-1), 4),
                ('RIGHTPADDING', (0,0), (-1,-1), 4),
                ('TOPPADDING', (0,0), (-1,-1), 2),
                ('BOTTOMPADDING', (0,0), (-1,-1), 2),
            ])
        )
        story.append(kw_table)
    story.append(SP())

    # Bullet Rewrites
    rewrites = ats.get("bullet_rewrites", [])
    if rewrites:
        story.append(Paragraph("AI BULLET POINT REWRITES", section_s))
        story.append(HR())
        story.append(Paragraph("Your weak bullet points rewritten by AI to be stronger and more impactful:", body_s))
        story.append(SP(3))
        for i, rw in enumerate(rewrites):
            story.append(Paragraph(f"#{i+1} Original:", label_s))
            story.append(Paragraph(rw.get("original", ""), ParagraphStyle("orig", fontSize=8.5, textColor=RED, leading=13, leftIndent=8, spaceAfter=3)))
            story.append(Paragraph(f"#{i+1} Improved:", label_s))
            story.append(Paragraph(rw.get("improved", ""), ParagraphStyle("impr", fontSize=8.5, textColor=GREEN, leading=13, leftIndent=8, spaceAfter=6)))
        story.append(SP())

    # Improvement Suggestions
    story.append(Paragraph("IMPROVEMENT SUGGESTIONS", section_s))
    story.append(HR())
    for s in ats.get("improvement_suggestions", []):
        story.append(Paragraph(f"→ {s}", bullet_s))
    story.append(SP())

    # Top Companies
    companies = ats.get("top_companies", [])
    if companies:
        story.append(Paragraph("TOP COMPANIES THAT MATCH YOUR PROFILE", section_s))
        story.append(HR())
        comp_str = "  •  ".join(companies)
        story.append(Paragraph(comp_str, ParagraphStyle("comp", fontSize=9, textColor=ACCENT, leading=14, fontName="Helvetica-Bold")))
        story.append(SP())

    # Footer
    story.append(HR())
    story.append(Paragraph(
        "This report was generated by AutoApply AI · autoapply-phase1.vercel.app",
        ParagraphStyle("footer", fontSize=7.5, textColor=LGRAY, alignment=TA_CENTER)
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.read()

# ── Email Sender ──────────────────────────────────────────────────────────────
def send_report_email(to_email: str, user_name: str, pdf_bytes: bytes):
    msg = MIMEMultipart()
    msg['From']    = GMAIL_USER
    msg['To']      = to_email
    msg['Subject'] = "Your AutoApply Full Resume Analysis Report 🎯"

    body = f"""Hi {user_name},

Thank you for using AutoApply! Your full AI-powered resume analysis report is attached.

Your report includes:
✓ ATS Score out of 100
✓ Score breakdown by category
✓ Role fit analysis
✓ Salary benchmark
✓ Missing keywords
✓ AI-rewritten bullet points
✓ Top companies matching your profile
✓ Improvement suggestions

Start implementing these suggestions to increase your chances of getting shortlisted.

Best of luck with your job search!

Team AutoApply
https://autoapply-phase1.vercel.app
"""
    msg.attach(MIMEText(body, 'plain'))

    part = MIMEBase('application', 'octet-stream')
    part.set_payload(pdf_bytes)
    encoders.encode_base64(part)
    part.add_header('Content-Disposition', f'attachment; filename="AutoApply_Resume_Report.pdf"')
    msg.attach(part)

    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
        server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        server.sendmail(GMAIL_USER, to_email, msg.as_string())

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "AutoApply Backend running 🚀", "version": "5.0.0"}

@app.post("/parse-resume")
async def parse_resume(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    file_bytes = await file.read()
    if len(file_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Max 5MB.")
    resume_text = extract_text_from_pdf(file_bytes)
    if not resume_text:
        raise HTTPException(status_code=422, detail="Could not extract text from PDF.")
    formatting_result = check_formatting(resume_text)
    try:
        ai_result = parse_and_analyze_with_groq(resume_text)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Model returned invalid JSON. Try again.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Groq error: {str(e)}")
    ai_ats_score = ai_result.get("ats", {}).get("overall_score", 70)
    fmt_score    = formatting_result["formatting_score"]
    final_score  = round((ai_ats_score * 0.7) + (fmt_score * 0.3))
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
            "strengths":              ai_result.get("ats", {}).get("strengths", []),
            "missing_keywords":       ai_result.get("ats", {}).get("missing_keywords", []),
            "formatting_issues":      formatting_result["formatting_issues"],
            "improvement_suggestions":ai_result.get("ats", {}).get("improvement_suggestions", []),
            "bullet_rewrites":        ai_result.get("ats", {}).get("bullet_rewrites", []),
            "role_fit":               ai_result.get("ats", {}).get("role_fit", ""),
            "salary_benchmark":       ai_result.get("ats", {}).get("salary_benchmark", ""),
            "top_companies":          ai_result.get("ats", {}).get("top_companies", []),
        }
    }

@app.post("/create-order")
async def create_order(req: OrderRequest):
    try:
        order = razorpay_client.order.create({
            "amount":   req.amount,
            "currency": req.currency,
            "receipt":  req.receipt,
            "payment_capture": 1
        })
        return {"success": True, "order_id": order["id"], "amount": req.amount, "currency": req.currency, "key_id": RAZORPAY_KEY_ID}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Order creation failed: {str(e)}")

@app.post("/verify-payment-and-send-report")
async def verify_and_send(req: ReportRequest):
    # Verify payment signature
    try:
        razorpay_client.utility.verify_payment_signature({
            "razorpay_order_id":   req.order_id,
            "razorpay_payment_id": req.payment_id,
            "razorpay_signature":  req.signature
        })
    except Exception:
        raise HTTPException(status_code=400, detail="Payment verification failed.")

    # Generate PDF
    profile    = req.resume_data.get("profile", {})
    ats_report = req.resume_data.get("ats_report", {})
    try:
        pdf_bytes = generate_pdf_report(profile, ats_report, req.user_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {str(e)}")

    # Send email
    try:
        send_report_email(req.user_email, req.user_name, pdf_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Email sending failed: {str(e)}")

    return {
        "success": True,
        "message": f"Report sent to {req.user_email}",
        "full_report": ats_report
    }

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
