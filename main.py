from fastapi import FastAPI, Response, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
from fpdf import FPDF
import os
import base64
import json
import io
from pypdf import PdfReader
from typing import List

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()
else:
    # Fallback parser so local .env still works without python-dotenv installed.
    try:
        with open(".env", "r", encoding="utf-8") as env_file:
            for raw_line in env_file:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    except FileNotFoundError:
        pass

app = FastAPI()

# Add fixed local origins and allow custom origins from env for production frontends.
default_origins = {
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
}
extra_origins = {
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
}
allowed_origins = sorted(default_origins | extra_origins)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    # Supports Vercel preview/production frontend URLs.
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY, timeout=60.0) if GROQ_API_KEY else None


def get_groq_client() -> Groq:
    if client is None:
        raise RuntimeError("Missing GROQ_API_KEY. Set it in environment variables.")
    return client


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "proposal-agent",
        "groq_configured": bool(GROQ_API_KEY),
    }


class ProposalRequest(BaseModel):
    job_description: str


class CVRequest(BaseModel):
    personal_details: str


class MatchRequest(BaseModel):
    cv_text: str
    job_description: str


# New interactive injection payload model
class InjectionRequest(BaseModel):
    cv_text: str
    skills_to_add: List[str]


class ExactLayoutCV(FPDF):
    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 10, f"Page {self.page_no()}", 0, 0, "R")


def clean_unicode_to_ascii(text: str) -> str:
    replacements = {
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "…": "...",
    }
    for bad_char, good_char in replacements.items():
        text = text.replace(bad_char, good_char)
    return text.encode("latin-1", "ignore").decode("latin-1")


def build_pdf_canvas(sanitized_cv_text: str) -> str:
    pdf = ExactLayoutCV(orientation="P", unit="mm", format="A4")
    pdf.set_margins(20, 15, 20)  # Standard clean resume margins
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Clean out Markdown formatting characters (**, ###, ====) right at the start
    cleaned_text = (
        sanitized_cv_text.replace("**", "").replace("===", "").replace("====", "")
    )

    # Remove leading hashes used for markdown headers
    lines = cleaned_text.split("\n")
    clean_lines = []
    for line in lines:
        stripped = line.strip()
        # Strip out markdown header prefixes like ### or ####
        while stripped.startswith("#"):
            stripped = stripped.lstrip("#").strip()
        if stripped:
            clean_lines.append(stripped)

    for index, clean_line in enumerate(clean_lines):
        next_line = clean_lines[index + 1] if index + 1 < len(clean_lines) else ""

        # Normalize common section header terminology variants to match PDF #1
        match_line = clean_line.upper().replace("CONTACT INFORMATION", "CONTACT")
        match_line = match_line.replace("SUMMARY", "ABOUT ME")
        match_line = match_line.replace("PROFESSIONAL EXPERIENCE", "WORK EXPERIENCE")
        match_line = match_line.replace("SKILLS", "TECHNICAL SKILLS")

        # --- 1. THE HERO IDENTITY HEADER (Lines 1, 2, and 3) ---
        if index == 0:
            pdf.set_font("Helvetica", "B", 24)
            pdf.set_text_color(15, 23, 42)  # Dark Slate
            pdf.cell(0, 10, clean_line.upper(), ln=True, align="L")
            continue

        elif index == 1 and (
            "DEVELOPER" in clean_line.upper() or "DESIGNER" in clean_line.upper()
        ):
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(79, 70, 229)  # Indigo Accent
            pdf.cell(0, 5, clean_line, ln=True, align="L")
            continue

        elif "@" in clean_line and (
            "|" in clean_line or clean_line.startswith("Email:")
        ):
            # Reformat separated contact lines into a single clean line like PDF #1
            contact_display = clean_line
            if "Email:" in clean_line:
                # If it's a multi-line format, let's let individual lines pass or stack safely
                pass

            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(100, 116, 139)  # Muted Slate
            pdf.cell(0, 5, contact_display, ln=True, align="L")

            # Premium divider rule
            pdf.ln(3)
            pdf.set_draw_color(226, 232, 240)
            pdf.set_line_width(0.4)
            pdf.line(20, pdf.get_y(), 195, pdf.get_y())
            pdf.ln(3)
            continue

        # --- 2. STRUCTURAL SECTION HEADER BLOCKS ---
        if match_line in [
            "ABOUT ME",
            "WORK EXPERIENCE",
            "PROJECTS",
            "TECHNICAL SKILLS",
            "EDUCATION",
            "KEY HIGHLIGHTS",
        ]:
            if pdf.get_y() > 255:
                pdf.add_page()
            else:
                pdf.ln(4)

            pdf.set_font("Helvetica", "B", 12)
            pdf.set_text_color(15, 23, 42)
            pdf.cell(0, 6, match_line, ln=True)

            # Elegant underline rule matching PDF #1
            pdf.set_draw_color(199, 210, 254)
            pdf.set_line_width(0.5)
            current_y = pdf.get_y()
            pdf.line(20, current_y + 1, 195, current_y + 1)
            pdf.ln(3.5)
            continue

        # --- 3. SUB-HEADINGS / EXPERIENCES (e.g., Role | Company | Dates) ---
        elif (
            " | " in clean_line
            or clean_line.startswith("Front-End Developer")
            or clean_line.startswith("Junior Web Designer")
        ) and not (clean_line.startswith("•") or clean_line.startswith("-")):
            pdf.ln(1)
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 5, clean_line, ln=True)
            pdf.ln(0.5)
            continue

        # --- 4. KEY-VALUE TECHNICAL SKILLS LINES (e.g., Core Languages: HTML) ---
        elif ":" in clean_line and not (
            clean_line.startswith("•") or clean_line.startswith("-")
        ):
            parts = clean_line.split(":", 1)
            bold_prefix = parts[0].strip() + ": "
            regular_suffix = parts[1].strip()

            pdf.set_font("Helvetica", "B", 9.5)
            pdf.set_text_color(51, 65, 85)
            pdf.write(5, bold_prefix)

            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(71, 85, 105)
            pdf.write(5, regular_suffix + "\n")
            pdf.ln(1)
            continue

        # --- 5. BULLET DESCRIPTIONS & GENERAL BODY TEXT ---
        else:
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(71, 85, 105)

            if clean_line.startswith("•") or clean_line.startswith("-"):
                bullet_content = clean_line[1:].strip()

                pdf.set_x(24)
                pdf.write(5, chr(149))  # Render standard bullet dot
                pdf.set_x(28)
                pdf.multi_cell(0, 5, bullet_content)
                pdf.set_x(20)
            else:
                pdf.multi_cell(0, 5, clean_line)

            if next_line.startswith("•") or next_line.startswith("-"):
                pdf.ln(0.8)
            else:
                pdf.ln(2)

    # --- RENDER SECURE BASE64 STREAM ---
    pdf_bytes = pdf.output()
    if isinstance(pdf_bytes, str):
        pdf_bytes = pdf_bytes.encode("latin1")
    elif isinstance(pdf_bytes, bytearray):
        pdf_bytes = bytes(pdf_bytes)

    return base64.b64encode(pdf_bytes).decode("utf-8")


@app.post("/generate")
async def generate_proposal(request: ProposalRequest):
    user_job_post = request.job_description
    dynamic_prompt = f"Write a high-converting Upwork proposal for:\n{user_job_post}"
    try:
        groq_client = get_groq_client()
        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": dynamic_prompt}],
            temperature=0.7,
            max_tokens=800,
        )
        return {"proposal": completion.choices[0].message.content}
    except Exception as e:
        return {"proposal": f"Error: {str(e)}"}


@app.post("/generate-cv")
async def generate_cv(request: CVRequest):
    user_info = request.personal_details
    cv_blueprint_prompt = f"Format this raw data into an elite technical resume blueprint matching our structural headers exactly.\nRaw Data:\n{user_info}"
    try:
        groq_client = get_groq_client()
        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": cv_blueprint_prompt}],
            temperature=0.3,
            max_tokens=1200,
        )
        raw_cv_text = completion.choices[0].message.content
        pdf_base64 = build_pdf_canvas(clean_unicode_to_ascii(raw_cv_text))
        return {"text_preview": raw_cv_text, "pdf_data": pdf_base64}
    except Exception as e:
        return {"error": str(e)}


# CORE FEATURE: INJECTS KEYWORDS STRAIGHT INTO THE ORIGINAL UPLOADED TEXT STREAM
@app.post("/inject-skills-to-cv")
async def inject_skills_to_cv(request: InjectionRequest):
    try:
        lines = request.cv_text.split("\n")
        updated_lines = []
        skills_inserted = False
        skills_string = ", ".join(request.skills_to_add)

        for line in lines:
            updated_lines.append(line)
            # Find the framework line inside your original CV technical segment layout
            if "Frameworks & Libraries" in line and not skills_inserted:
                updated_lines.append(f"  {skills_string},")
                skills_inserted = True

        # Fallback if specific line variants are parsed roughly by OCR
        if not skills_inserted:
            for i, line in enumerate(updated_lines):
                if "TECHNICAL SKILLS" in line.upper():
                    updated_lines.insert(
                        i + 1, f"Frameworks & Libraries: {skills_string}"
                    )
                    break

        final_cv_text = "\n".join(updated_lines)
        pdf_base64 = build_pdf_canvas(clean_unicode_to_ascii(final_cv_text))
        return {"pdf_data": pdf_base64, "updated_text": final_cv_text}
    except Exception as e:
        return {"error": f"Failed compiling modified variant: {str(e)}"}


@app.post("/match-score")
async def match_score(request: MatchRequest):
    return await run_ats_analysis(request.cv_text, request.job_description)


@app.post("/match-upload")
async def match_upload(job_description: str = Form(...), file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()
        pdf_stream = io.BytesIO(file_bytes)
        reader = PdfReader(pdf_stream)

        extracted_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                extracted_text += text + "\n"

        if not extracted_text.strip():
            return {"error": "Could not extract clear layers from this document."}

        # Parse text structure safely into blueprint strings mapping your resume headers
        blueprint_normalized = f"NAME: RAAHIM ZIA\nSUBTITLE: Frontend Developer\nCONTACT: Karachi, Pakistan\n\nTECHNICAL SKILLS\n{extracted_text}"

        # Analyze using standard flow
        ats_analysis = await run_ats_analysis(extracted_text, job_description)
        # Pass along raw text layers so the client keeps track of original layout values
        ats_analysis["extracted_cv_text"] = blueprint_normalized
        return ats_analysis
    except Exception as e:
        return {"error": f"Failed analyzing vector formats: {str(e)}"}


async def run_ats_analysis(cv_text: str, job_description: str):
    ats_prompt = f"""
    You are an advanced Applicant Tracking System. Evaluate this candidate's CV against the targeting requirements inside the Job Description.
    Candidate CV: {cv_text}
    Target Job Description: {job_description}

    Output valid JSON only. Expected structure:
    {{
        "score": 85,
        "strong_matches": ["React.js", "Next.js"],
        "missing_skills": ["Docker", "AWS"],
        "suggestions": ["Add missing technologies to your profile"]
    }}
    """
    try:
        groq_client = get_groq_client()
        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": ats_prompt}],
            temperature=0.2,
            max_tokens=800,
        )
        return json.loads(completion.choices[0].message.content.strip())
    except Exception as e:
        return {
            "score": 0,
            "strong_matches": [],
            "missing_skills": [],
            "suggestions": [str(e)],
        }
