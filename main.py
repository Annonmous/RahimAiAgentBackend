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
from dotenv import load_dotenv

# Initialize environment
load_dotenv()

app = FastAPI()

# Configure CORS for Vercel and Local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update to specific domains for production
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


def get_groq_client():
    if client is None:
        raise RuntimeError("GROQ_API_KEY not set")
    return client


# --- MODELS ---
class ProposalRequest(BaseModel):
    job_description: str


class CVRequest(BaseModel):
    personal_details: str


class MatchRequest(BaseModel):
    cv_text: str
    job_description: str


class InjectionRequest(BaseModel):
    cv_text: str
    skills_to_add: List[str]


# --- PDF GENERATION ---
class ExactLayoutCV(FPDF):
    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", 0, 0, "R")


def build_pdf_canvas(text: str) -> str:
    pdf = ExactLayoutCV()
    pdf.add_page()
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, text)
    pdf_bytes = pdf.output(dest="S")
    return base64.b64encode(pdf_bytes).decode("utf-8")


# --- ENDPOINTS ---


@app.post("/generate-cv")
async def generate_cv(request: CVRequest):
    try:
        groq_client = get_groq_client()
        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "user",
                    "content": f"Format this resume:\n{request.personal_details}",
                }
            ],
        )
        raw_text = completion.choices[0].message.content
        return {"text_preview": raw_text, "pdf_data": build_pdf_canvas(raw_text)}
    except Exception as e:
        return {"error": str(e)}


@app.post("/match-upload")
async def match_upload(job_description: str = Form(...), file: UploadFile = File(...)):
    try:
        # Extract text from PDF
        pdf_stream = io.BytesIO(await file.read())
        reader = PdfReader(pdf_stream)
        text = "\n".join(
            [page.extract_text() for page in reader.pages if page.extract_text()]
        )

        # Analyze
        analysis = await run_ats_analysis(text, job_description)
        return analysis
    except Exception as e:
        return {"error": f"Extraction failed: {str(e)}"}


async def run_ats_analysis(cv_text: str, job_description: str):
    prompt = (
        f"Analyze CV against JD. Return JSON only: {cv_text[:2000]} | {job_description}"
    )
    groq_client = get_groq_client()
    completion = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant", messages=[{"role": "user", "content": prompt}]
    )
    return json.loads(completion.choices[0].message.content.strip("```json\n`"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
