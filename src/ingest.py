from pathlib import Path
import pdfplumber
import re

def extract_text_from_pdf(path: str) -> str:
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            text_parts.append(txt)
    return "\n\n".join(text_parts)

def clean_text(t: str) -> str:
    t = re.sub(r'\n{2,}', '\n\n', t)
    t = re.sub(r'[ \t]{2,}', ' ', t)
    t = re.sub(r'Page \d+ of \d+', '', t, flags=re.IGNORECASE)
    return t.strip()

def extract_and_save(pdf_path: str, out_txt_path: str = None) -> str:
    txt = extract_text_from_pdf(pdf_path)
    txt = clean_text(txt)
    if out_txt_path:
        Path(out_txt_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_txt_path).write_text(txt, encoding="utf-8")
    return txt

