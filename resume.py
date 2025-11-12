import os
import re
import csv
import zipfile
import io
import pdfplumber
from flask import Flask, request, jsonify 
from flask_cors import CORS
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)
CORS(app)

# ========================
# 💡 Domain Skill Database
# ========================
DOMAIN_SKILLS = {
    "data science": [
        "python", "pandas", "numpy", "sql", "scikit-learn", "tensorflow", "pytorch",
        "machine learning", "deep learning", "nlp", "statistics", "feature engineering",
        "data visualization", "matplotlib", "seaborn", "aws", "gcp", "azure", "docker",
        "model deployment", "mlops", "prompt design", "llms", "openai api", "langchain",
        "few-shot learning"
    ],
    "web development": [
        "html", "css", "javascript", "react", "node.js", "express", "mongodb", "flask",
        "django", "typescript", "bootstrap", "next.js", "tailwind", "api integration"
    ],
    "mobile development": [
        "android", "ios", "flutter", "react native", "swift", "kotlin", "mobile ui",
        "firebase", "app store", "play store", "push notifications", "sqlite"
    ],
    "marketing": [
        "seo", "social media", "content marketing", "google analytics", "copywriting",
        "email marketing", "campaign management", "adwords", "facebook ads", "branding"
    ],
    "finance": [
        "accounting", "excel", "financial modeling", "budgeting", "tax", "audit", 
        "sap", "quickbooks", "cash flow", "financial reporting"
    ],
    "human resources": [
        "recruitment", "payroll", "hr analytics", "onboarding", "employee engagement",
        "talent acquisition", "performance management", "hr policies"
    ],
    "graphic design": [
        "photoshop", "illustrator", "figma", "creativity", "branding", "ui design",
        "typography", "visual design", "adobe xd"
    ],
    "cybersecurity": [
        "penetration testing", "firewalls", "network security", "encryption",
        "incident response", "vulnerability assessment", "ethical hacking", "siem"
    ]
}

MODEL_NAME = "all-MiniLM-L6-v2"
OUTPUT_CSV = "rankedResumes.csv"
RESUME_FOLDER = "resumes"

print("Loading model for API and script...")
MODEL = SentenceTransformer(MODEL_NAME)
print("Model loaded successfully.")

# ==============================
# 🔍 Utility & Helper Functions
# ==============================
def extractTextFromPdf(pdfPath: str) -> str:
    text = ""
    with pdfplumber.open(pdfPath) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def cleanText(text: str) -> str:
    text = text.replace("\n", " ").lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def detect_domain(text: str) -> str:
    """Detects the most relevant job domain from JD text."""
    text = text.lower()
    scores = {domain: sum(kw in text for kw in skills) for domain, skills in DOMAIN_SKILLS.items()}
    detected = max(scores, key=scores.get)
    return detected

def extractSkills(text: str, domain: str) -> list:
    """Extracts domain-specific skills mentioned in the text."""
    skillset = DOMAIN_SKILLS.get(domain, [])
    return [skill for skill in skillset if skill in text]

def estimateExperienceYears(text: str) -> float:
    """
    Estimates total years of experience from resume text.
    1️⃣ If 'X years' pattern is found → uses that number.
    2️⃣ Otherwise → infers experience from earliest & latest years mentioned.
    3️⃣ Handles current year automatically if 'current' or 'present' is found.
    """
    # Step 1: Try explicit "X years" mentions
    matches = re.findall(r"(\d+)\+?\s*years?", text.lower())
    if matches:
        return float(max(map(int, matches)))

    # Step 2: Infer from timeline years in resume
    year_matches = re.findall(r"(19|20)\d{2}", text)
    if len(year_matches) >= 2:
        years = sorted(map(int, year_matches))
        # Detect "current" or "present"
        if re.search(r"\b(current|present|today)\b", text.lower()):
            current_year = 2025
            years.append(current_year)
        exp = years[-1] - years[0]
        # Cap unreasonable values (like old graduation years)
        if exp > 50:
            exp = 15.0
        return float(exp)

    return 0.0


# ==============================
# 🧠 Resume Ranking Logic
# ==============================
def rankResumes(pdfFolder: str, jobDescription: str, topK: int = 5):
    domain = detect_domain(jobDescription)
    jdEmb = MODEL.encode(jobDescription, convert_to_tensor=True)
    jdSkills = extractSkills(jobDescription.lower(), domain)

    results = []
    for file in tqdm(os.listdir(pdfFolder), desc="Processing local resumes"):
        if not file.endswith(".pdf"):
            continue
        pdfPath = os.path.join(pdfFolder, file)
        text = extractTextFromPdf(pdfPath)
        clean = cleanText(text)
        if not clean:
            continue
        emb = MODEL.encode(clean, convert_to_tensor=True)
        sim = util.cos_sim(jdEmb, emb).item()
        foundSkills = extractSkills(clean, domain)
        expYears = estimateExperienceYears(clean)

        skillScore = len(set(foundSkills).intersection(jdSkills)) / (len(jdSkills) + 1e-5)
        expNorm = min(expYears / 10.0, 1.0)
        totalScore = 0.4 * skillScore + 0.4 * sim + 0.2 * expNorm

        results.append({
            "file": file,
            "semanticSimilarity": round(sim, 3),
            "skillsMatched": ", ".join(foundSkills),
            "experienceYears": expYears,
            "totalScore": round(totalScore, 3),
            "domain": domain
        })

    results.sort(key=lambda x: x["totalScore"], reverse=True)
    return results[:topK]

# ==============================
# 💾 CSV Saver
# ==============================
def saveToCsv(results, filename=OUTPUT_CSV):
    fieldnames = ["file", "domain", "semanticSimilarity", "skillsMatched", "experienceYears", "totalScore"]
    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n✅ Results saved to: {os.path.abspath(filename)}")

# ==============================
# ⚙️ Single Resume Analyzer API
# ==============================
def analyze_single_resume(job_description, resume_file):
    jd_clean = cleanText(job_description)
    domain = detect_domain(jd_clean)
    jd_skills = extractSkills(jd_clean, domain)
    jd_emb = MODEL.encode(jd_clean, convert_to_tensor=True)

    text = ""
    with pdfplumber.open(io.BytesIO(resume_file.read())) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    
    if not text:
        raise ValueError("Could not extract text from resume.")

    clean_resume_text = cleanText(text)
    resume_emb = MODEL.encode(clean_resume_text, convert_to_tensor=True)
    
    sim = util.cos_sim(jd_emb, resume_emb).item()
    found_skills = extractSkills(clean_resume_text, domain)
    exp_years = estimateExperienceYears(clean_resume_text)
    
    skill_score = len(set(found_skills).intersection(jd_skills)) / (len(jd_skills) + 1e-9)
    exp_norm = min(exp_years / 10.0, 1.0)
    total_score = 0.4 * skill_score + 0.4 * sim + 0.2 * exp_norm
    
    selection_status = "Selected" if total_score > 0.60 else "Not a Strong Fit"

    return {
        "selectionStatus": selection_status,
        "detectedDomain": domain,
        "fileName": resume_file.filename,
        "totalScore": round(total_score, 3),
        "semanticSimilarity": round(sim, 3),
        "experienceYears": exp_years,
        "skillsMatched": list(set(found_skills).intersection(jd_skills)),
        "totalSkillsRequired": jd_skills
    }

# ==============================
# 🌐 Flask API Route
# ==============================
@app.route('/analyze', methods=['POST'])
def analyze_route():
    if 'resume' not in request.files or 'jobDescription' not in request.form:
        return jsonify({"error": "Missing resume file or job description"}), 400
    
    try:
        result = analyze_single_resume(request.form['jobDescription'], request.files['resume'])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ==============================
# 🧭 Local Script Execution
# ==============================
if __name__ == '__main__':
    print("--- Running Enhanced ATS Script ---")
    
    os.makedirs(RESUME_FOLDER, exist_ok=True)
    print("Place all your PDF resumes (or a ZIP) inside the folder:", RESUME_FOLDER)

    for filename in os.listdir(RESUME_FOLDER):
        if filename.endswith(".zip"):
            zip_path = os.path.join(RESUME_FOLDER, filename)
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(RESUME_FOLDER)
            print(f"Extracted ZIP: {filename}")

    print(f"\n📂 Resumes in folder: {os.listdir(RESUME_FOLDER)}")

    jobDescription = """
    We are hiring a Data Scientist with 3+ years of experience in Python, Pandas, Scikit-learn,
    and deep learning (TensorFlow/PyTorch). Must have strong SQL and cloud experience (AWS/GCP).
    """

    ranked = rankResumes(RESUME_FOLDER, jobDescription, topK=10)

    print("\n🏆 Top Candidates (from local folder):\n")
    for r in ranked:
        print(f"{r['file']} | Domain={r['domain']} | Score={r['totalScore']} | "
              f"Sim={r['semanticSimilarity']} | Exp={r['experienceYears']} yrs | Skills={r['skillsMatched']}")

    saveToCsv(ranked)

    print("\n--- Starting Flask API Server ---")
    print("API is available at http://127.0.0.1:5001/analyze")
    app.run(debug=True, port=5001)
