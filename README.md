# 🧠 AI-Powered ATS Resume Analyzer (Level 2 Hybrid ATS)

This project is an **AI-based Applicant Tracking System (ATS)** that evaluates and ranks resumes against any job description.  
It uses **semantic embeddings (SBERT)**, **skill analysis**, and **experience detection** to calculate a candidate’s overall match score — similar to modern HR screening systems.

---

## 🚀 Features

✅ **Semantic JD–Resume Comparison** — Understands meaning, not just keywords  
✅ **Automatic Domain Detection** — Data Science, Web Dev, Cybersecurity, HR, Finance, etc.  
✅ **Dynamic Skill Extraction** — Based on detected job domain  
✅ **Smart Experience Detection** — Works even if “years of experience” isn’t explicitly written  
✅ **Weighted Scoring System** — Combines semantic, skill, and experience metrics  
✅ **Frontend Interface** — Built with TailwindCSS + JavaScript for real-time analysis  
✅ **REST API Backend** — Powered by Flask  
✅ **CSV Ranking Output** — HR can view top candidates easily  

---

## ⚙️ How It Works

1️⃣ **User/HR inputs** a Job Description (JD) and uploads a Resume PDF.  
2️⃣ The **JD text** is converted into an embedding using **SentenceTransformer (SBERT)**.  
3️⃣ The **resume** is parsed using `pdfplumber`, cleaned, and converted into embeddings.  
4️⃣ The system calculates:
   - **Semantic similarity** between JD and resume
   - **Skill overlap score** based on detected domain
   - **Experience years** (from phrases or job timelines)
5️⃣ A **Total Score** is computed as:
6️⃣ The ATS then classifies the resume as **Selected** or **Not a Strong Fit**,  
and the results are shown in an elegant UI or saved as a CSV.

---

## 🧠 ATS Intelligence Level

This system implements a **Level 2 Hybrid ATS**, combining semantic and rule-based intelligence:

| Level | Description |
|--------|--------------|
| Level 1 | Keyword-based ATS (basic text match) |
| **Level 2** | **Hybrid (Semantic + Skill + Experience scoring)** ✅ |
| Level 3 | LLM/AI-driven reasoning-based ATS (future upgrade path) |

---

## 🧩 Tech Stack

| Component | Technology Used |
|------------|-----------------|
| **Frontend** | HTML, TailwindCSS, JavaScript |
| **Backend** | Flask (Python) |
| **Model** | SentenceTransformer (`all-MiniLM-L6-v2`) |
| **Libraries** | pdfplumber, torch, tqdm, flask-cors |
| **Output** | Ranked CSV file + JSON API response |

---

## 📊 Example API Output

```json
{
"selectionStatus": "Selected",
"detectedDomain": "cybersecurity",
"fileName": "resume.pdf",
"totalScore": 0.82,
"semanticSimilarity": 0.78,
"experienceYears": 10,
"skillsMatched": ["network security", "penetration testing"],
"totalSkillsRequired": ["firewalls", "encryption", "incident response"]
}
