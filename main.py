import os
import re
from dotenv import load_dotenv
import gradio as gr
from groq import Groq
import matplotlib.pyplot as plt
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- LOAD ENV ----------------
load_dotenv()

SKILL_ALIASES = {
    # Programming Languages
    "python": ["python"],
    "java": ["java"],
    "c": ["c"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", ".net", "dotnet"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript", "ts"],
    "go": ["golang", "go lang"],
    "rust": ["rust"],
    "php": ["php"],
    "kotlin": ["kotlin"],
    "swift": ["swift"],
    "r": ["r programming", "r language"],
    "bash": ["bash", "shell", "shell scripting"],
    # Frontend & UI
    "html": ["html", "html5"],
    "css": ["css", "css3", "bootstrap", "tailwind", "tailwindcss"],
    "react": ["react", "reactjs", "react.js"],
    "nextjs": ["nextjs", "next.js"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vuejs", "vue.js"],
    "redux": ["redux", "redux toolkit"],
    # Backend & APIs
    "nodejs": ["node", "nodejs", "node.js"],
    "express": ["express", "expressjs", "express.js"],
    "django": ["django", "django rest framework", "drf"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "spring": ["spring", "spring boot"],
    "rest api": ["rest api", "rest apis", "restful", "restful api"],
    "graphql": ["graphql"],
    # Databases & Caching
    "sql": [
        "sql",
        "mysql",
        "postgresql",
        "postgres",
        "sqlite",
        "t-sql",
        "pl/sql",
    ],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "elasticsearch": ["elasticsearch", "elk"],
    # Cloud, DevOps & Version Control
    "aws": ["aws", "amazon web services", "ec2", "s3", "lambda"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "azure": ["azure", "microsoft azure"],
    "docker": ["docker", "dockerfile"],
    "kubernetes": ["kubernetes", "k8s"],
    "git": ["git", "github", "gitlab"],
    "ci/cd": ["ci/cd", "cicd", "github actions", "jenkins"],
    "linux": ["linux", "ubuntu", "unix"],
    "nginx": ["nginx"],
    # Data Science, ML & AI
    "machine learning": [
        "machine learning",
        "ml",
        "scikit-learn",
        "sklearn",
    ],
    "deep learning": [
        "deep learning",
        "dl",
        "neural networks",
        "cnn",
        "rnn",
        "lstm",
    ],
    "nlp": ["nlp", "natural language processing", "hugging face", "transformers"],
    "llm": [
        "llm",
        "llms",
        "large language models",
        "rag",
        "retrieval augmented generation",
        "langchain",
    ],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "matplotlib": ["matplotlib", "seaborn", "plotly"],
    "tensorflow": ["tensorflow", "keras"],
    "pytorch": ["pytorch", "torch"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    # Core CS & Engineering Fundamentals
    "dsa": [
        "dsa",
        "data structures",
        "algorithms",
        "data structures and algorithms",
    ],
    "oop": [
        "oop",
        "object oriented programming",
        "object-oriented programming",
    ],
    "system design": ["system design", "microservices", "distributed systems"],
    "testing": ["pytest", "unittest", "jest", "unit testing", "selenium"],
}


def get_groq_client():
  api_key = os.getenv("GROQ_API_KEY")
  return Groq(api_key=api_key) if api_key else None


def extract_text(file_path):
  if not file_path:
    return ""
  if file_path.lower().endswith(".pdf"):
    reader = PyPDF2.PdfReader(file_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()
  with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
    return f.read().strip()


def extract_skills(text):
  text_lower = text.lower()
  found = set()
  for canonical_skill, variants in SKILL_ALIASES.items():
    for variant in variants:
      pattern = r"(?<![a-z0-9+#.])" + re.escape(variant) + r"(?![a-z0-9+#.])"
      if re.search(pattern, text_lower):
        found.add(canonical_skill)
        break
  return found


def clean_for_tfidf(text):
  text = text.lower()
  text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
  return re.sub(r"\s+", " ", text).strip()


def calculate_similarity(resume_raw, job_raw):
  resume_skills = extract_skills(resume_raw)
  job_skills = extract_skills(job_raw)

  skill_score = (
      (len(resume_skills & job_skills) / len(job_skills)) * 100
      if job_skills
      else 0.0
  )

  resume_clean = clean_for_tfidf(resume_raw)
  job_clean = clean_for_tfidf(job_raw)

  try:
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([resume_clean, job_clean])
    tfidf_score = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]) * 100
  except ValueError:
    tfidf_score = 0.0

  final_score = round((0.75 * skill_score) + (0.25 * tfidf_score), 2)
  missing = sorted(job_skills - resume_skills)
  extra = sorted(resume_skills - job_skills)

  return (
      final_score,
      sorted(resume_skills),
      sorted(job_skills),
      missing,
      extra,
  )


def create_score_chart(score):
  fig, ax = plt.subplots(figsize=(6, 0.9))
  color = "#E53935" if score < 40 else ("#FB8C00" if score < 70 else "#4CAF50")
  ax.barh([0], [score], color=color)
  ax.set_xlim(0, 100)
  ax.set_yticks([])
  ax.set_title(f"Weighted Match Score: {score}%")
  plt.tight_layout()
  return fig


def analyze_resume(file_path, job_description, job_role):
  if not file_path:
    raise gr.Error("Please upload a resume (PDF or TXT) first.")
  if not job_description or not job_description.strip():
    raise gr.Error("Please paste a job description.")

  resume_text = extract_text(file_path)
  if not resume_text:
    raise gr.Error(
        "Could not extract text from the file. If it's a scanned PDF, convert"
        " it to a text-based PDF or TXT."
    )

  score, _, _, missing, extra = calculate_similarity(
      resume_text, job_description
  )
  fig = create_score_chart(score)

  status = (
      "🔴 Low Match"
      if score < 40
      else ("🟡 Medium Match" if score < 70 else "🟢 High Match")
  )
  score_summary = f"### 📊 Weighted Match Score: **{score}%** ({status})"
  missing_md = (
      "### ❌ Missing Target Skills\n"
      + (", ".join(missing) if missing else "None")
  )
  extra_md = (
      "### ✅ Extra / Bonus Skills\n" + (", ".join(extra) if extra else "None")
  )

  client = get_groq_client()
  if not client:
    ai_feedback = "⚠️ `GROQ_API_KEY` not found in environment / `.env` file."
    return score_summary, fig, missing_md, extra_md, ai_feedback

  prompt = f"""
Target Role: {job_role.strip() if job_role else "Not specified"}

Job Description:
{job_description}

Resume Text:
{resume_text}

Give concise, actionable feedback under these exact headings:
1. Overall Fit & ATS Readability
2. Top Strengths
3. Key Gaps & Missing Keywords
4. Actionable Improvements
5. Rewrite 3 Resume Bullet Points (strong action verbs + measurable impact placeholders)
"""

  try:
    response = client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a practical technical recruiter and resume coach."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=1600,
    )
    ai_feedback = response.choices[0].message.content
  except Exception as e:
    ai_feedback = f"❌ Groq API Error: {e}"

  return score_summary, fig, missing_md, extra_md, ai_feedback


# ---------------- GRADIO UI ----------------
with gr.Blocks(title="ResuMetric") as demo:
  gr.Markdown("# 📄 ResuMetric")

  with gr.Sidebar():
    gr.Markdown("## About")
    gr.Info(
        "This tool helps you:\n"
        "- Match resume with job description\n"
        "- Extract missing keywords\n"
        "- Improve resume using AI"
    )
    if os.getenv("GROQ_API_KEY"):
          gr.Markdown("✅ **Groq API Key:** Ready")
    else:
          gr.Markdown("⚠️ **Groq API Key:** Missing in `.env`")
          
    gr.Markdown("---")
         
    gr.Markdown("## How It Works")
    gr.Markdown(
        "1. Upload resume (`PDF` or `TXT`)\n"
        "2. Paste job description\n"
        "3. Click **Analyze Resume**\n"
        "4. Get ATS score + AI feedback"
          
    )    
    
    gr.Markdown("---")
    
    gr.Markdown("""
### 📌 About This App

**Problem Statement**
Job seekers often struggle to tell how well their resume matches a specific job description—and relying purely on AI for match scores can feel inconsistent or vague.

**How We Solve It**
* **Hybrid Scoring:** Combines skill-overlap analysis (`75%`) with TF-IDF text similarity (`25%`) using `scikit-learn` for a transparent, repeatable match score.
* **Visual Gap Breakdown:** Highlights matched, missing, and extra skills alongside a visual comparison chart.
* **Targeted AI Critique:** Sends the resume, job description, and computed skill gaps to Groq (`qwen/qwen3.8-27b`) for practical feedback and tailored bullet point suggestions.
""")
    
  
  with gr.Row():
    with gr.Column(scale=1):
      resume_input = gr.File(
          label="Upload Resume (PDF/TXT)",
          file_types=[".pdf", ".txt"],
          type="filepath",
      )
      role_input = gr.Textbox(
          label="Target Role (Optional)",
          placeholder="e.g., Backend Developer, Data Analyst",
      )
    with gr.Column(scale=2):
      jd_input = gr.Textbox(
          label="Paste Job Description",
          lines=9,
          placeholder="Paste the full job description here...",
      )

  analyze_btn = gr.Button("🚀 Analyze Resume", variant="primary")

  gr.Markdown("---")
  score_output = gr.Markdown()
  plot_output = gr.Plot(label="Match Score Bar")

  with gr.Row():
    missing_output = gr.Markdown()
    extra_output = gr.Markdown()

  gr.Markdown("## 🤖 AI Feedback")
  feedback_output = gr.Markdown()

  analyze_btn.click(
      fn=analyze_resume,
      inputs=[resume_input, jd_input, role_input],
      outputs=[
          score_output,
          plot_output,
          missing_output,
          extra_output,
          feedback_output,
      ],
  )

if __name__ == "__main__":
  demo.launch()