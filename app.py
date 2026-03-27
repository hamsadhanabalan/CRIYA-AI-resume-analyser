import streamlit as st
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.markdown("""
<style>
body {
    background-color: #0f0c29;
}

.main {
    background-color: #0f0c29;
}

h1, h2, h3 {
    color: #ffffff;
}

.card {
    background-color: #302b63;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.4);
}

.highlight {
    color: #ff4ecd;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)
from openai import OpenAI

client = OpenAI(api_key="OPENAI_API_KEY")

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    
    for page in reader.pages:
        text += page.extract_text()
    
    return text

def find_matched_skills(resume_text, skills_list):
    resume_text = resume_text.lower()
    matched = []
    
    for skill in skills_list:
        if skill.lower() in resume_text:
            matched.append(skill)
    
    return matched


def calculate_similarity(resume_text, job_desc):
    documents = [resume_text, job_desc]
    
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(documents)
    
    similarity = cosine_similarity(vectors[0], vectors[1])
    
    return similarity[0][0]
def generate_suggestions(score, missing_skills):
    suggestions = []

    if score < 0.5:
        suggestions.append("Your resume has low relevance. Try tailoring it to the job description.")

    if len(missing_skills) > 0:
        suggestions.append(f"Consider adding these skills: {', '.join(missing_skills)}")

    if score > 0.7:
        suggestions.append("Good match! Try improving project descriptions and achievements.")

    if score < 0.3:
        suggestions.append("Add more relevant projects and technical skills.")

    return suggestions

def get_ai_feedback(resume_text, job_desc):
    prompt = f"""
    You are an expert resume reviewer.

    Analyze the following resume and job description.

    Resume:
    {resume_text}

    Job Description:
    {job_desc}

    Give:
    1. Strengths
    2. Weaknesses
    3. Suggestions to improve
    4. Missing keywords
    Keep it concise.
    """

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5
    )

    return response.choices[0].message.content

def find_missing_skills(resume_text, skills_list):
    resume_text = resume_text.lower()
    missing = []
    
    for skill in skills_list:
        if skill.lower() not in resume_text:
            missing.append(skill)
    
    return missing

st.title("🚀 AI Resume Analyzer")

col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader("📄 Upload Resume", type=["pdf"])

with col2:
    job_desc = st.text_area("🧾 Job Description")

if uploaded_file and job_desc:
    resume_text = extract_text_from_pdf(uploaded_file)
    
    score = calculate_similarity(resume_text, job_desc)

    skills = ["python", "machine learning", "sql", "data analysis", "java", "html", "css"]

    missing_skills = find_missing_skills(resume_text, skills)
    matched_skills = find_matched_skills(resume_text, skills)

    suggestions = generate_suggestions(score, missing_skills)

    # 📊 Score Card
    st.markdown(f"""
    <div class="card">
        <h2>📊 Match Score</h2>
        <p class="highlight">{round(score * 100, 2)}%</p>
    </div>
    """, unsafe_allow_html=True)

    # Columns for skills
    col3, col4 = st.columns(2)

    with col3:
        st.markdown(f"""
        <div class="card">
            <h3>✅ Matched Skills</h3>
            <p>{', '.join(matched_skills) if matched_skills else "None"}</p>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="card">
            <h3>❌ Missing Skills</h3>
            <p>{', '.join(missing_skills) if missing_skills else "None"}</p>
        </div>
        """, unsafe_allow_html=True)

    # Suggestions
    st.markdown(f"""
    <div class="card">
        <h3>💡 Suggestions</h3>
        <ul>
            {''.join(f'<li>{s}</li>' for s in suggestions)}
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # 🤖 AI Button
    if st.button("Get AI Feedback 🤖"):
        with st.spinner("Analyzing..."):
            feedback = get_ai_feedback(resume_text, job_desc)

            st.markdown(f"""
            <div class="card">
                <h3>🤖 AI Feedback</h3>
                <p>{feedback}</p>
            </div>
            """, unsafe_allow_html=True)