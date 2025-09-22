from sentence_transformers import SentenceTransformer, util, CrossEncoder
import re

def main(job):
    resume_text = """KANDICE LOUDOR
    DATA SCIENTIST
    
    CONTACT
    k.loudor@email.com
    (123) 456-7890
    Mount Laurel, NJ
    LinkedIn
    GitHub
    
    EDUCATION
    B.S.
    Statistics
    Rutgers University
    September 2011 - April 2015
    New Brunswick, NJ
    
    SKILLS
    Python (NumPy, Pandas, Scikit-learn, Keras, Flask)
    SQL (MySQL, Postgres)
    Git
    Time Series Forecasting
    Productionizing Models
    Recommendation Engines
    Customer Segmentation
    AWS
    
    WORK EXPERIENCE
    Data Scientist
    Grubhub
    June 2018 - current / Princeton, NJ
    - Deployed a recommendation engine to production to conditionally recommend other menu items based on past order history, increasing average order size by 7%
    - Implemented advanced time series forecasting techniques to predict surge in orders, lowering customer wait by 10 minutes
    - Designed a model in a pilot to increase incentives for drivers during peak hours, increasing driver availability by 22%
    - Led a team of 3 data scientists to model the ordering process 5 unique ways, reported results, and made recommendations to increase order output by 9%
    
    Data Scientist
    Spectrix Analytical Services
    March 2016 - June 2018 / Princeton, NJ
    - Built a customer attrition random forest model that improved monthly retention by 12 basis points for clients likely to opt-out by providing relevant features
    - Coordinated with the product and marketing teams to determine what kind of client interactions resulted in maximized service opt-ins, increasing conversions by 18%
    - Partnered with product team to create a production recommendation engine in Python that improved the length on-page for users with $225K in incremental annual revenue
    - Compiled and analyzed data surrounding the prototypes for a prosthesis, which saved over $1M in its creation
    
    Entry-Level Data Analyst
    Avenica
    April 2015 - March 2016 / Mount Laurel, NJ
    - Collaborated with product managers to perform cohort analysis that identified an opportunity to reduce pricing by 21% for a segment of users to boost yearly revenue by $560,000
    - Constructed operational reporting in Tableau to improve scheduling contractors, saving $90,000 in the annual budget
    - Implemented a long-term pricing experiment that improved customer lifetime value by 23%
    - Ran, submitted, and reported on monthly client enrollments, services opted in for, and the employees assigned to clients"""

    # -----------------------------
    # Extract SKILLS
    # -----------------------------
    skills_match = re.search(r"SKILLS\s*(.*?)\s*WORK EXPERIENCE", resume_text, re.DOTALL | re.IGNORECASE)
    skills_text = skills_match.group(1).strip() if skills_match else ""

    # -----------------------------
    # Extract top bullets from WORK EXPERIENCE
    # -----------------------------
    work_match = re.search(r"WORK EXPERIENCE\s*(.*)", resume_text, re.DOTALL | re.IGNORECASE)
    work_text = work_match.group(1).strip() if work_match else ""

    # Extract only lines starting with '-' (bullet points)
    bullet_points = re.findall(r"-\s*(.*)", work_text)

    # Optional: take top 8–10 bullets to avoid extra noise
    top_bullets = bullet_points[:10]

    # -----------------------------
    # Build focused text
    # -----------------------------
    # Repeat skills 5x to weight them higher
    focused_text = (skills_text + ". ") * 5 + ". ".join(top_bullets)

    # Simple sentence split (based on periods)
    resume_sentences = [s.strip() for s in focused_text.replace("\n", ". ").split(".") if s]

    # -----------------------------
    # Job posting
    # -----------------------------
    job_posting = job

    # -----------------------------
    # Load model and encode
    # -----------------------------
    model = SentenceTransformer('all-MiniLM-L6-v2')

    resume_embeddings = model.encode(resume_sentences, convert_to_tensor=True)
    job_sentences = job_posting.split('\n')
    job_embedding = model.encode(job_sentences, convert_to_tensor=True)

    # -----------------------------
    # Compute cosine similarity
    # -----------------------------
    scores = util.cos_sim(resume_embeddings, job_embedding)

    import numpy as np

    scores = np.array(scores)   # list of logits from CrossEncoder
    # Min-max scaling to 0-1
    scores_normalized = (scores - scores.min()) / (scores.max() - scores.min())
    biased_scores = np.where(
        scores_normalized > 0.5,
        0.5 + ((scores_normalized - 0.5) ** 1.5),  # exponent >1
        scores_normalized
    )
    resume_line_max = biased_scores.max(axis=1)  # max per resume line
    max_score_overall = resume_line_max.mean()  # mean of line-max scores

    print(f"Mean of max per resume line: {max_score_overall:.2f}")
    # Take mean or max of biased scores
    max_score = biased_scores.mean()
    print(f"Normalized max similarity: {max_score:.2f}")

    top_k = (len(resume_sentences)+len(job_sentences))//2
    biased_scores = biased_scores.flatten()
    top_biased_scores = np.sort(biased_scores)[-top_k:]
    final_score_topk = top_biased_scores.mean()
    print(f"Top-{top_k} biased similarity: {final_score_topk:.2f}")
    combined_score = 0.5 * max_score + 0.5 * final_score_topk  # simple average
    threshold = 0.45

    if combined_score > threshold:
        return True
    return False


# List of job files and their labels
jobs = [
    ("data science job", "Data science"),
    ("data analyst intern", "Data analyst"),
    ("dog walker job", "Dog walker"),
    ("cyber sec job", "Cyber sec"),
    ("SEO intern", "SEO")
]

for filename, label in jobs:
    with open(filename, 'r', encoding='utf-8') as f:
        job_text = f.read()
    if main(job_text):
        print(f"{label} position is a match")
