import re
import numpy as np
from sentence_transformers import CrossEncoder
from itertools import product


class ResumeJobMatcher:
    """
    A sophisticated tool to analyze the similarity between a resume and a job posting.

    This class uses a CrossEncoder model to perform nuanced semantic comparisons
    between parsed sections of a resume (skills, work experience) and a job
    posting (requirements, responsibilities).
    """

    def __init__(self, resume_text, job_posting_text, model_name='cross-encoder/ms-marco-MiniLM-L-6-v2'):
        """
        Initializes the matcher with resume and job posting texts, and loads the ML model.
        """
        self.resume_text = resume_text
        self.job_posting_text = job_posting_text
        try:
            self.cross_encoder = CrossEncoder(model_name)
            print("✅ Model loaded successfully.")
        except Exception as e:
            print(f"🚨 Error loading model: {e}")
            self.cross_encoder = None

    def _extract_section(self, text, start_keyword, end_keywords=None):
        """
        A robust helper to extract a text section between a start keyword and one of
        several possible end keywords.
        """
        end_pattern = ""
        if end_keywords:
            # Create a regex pattern that looks ahead for any of the end keywords.
            # The case-insensitivity is handled by the re.IGNORECASE flag in re.search.
            end_pattern = f"(?=\\n(?:{'|'.join(map(re.escape, end_keywords))}))"

        # The (?i) flag is removed from the pattern string.
        pattern = f"{start_keyword}(.*?){end_pattern}"

        # re.IGNORECASE flag is added here to handle case-insensitivity for the whole pattern.
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else ""

    def _normalize_score(self, score):
        """
        Normalizes a raw logit score from the CrossEncoder to a 0-1 range (percentage).
        Uses the sigmoid function.
        """
        return 1 / (1 + np.exp(-score))

    def _parse_resume(self):
        """
        Parses the resume to extract skills and work experience bullet points.
        """
        # Define keywords that typically follow the SKILLS section
        skills_end_keywords = ["WORK EXPERIENCE", "EXPERIENCE", "EDUCATION", "PROJECTS"]
        skills_text = self._extract_section(self.resume_text, "SKILLS", skills_end_keywords)

        # Define keywords that typically follow the WORK EXPERIENCE section
        experience_end_keywords = ["EDUCATION", "PROJECTS", "CERTIFICATIONS"]
        experience_text = self._extract_section(self.resume_text, "(?:WORK )?EXPERIENCE", experience_end_keywords)

        # Granularly split skills text by commas, newlines, and parentheses
        skills_text = re.sub(r'[()]', ',', skills_text)
        skills = list(set(s.strip() for s in re.split(r'[\n,]', skills_text) if s.strip()))

        # Extract individual bullet points from work experience
        experience_bullets = [b.strip() for b in re.findall(r"-\s*(.*)", experience_text)]

        return {"skills": skills, "experience": experience_bullets}

    def _parse_job_posting(self):
        """
        Parses the job posting to extract requirements and responsibilities.
        Adapts to different formats (e.g., with or without a 'Requirements' section).
        """
        # Define keywords that can follow a requirements/description section
        req_end_keywords = ["RESPONSIBILITIES", "WHAT YOU'LL DO", "KEY RESPONSIBILITIES", "WHAT WE OFFER"]

        # Check if a dedicated 'Requirements' section exists
        if re.search(r"requirements:", self.job_posting_text, re.IGNORECASE):
            requirements_text = self._extract_section(self.job_posting_text, "Requirements:", req_end_keywords)
            requirements_text = re.sub(r'[()]', ',', requirements_text)
            requirements = list(set(req.strip() for req in re.split(r'[\n,]', requirements_text) if req.strip()))
        else:
            # If not, use the initial 'Job Description' paragraph as the source of requirements
            description_text = self._extract_section(self.job_posting_text, "Job Description", req_end_keywords)
            # For prose, splitting by sentence is more effective
            requirements = list(set(req.strip() for req in re.split(r'(?<=[.?!])\s+', description_text) if req.strip()))

        # Define keywords that can follow the responsibilities section
        resp_end_keywords = ["QUALIFICATIONS", "SKILLS", "HIRING PROCESS", "WHAT WE OFFER"]
        responsibilities_text = self._extract_section(self.job_posting_text, "(?:Key )?Responsibilities:",
                                                      resp_end_keywords)
        responsibilities = [resp.strip() for resp in responsibilities_text.split('\n') if resp.strip()]

        return {"requirements": requirements, "responsibilities": responsibilities}

    def _calculate_section_similarity(self, resume_items, job_items):
        """
        Calculates an advanced similarity score between a list of resume items and job items.

        For each resume item, it finds the best matching job item and averages these best scores.
        This better reflects how a recruiter would evaluate the content.
        """
        if not resume_items or not job_items:
            return 0.0

        # Create all possible pairs for comparison
        sentence_pairs = list(product(resume_items, job_items))
        scores = self.cross_encoder.predict(sentence_pairs)

        # Reshape scores into a matrix: rows=resume_items, cols=job_items
        score_matrix = np.array(scores).reshape(len(resume_items), len(job_items))

        # For each resume item (row), find the highest score (best match)
        best_scores = score_matrix.max(axis=1)

        # The final score is the average of these best scores
        average_best_score = np.mean(best_scores)

        print(f"    - Comparing {len(resume_items)} resume items with {len(job_items)} job items.")
        print(f"    - Average of best matches: {average_best_score:.2f}")

        return average_best_score

    def analyze(self, weights=None):
        """
        Performs the full analysis and returns a detailed report.
        """
        if not self.cross_encoder:
            return {"error": "Model not loaded. Cannot perform analysis."}

        if weights is None:
            weights = {'skills': 0.6, 'experience': 0.4}

        print("\nParsing documents...")
        resume_data = self._parse_resume()
        job_data = self._parse_job_posting()

        print(f"  - Found {len(resume_data['skills'])} skills in resume.")
        print(f"  - Found {len(resume_data['experience'])} experience bullets in resume.")
        print(f"  - Found {len(job_data['requirements'])} requirements in job posting.")
        print(f"  - Found {len(job_data['responsibilities'])} responsibilities in job posting.")

        print("\nCalculating similarity scores...")
        raw_skills_score = self._calculate_section_similarity(resume_data['skills'], job_data['requirements'])
        raw_experience_score = self._calculate_section_similarity(resume_data['experience'],
                                                                  job_data['responsibilities'])

        norm_skills_score = self._normalize_score(raw_skills_score)
        norm_experience_score = self._normalize_score(raw_experience_score)

        weighted_score = (norm_skills_score * weights['skills'] + norm_experience_score * weights['experience'])

        return {
            "overall_score": f"{weighted_score:.2%}",
            "details": {
                "skills_match": f"{norm_skills_score:.2%}",
                "experience_match": f"{norm_experience_score:.2%}"
            },
            "raw_scores": {
                "skills_raw": f"{raw_skills_score:.2f}",
                "experience_raw": f"{raw_experience_score:.2f}"
            },
            "parsing_counts": {
                "resume_skills": len(resume_data['skills']),
                "resume_experience_bullets": len(resume_data['experience']),
                "job_requirements": len(job_data['requirements']),
                "job_responsibilities": len(job_data['responsibilities'])
            }
        }


# -----------------------------
# Main Execution Block
# -----------------------------
if __name__ == "__main__":
    # --- Paste your resume and job posting here ---
    resume = """KANDICE LOUDOR
    DATA SCIENTIST

    CONTACT
    k.loudor@email.com
    (123) 456-7890
    Mount Laurel, NJ
    LinkedIn
    GitHub

    EDUCATION
    B.S. Statistics
    Rutgers University
    September 2011 - April 2015
    New Brunswick, NJ

    SKILLS
    Python (NumPy, Pandas, Scikit-learn, Keras, Flask)
    SQL (MySQL, Postgres), Git, Time Series Forecasting
    Productionizing Models, Recommendation Engines
    Customer Segmentation, AWS

    WORK EXPERIENCE
    Data Scientist
    Grubhub
    June 2018 - current / Princeton, NJ
    - Deployed a recommendation engine to production to conditionally recommend other menu items based on past order history, increasing average order size by 7%
    - Implemented advanced time series forecasting techniques to predict surge in orders, lowering customer wait by 10 minutes
    - Designed a model in a pilot to increase incentives for drivers during peak hours, increasing driver availability by 22%
    - Led a team of 3 data scientists to model the ordering process 5 unique ways, reported results, and made recommendations to increase order output by 9%
    """

    job_posting = """Job Description
    We are looking for a motivated and detail-oriented Data Analyst to join our team. This role offers an excellent opportunity to work with real-world data and contribute to meaningful projects. The ideal candidate should be pursuing a degree in Data Science, Statistics, or Computer Science, with strong analytical skills and familiarity with tools such as SQL, and Python or R. Experience with visualization platforms like Tableau or Power BI is a major plus.

    Responsibilities:
    - Collect, clean, and organize data from multiple sources.
    - Analyze datasets to identify patterns, trends, and actionable insights.
    - Build reports and dashboards to support business decisions.
    - Collaborate with different teams to provide data-driven solutions.
    """

    # --- Configuration ---
    # Adjust weights to prioritize skills or experience
    custom_weights = {
        'skills': 0.65,
        'experience': 0.35
    }

    # --- Run Analysis ---
    matcher = ResumeJobMatcher(resume, job_posting)
    results = matcher.analyze(weights=custom_weights)

    # --- Print Report ---
    if "error" not in results:
        print("\n" + "=" * 30)
        print("   RESUME MATCH REPORT")
        print("=" * 30)
        print(f"\n✨ Overall Match Score: {results['overall_score']}\n")
        print("--- Detailed Breakdown ---")
        for key, value in results['details'].items():
            print(f"  - {key.replace('_', ' ').title()}: {value}")
        print("\n--- Diagnostic Info ---")
        print("  Raw Model Scores (Higher is better):")
        for key, value in results['raw_scores'].items():
            print(f"    - {key.replace('_', ' ').title()}: {value}")
        print("\n  Items Parsed from Documents:")
        for key, value in results['parsing_counts'].items():
            print(f"    - {key.replace('_', ' ').title()}: {value}")
        print("\n" + "=" * 30)

