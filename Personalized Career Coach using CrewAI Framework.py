# Personalized Career Coach - Full CrewAI Project (Self-Contained Version)

import os
from dotenv import load_dotenv

load_dotenv()  # ✅ Loads .env variables into environment

from crewai import Agent, Task, Crew
from crewai.tools import tool

# ==========================
# TOOL DEFINITIONS
# ==========================

@tool
def parse_resume(resume_text: str) -> dict:
    """Parses resume text to extract skills, education, and experience."""
    import re
    skills = re.findall(r"(Python|Java|React|Node\.js|AWS|Docker|SQL|JavaScript|HTML|CSS)", resume_text, re.IGNORECASE)
    education = re.findall(r"(B\.Tech|BSc|MSc|PhD|Bachelor|Master)", resume_text, re.IGNORECASE)
    experience = re.findall(r"\b\d{4} - \d{4}|\d+ years\b", resume_text)
    return {
        "skills": list(set([s.lower() for s in skills])),
        "education": list(set([e.lower() for e in education])),
        "experience": experience,
        "raw_text": resume_text[:1000]
    }

@tool
def skill_matcher(parsed_resume: dict) -> dict:
    """Matches resume skills with required skills and identifies missing ones."""
    required_skills = ["python", "aws", "docker", "system design", "sql"]
    resume_skills = parsed_resume.get("skills", [])
    missing = list(set(required_skills) - set(resume_skills))
    matched = list(set(resume_skills) & set(required_skills))
    return {
        "matched_skills": matched,
        "missing_skills": missing
    }

@tool
def job_market_scanner(skill_data: dict) -> dict:
    """Scans job market and suggests roles based on matched skills."""
    trending_roles = [
        {"title": "Backend Developer", "skills": ["python", "docker", "sql"], "salary": "₹10-15 LPA"},
        {"title": "DevOps Engineer", "skills": ["aws", "docker"], "salary": "₹12-18 LPA"}
    ]
    return {
        "suggested_roles": trending_roles,
        "matched_for_roles": [r for r in trending_roles if any(skill in r["skills"] for skill in skill_data["matched_skills"])]
    }

@tool
def course_recommender(data: dict) -> dict:
    """Recommends courses for missing skills."""
    missing = data.get("missing_skills", [])
    recommendations = []
    for skill in missing:
        recommendations.append({
            "skill": skill,
            "course": f"Learn {skill.title()} on Coursera",
            "link": f"https://www.coursera.org/search?query={skill}"
        })
    return {"courses": recommendations}

# ==========================
# AGENTS
# ==========================

resume_analyzer = Agent(
    name="Resume Analyzer",
    role="Resume Analysis Specialist",
    goal="Extract key skills, experience, education, and certifications from resumes",
    backstory="Expert in NLP and resume parsing using advanced entity recognition techniques.",
    tools=[parse_resume],
    verbose=True
)

skill_matcher_agent = Agent(
    name="Skill Matcher",
    role="Skill Gap Evaluator",
    goal="Compare user skills to market requirements and identify gaps",
    backstory="Experienced in mapping professional skills to industry requirements using similarity models.",
    tools=[skill_matcher],
    verbose=True
)

job_scanner = Agent(
    name="Job Market Scanner",
    role="Real-time Job Market Analyst",
    goal="Find trending jobs, required skills, and salary trends",
    backstory="Keeps track of real-time job boards and aggregates data for actionable insights.",
    tools=[job_market_scanner],
    verbose=True
)

career_recommender = Agent(
    name="Career Recommendation Engine",
    role="Career Path Strategist",
    goal="Suggest job roles and learning paths based on profile analysis",
    backstory="Synthesizes resume, skills, and job data to create personalized career plans.",
    tools=[course_recommender],
    verbose=True
)

task1 = Task(
    description="Parse and extract key resume elements",
    expected_output="Structured profile: skills, experience, education",
    agent=resume_analyzer,
    
)

task2 = Task(
    description="Identify skill gaps by comparing resume with top job roles",
    expected_output="Report of existing skills and missing competencies",
    agent=skill_matcher_agent,
    
)

task3 = Task(
    description="Scan job market for trending roles, skill requirements, and salary ranges",
    expected_output="Job trends report by role and region",
    agent=job_scanner,
    
)

task4 = Task(
    description="Recommend ideal job roles and a course roadmap",
    expected_output="Personalized job titles, certifications, and 3/6/12-month learning plan",
    agent=career_recommender,
    
)

career_crew = Crew(
    agents=[resume_analyzer, skill_matcher_agent, job_scanner, career_recommender],
    tasks=[task1, task2, task3, task4],
    verbose=True,
    process="sequential",  # optional but useful
    input={"resume_text": "B.Tech in Computer Science with 2 years experience in Python, AWS, and Docker projects."}
)

# ==========================
# EXECUTION
# ==========================

if __name__ == '__main__':
    result = career_crew.kickoff()
    print("\n===== Final Output =====")
    print(result)
