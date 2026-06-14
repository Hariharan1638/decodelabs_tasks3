"""
Tech Stack Recommender — DecodeLabs Project 3
Content-Based Filtering using TF-IDF + Cosine Similarity
"""

import math

# ─────────────────────────────────────────────
#  DATASET  (job roles as "items")
# ─────────────────────────────────────────────
JOB_ROLES = [
    {
        "title": "Data Scientist",
        "skills": ["python", "machine learning", "sql", "statistics",
                   "data analysis", "tensorflow", "pandas", "numpy"]
    },
    {
        "title": "DevOps Engineer",
        "skills": ["aws", "docker", "kubernetes", "ci/cd",
                   "linux", "automation", "cloud", "git"]
    },
    {
        "title": "Backend Developer",
        "skills": ["python", "java", "sql", "apis",
                   "databases", "git", "node.js", "rest"]
    },
    {
        "title": "Frontend Developer",
        "skills": ["html", "css", "javascript", "react",
                   "ui/ux", "figma", "typescript", "git"]
    },
    {
        "title": "ML Engineer",
        "skills": ["python", "machine learning", "tensorflow", "pytorch",
                   "deep learning", "data pipelines", "mlops", "numpy"]
    },
    {
        "title": "Cloud Architect",
        "skills": ["aws", "azure", "cloud", "networking",
                   "security", "automation", "docker", "terraform"]
    },
    {
        "title": "Data Engineer",
        "skills": ["python", "sql", "spark", "hadoop",
                   "data pipelines", "aws", "kafka", "databases"]
    },
    {
        "title": "Cybersecurity Analyst",
        "skills": ["networking", "security", "linux", "ethical hacking",
                   "firewalls", "python", "risk analysis", "encryption"]
    },
    {
        "title": "AI Research Scientist",
        "skills": ["machine learning", "deep learning", "python", "mathematics",
                   "statistics", "pytorch", "research", "nlp"]
    },
    {
        "title": "Full Stack Developer",
        "skills": ["python", "javascript", "react", "sql",
                   "html", "css", "git", "apis"]
    },
]


# ─────────────────────────────────────────────
#  STEP 1 — BUILD VOCABULARY
# ─────────────────────────────────────────────
def build_vocabulary(job_roles):
    vocab = set()
    for role in job_roles:
        for skill in role["skills"]:
            vocab.add(skill.lower())
    return sorted(vocab)


# ─────────────────────────────────────────────
#  STEP 2 — TF-IDF VECTORISATION
# ─────────────────────────────────────────────
def compute_tf(skills, vocab):
    total = len(skills)
    tf = {}
    for term in vocab:
        count = skills.count(term)
        tf[term] = count / total if total > 0 else 0
    return tf


def compute_idf(job_roles, vocab):
    N = len(job_roles)
    idf = {}
    for term in vocab:
        docs_with_term = sum(
            1 for role in job_roles if term in role["skills"]
        )
        idf[term] = math.log(N / (1 + docs_with_term))
    return idf


def vectorise(skills, vocab, idf):
    tf = compute_tf([s.lower() for s in skills], vocab)
    return [tf[term] * idf[term] for term in vocab]


# ─────────────────────────────────────────────
#  STEP 3 — COSINE SIMILARITY
# ─────────────────────────────────────────────
def cosine_similarity(vec_a, vec_b):
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    magnitude_a = math.sqrt(sum(a ** 2 for a in vec_a))
    magnitude_b = math.sqrt(sum(b ** 2 for b in vec_b))
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0
    return dot_product / (magnitude_a * magnitude_b)


# ─────────────────────────────────────────────
#  STEP 4 — RANKING PIPELINE
# ─────────────────────────────────────────────
def recommend(user_skills, job_roles, top_n=3):
    vocab = build_vocabulary(job_roles)
    idf   = compute_idf(job_roles, vocab)

    # Vectorise user profile
    user_vector = vectorise(user_skills, vocab, idf)

    # Score every job role
    scored = []
    for role in job_roles:
        role_vector = vectorise(role["skills"], vocab, idf)
        score = cosine_similarity(user_vector, role_vector)
        scored.append((role["title"], round(score, 4)))

    # Sort descending and return Top-N
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]


# ─────────────────────────────────────────────
#  MAIN — USER INTERACTION
# ─────────────────────────────────────────────
def main():
    print("\n" + "=" * 50)
    print("   🤖  Tech Stack Recommender  |  DecodeLabs")
    print("=" * 50)
    print("\nEnter at least 3 skills you know or want to learn.")
    print("(Example: python, machine learning, sql)\n")

    raw = input("Your skills (comma-separated): ")
    user_skills = [s.strip().lower() for s in raw.split(",") if s.strip()]

    if len(user_skills) < 3:
        print("\n⚠️  Please enter at least 3 skills. Try again.")
        return

    print(f"\n✅  Skills received: {user_skills}")
    print("\n🔍  Running similarity engine...\n")

    results = recommend(user_skills, JOB_ROLES, top_n=3)

    print("─" * 50)
    print("   🏆  TOP 3 RECOMMENDED CAREER PATHS")
    print("─" * 50)
    for rank, (title, score) in enumerate(results, 1):
        bar = "█" * int(score * 20)
        print(f"  {rank}. {title:<25} Score: {score:.4f}  {bar}")
    print("─" * 50)
    print("\n💡  Tip: The closer the score is to 1.0, the better the match!")
    print()


if __name__ == "__main__":
    main()
