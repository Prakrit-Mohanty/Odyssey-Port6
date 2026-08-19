import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PDF_DIR = BASE_DIR / "data" / "raw_pdfs"
CHROMA_DIR = str(BASE_DIR / "data" / "chroma_db")

EMBEDDING_MODEL = "text-embedding-3-small"
GENERATION_MODEL = "gpt-4o-mini"

# 500-800 chars / 100-150 overlap (~15-20%): small enough for precise chunk-level
# retrieval, large enough that a chunk still carries surrounding context.
CHUNK_SIZE = 700
CHUNK_OVERLAP = 120

# Top-k per cascade stage (3.2): narrow hard at the document/section stages,
# widen slightly at the final chunk stage that actually feeds the LLM.
K_DOCUMENTS = 2
K_SECTIONS = 2
K_CHUNKS = 5

# Self-correction retry budget (grade_documents rewrite + grade_generation
# retry share this single counter, matching RAGState.attempts in the plan).
MAX_SELF_CORRECTION_ATTEMPTS = 2

# Dedicated dev server for SmartDoc — deliberately NOT the shared Temporal
# server other local projects run on port 7233.
TEMPORAL_ADDRESS = "127.0.0.1:7234"
TEMPORAL_TASK_QUEUE = "smartdoc"

# Dedicated Postgres container for SmartDoc's employee/leave/salary store —
# deliberately NOT the aetherion/kc-andromeda/phoenix containers already
# running locally for other projects.
POSTGRES_URL = "postgresql://smartdoc:smartdoc@127.0.0.1:5436/smartdoc"
SEED_PROFILES_PATH = str(BASE_DIR / "data" / "seed_profiles.json")

# Policy annual-leave limits by role. Hardcoded config for now (Section 10's
# open decision) — upgradable later to query the ingested policy PDF live.
POLICY_ANNUAL_LEAVE_LIMITS = {"employee": 10, "manager": 12, "hr_admin": 10}
DEFAULT_ANNUAL_LEAVE_LIMIT = 10

# HS256 shared secret — fine for a local demo login flow, not production (would
# be RS256 + a real OAuth/IdP flow there).
JWT_SECRET = os.environ.get("JWT_SECRET", "smartdoc-dev-secret-do-not-use-in-prod")
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_MINUTES = 60

API_BASE_URL = "http://127.0.0.1:8500"

# Demo-only credentials gating the persona picker — there's no real IdP here
# (Section 4.1), but login still has to mean something: knowing the password
# for a persona, not just picking it from a list. Plaintext/hardcoded is fine
# for this demo only; a real deployment would be a proper OAuth/IdP flow.
DEMO_CREDENTIALS = {
    "priya": "priya123",
    "raj": "raj123",
    "hr_admin": "hradmin123",
}

# Curated example questions shown in the "Suggested Prompts" tab, per role plus
# a shared set everyone sees. Static for now (not usage-derived).
SUGGESTED_PROMPTS = {
    "general": [
        "What is the leave policy?",
        "What is the reimbursement policy?",
    ],
    "employee": [
        "Why was my leave revoked?",
        "What's my leave balance?",
        "What team and role am I in?",
        "What's my salary?",
    ],
    "manager": [
        "Why was Priya's leave revoked?",
        "What's my leave balance?",
        "What's my salary?",
    ],
    "hr_admin": [
        "What is Priya's salary?",
        "What is Priya's leave history?",
        "What team is Raj in?",
    ],
}
