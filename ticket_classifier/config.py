"""
Single source of truth for the ticket classifier.

Why this file exists: every other file (the prompt we send to Claude, the
JSON schema that constrains its answer, the eval harness that grades it,
and the architecture diagram) needs to agree on the same taxonomy. If we
hardcoded "Technical Support" as a string in three different files, a typo
in one of them would silently break things. Instead, everything imports
from here.
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "customer-support-tickets" / "dataset-tickets-multi-lang-4-20k.csv"

# --- Taxonomy ------------------------------------------------------------
# Pulled directly from the dataset's actual unique values (see the
# conversation history / architecture diagram for how these were found).
# Queue, Priority, and Type are small closed sets, so we can constrain
# Claude's output to exactly these strings via a JSON schema enum.

QUEUES = [
    "Technical Support",
    "Customer Service",
    "Billing and Payments",
    "Product Support",
    "IT Support",
    "Returns and Exchanges",
    "Sales and Pre-Sales",
    "Human Resources",
    "Service Outages and Maintenance",
    "General Inquiry",
]

PRIORITIES = ["low", "medium", "high"]

TYPES = ["Incident", "Request", "Problem", "Change"]

# Tags are NOT a closed set: the dataset has 1,354 unique tag strings with
# messy near-duplicates ("Access Control" / "AccessControl" / "Access-Control").
# Rather than force Claude to pick from an unreliable enum, we let it
# generate free-text tags (like the dataset does) and grade them by overlap
# (Jaccard similarity) instead of exact match in eval.py.
MAX_TAGS = 8  # dataset caps tags at 8 columns per ticket

# --- Retrieval / few-shot settings --------------------------------------

# k=8, not the original 5 — changed after a real n=30 eval comparison
# (see docs/eval-accuracy-case-study.md and the conversation history):
# k=8 gave +10% priority accuracy over k=5 with zero regression on
# queue/type/tags, while two different prompt-disambiguation fixes
# showed no reliable improvement at this sample size. Retrieval breadth
# beat prompt engineering here — measured, not assumed.
NUM_FEWSHOT_EXAMPLES = 8  # how many similar past tickets to retrieve (k)

# Used to normalize retrieval similarity into a 0-1 "retrieval strength"
# score (see classify.py's _confidence_breakdown()). TF-IDF cosine
# similarities on this dataset's real text typically top out around
# 0.4-0.6 for a genuinely close match (see the worked examples in
# docs/architecture.html) — 1.0 would be an unreasonably high bar,
# since even near-duplicate tickets rarely share 100% of their words
# after stopword removal. 0.5 is treated as "as strong as retrieval
# realistically gets" and scores are capped there, not extrapolated
# beyond it. This is a visible, tunable constant — not a hidden one.
STRONG_SIMILARITY = 0.5
EVAL_HOLDOUT_FRACTION = 0.05  # ~5% of the dataset is held out for eval, never searched
RANDOM_SEED = 42  # fixed seed so the pool/eval split is reproducible

# --- Model ---------------------------------------------------------------
# Three providers, selectable per-request in the web UI (see providers.py
# for how each one is actually called — the structured-output mechanism
# differs per provider, so this constant is just "which model," not "how
# to call it"). Model IDs verified against each provider's live docs
# before use — see the conversation history for the fetch results.
#
# Each provider offers a short, curated list rather than every model that
# provider has — a bigger/smaller/cheaper tier within the same family, so
# model choice becomes another real, comparable variable (like k or a
# prompt fix): does the flagship model actually classify better than the
# cheap-and-fast one for this task, or is the expensive one wasted money?
# That's answerable with the existing eval harness, not a guess.

PROVIDERS = ["claude", "openai", "gemini"]

# The web UI's default provider/model on page load — NOT the CLI default
# (classify.py's and eval.py's --provider still default to "claude",
# unchanged, since nothing asked for those to move). Set to gemini /
# gemini-3.6-flash after a real n=30 head-to-head eval comparison (see
# Eval History, entries labeled "n=30 comparison: ..."): gemini-3.6-flash
# tied gpt-5.6 for best queue/priority/type accuracy (73.3% vs 74.4%, a
# 1.1pt gap that's noise at this sample size) while beating it clearly on
# tag overlap (8.5% vs 4.8% — that gap replicated at both n=15 and n=30,
# so it's real), and it's the cheap/fast tier rather than a flagship
# model. claude-opus-5 scored clearly lower (68.9%) despite costing more.
DEFAULT_PROVIDER = "gemini"

PROVIDER_LABELS = {
    "claude": "Claude (Anthropic)",
    "openai": "OpenAI",
    "gemini": "Gemini (Google)",
}
PROVIDER_ENV_VARS = {
    "claude": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

# First entry in each list is that provider's default model — used
# whenever a caller doesn't specify one (classify.py's CLI, eval.py's
# CLI, or a request that omits `model`).
PROVIDER_MODELS = {
    "claude": ["claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5"],
    "openai": ["gpt-5.6", "gpt-4o-mini", "gpt-4o-2024-08-06"],
    # Flash/Lite are Google's own recommendation for JSON-output/classification
    # tasks (Pro is positioned for deep-reasoning work this task doesn't need).
    # gemini-3.5-flash-lite is also the cheapest/fastest tier — worth having
    # in the mix since it's the most likely to dodge the free-tier rate
    # limit that Flash alone was hitting (see conversation history).
    "gemini": ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-pro-preview"],
}

# Back-compat aliases — providers.py's default model per provider is
# PROVIDER_MODELS[provider][0]; these names are kept only because they
# read naturally at a call site that just wants "the default."
CLAUDE_MODEL = PROVIDER_MODELS["claude"][0]
OPENAI_MODEL = PROVIDER_MODELS["openai"][0]
GEMINI_MODEL = PROVIDER_MODELS["gemini"][0]
