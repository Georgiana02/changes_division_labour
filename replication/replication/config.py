from pathlib import Path

# Folders
ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "analysis_sample.parquet"
OUT = ROOT / "results"
OUT_MAIN, OUT_SI, OUT_EST = OUT / "main", OUT / "si", OUT / "estimates"

# Design
YEARS = list(range(2018, 2026))
REF = 2022
PRE = [2018, 2019, 2020, 2021]
POST = [2023, 2024, 2025]
BASE_YEARS = [2018, 2019]

PLOS = "PLOS ONE"
NATURE_JOURNALS = ["Nature", "Nature Communications", "Scientific Reports"]
CORPORA = {"plos": "PLOS ONE", "nature": "Nature Portfolio", "pooled": "Pooled"}
GROUPS = {"all": None, "new": ["new", "hybrid"], "established": ["existing"]}
GROUP_LABEL = {"all": "All teams", "new": "Newly formed teams", "established": "Established teams"}

CONTROLS = ["log_team_size", "log_iic", "log_avg_pubs_auth", "log_academic_age"]
FORMAT_DUMMY = "credit_list"


def spec(corpus):
    if corpus == "plos":
        return list(CONTROLS), ["field"]
    return CONTROLS + [FORMAT_DUMMY], ["field", "journal"]


# Outcomes
STAGES = [("stage_ideation", "Ideation"), ("stage_data_and_coding", "Data and Coding"),
          ("stage_execution", "Execution"), ("stage_writing", "Writing"),
          ("stage_coordination", "Coordination"), ("stage_funding_and_resources", "Funding and Resources")]
METRICS = [("avg_tasks_per_author", "Tasks per author"), ("avg_jaccard", "Task overlap")]
METRICS14 = [("avg_tasks_per_author14", "Tasks per author (14 roles)"), ("avg_jaccard14", "Task overlap (14 roles)")]
ROLES14 = ["Conceptualization", "Methodology", "Software", "Validation", "Formal analysis", "Investigation",
           "Resources", "Data curation", "Writing - original draft", "Writing - review & editing",
           "Visualization", "Supervision", "Project administration", "Funding acquisition"]


def slug(role):
    return role.lower().replace(" - ", "_").replace(" & ", "_").replace(" ", "_").replace("-", "_")


def outcome_sets():
    return {
        "metrics": METRICS,
        "shares": [("share_" + c, lab) for c, lab in STAGES],
        "counts": [("logcnt_" + c, lab) for c, lab in STAGES],
        "roles14": [("share_task_" + slug(r), r.replace(" - ", " – ")) for r in ROLES14] + METRICS14,
    }


# Figure style
COL = {"plos": "#2f7ed8", "nature": "#f2783c"}
MARK = {"plos": "o", "nature": "s"}
SHADE, GRID = "#ebebeb", "#e3e3e3"
