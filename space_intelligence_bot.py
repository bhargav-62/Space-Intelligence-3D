
# ============================================================
# SPACE INTELLIGENCE CHATBOT
# Basic Working Backend — Version 2.0
#
# Features:
# - Automatic dataset and ML model loading
# - Historical encounter questions
# - Conversation follow-ups
# - NORAD satellite lookup
# - Dataset analytics
# - XGBoost classification
# - Groq general space-science AI
# - Optional SGP4 close-approach screening
# - Safe handling of unavailable live orbital data
# ============================================================

import os
import re
import json
import time
from pathlib import Path
from functools import lru_cache

import pandas as pd
import joblib
from dotenv import load_dotenv
from groq import Groq


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

ENCOUNTER_PATH = BASE_DIR / "FINAL_ENCOUNTER_DATASET_SPEED_CORRECTED.csv"
ML_DATA_PATH = BASE_DIR / "FINAL_ML_DATASET_SPEED_CORRECTED.csv"

MODEL_PATH = BASE_DIR / "FINAL_PRETCA_CELESTRAK_XGBOOST.pkl"
IMPUTER_PATH = BASE_DIR / "FINAL_PRETCA_CELESTRAK_IMPUTER.pkl"
FEATURES_PATH = BASE_DIR / "FINAL_PRETCA_CELESTRAK_FEATURES.pkl"
METADATA_PATH = BASE_DIR / "FINAL_PRETCA_CELESTRAK_METADATA.json"

MAX_TLE_AGE_DAYS = 3

# Simple context for one notebook/CLI conversation.
_LAST_ENCOUNTER_ID = None
_LAST_NORAD_ID = None
_LAST_CONTEXT_TYPE = None

# Cached TLEs are used only while their epochs remain fresh.
_ORBITAL_CATALOG_RECORDS = None


# ============================================================
# 2. AUTOMATIC PROJECT LOADING
# ============================================================

@lru_cache(maxsize=1)
def load_project():
    """Load the project files once per Python process."""

    required = [
        ENCOUNTER_PATH,
        ML_DATA_PATH,
        MODEL_PATH,
        IMPUTER_PATH,
        FEATURES_PATH,
    ]

    missing = [p.name for p in required if not p.is_file()]

    if missing:
        raise FileNotFoundError(
            "Missing project files: " + ", ".join(missing)
        )

    encounters = pd.read_csv(ENCOUNTER_PATH)
    ml_data = pd.read_csv(ML_DATA_PATH)

    model = joblib.load(MODEL_PATH)
    imputer = joblib.load(IMPUTER_PATH)
    features = list(joblib.load(FEATURES_PATH))

    metadata = {}
    if METADATA_PATH.is_file():
        with METADATA_PATH.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

    if len(features) != 18:
        raise ValueError(
            f"Expected 18 ML features; found {len(features)}."
        )

    for label, artifact in [
        ("Model", model),
        ("Imputer", imputer),
    ]:
        count = getattr(artifact, "n_features_in_", None)
        if count is not None and count != len(features):
            raise ValueError(
                f"{label} feature count does not match features file."
            )

    if "Encounter_ID" not in encounters.columns:
        raise ValueError("Encounter_ID column is missing.")

    return {
        "encounters": encounters,
        "ml_data": ml_data,
        "model": model,
        "imputer": imputer,
        "features": features,
        "metadata": metadata,
    }


# ============================================================
# 3. IDENTIFIER HELPERS
# ============================================================

def normalize_encounter_id(text):
    match = re.search(
        r"\bENC[_\s-]?(\d+)\b",
        str(text),
        re.IGNORECASE
    )

    if not match:
        return None

    return "ENC_" + match.group(1).zfill(4)


def extract_norad_id(text):
    """Extract a complete explicitly labelled NORAD ID."""

    match = re.search(
        r"\bNORAD(?:\s+ID)?\s*[:#]?\s*(\d{4,8})\b",
        str(text),
        re.IGNORECASE
    )

    if match:
        return int(match.group(1))

    return None


def get_encounter_row(encounter_id, project):
    encounter_id = normalize_encounter_id(encounter_id)

    df = project["encounters"]

    rows = df[
        df["Encounter_ID"].astype(str).str.strip().str.upper()
        == encounter_id
    ]

    if rows.empty:
        return None

    return rows.iloc[0]


def field(row, column):
    if column not in row.index:
        return "Not available"

    value = row[column]

    if pd.isna(value):
        return "Not available"

    return value


def normalize_norad(value):
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None


# ============================================================
# 4. ENCOUNTER QUESTION ANSWERING
# ============================================================

def answer_encounter_question(question, encounter_id, project):
    encounter_id = normalize_encounter_id(encounter_id)
    row = get_encounter_row(encounter_id, project)

    if row is None:
        return f"Encounter {encounter_id} was not found in the dataset."

    q = question.lower()

    obj1 = field(row, "Object1_Name")
    obj2 = field(row, "Object2_Name")

    id1 = field(row, "Object1_NORAD")
    id2 = field(row, "Object2_NORAD")

    speed = field(row, "Relative_Speed_km_s")
    distance = field(row, "Min_Range_km")
    tca = field(row, "TCA_UTC")
    probability = field(row, "Max_Probability")

    if any(term in q for term in ("collide", "collision", "crash", "hit each other", "impact", "dangerous", "will they hit")):
        try:
            metres = float(distance) * 1000
            miss = f"{metres:,.2f} metres"
        except (TypeError, ValueError):
            miss = f"{distance} km"
        return (
            f"Collision assessment — {encounter_id}\n\n"
            f"Objects: {obj1} (NORAD {id1}) and {obj2} (NORAD {id2})\n"
            f"Recorded closest approach (UTC): {tca}\n"
            f"Recorded minimum separation: {distance} km ({miss})\n"
            f"Relative speed: {speed} km/s\n\n"
            "Can we confirm a collision? No. This historical encounter record "
            "describes a close approach, not a verified collision event. "
            "The recorded miss distance is not zero, and actual outcomes "
            "cannot be established from this record alone.\n\n"
            "To verify what happened, consult authoritative event reports; "
            "to assess a future conjunction, use fresh orbital states and "
            "uncertainty estimates. ML class scores are not physical collision probabilities."
        )

    if any(x in q for x in (
        "second object", "object 2",
        "object two", "secondary object",
        "second satellite"
    )):
        return (
            f"Object 2 in {encounter_id}:\n"
            f"Name: {obj2}\nNORAD ID: {id2}"
        )

    if any(x in q for x in (
        "first object", "object 1",
        "object one", "primary object",
        "first satellite"
    )):
        return (
            f"Object 1 in {encounter_id}:\n"
            f"Name: {obj1}\nNORAD ID: {id1}"
        )

    if "norad" in q or "catalog number" in q:
        return (
            f"{encounter_id} contains two objects:\n"
            f"Object 1: {obj1} (NORAD {id1})\n"
            f"Object 2: {obj2} (NORAD {id2})"
        )

    if "probability" in q:
        return (
            f"The recorded Max_Probability field for "
            f"{encounter_id} is {probability}. "
            "This is a stored dataset value, not a new "
            "collision prediction."
        )

    if any(x in q for x in (
        "relative speed", "speed", "velocity"
    )):
        return (
            f"The recorded relative speed for "
            f"{encounter_id} is {speed} km/s."
        )

    if any(x in q for x in (
        "miss distance", "minimum range",
        "minimum distance", "separation",
        "closest distance"
    )):
        return (
            f"The recorded minimum separation for "
            f"{encounter_id} is {distance} km."
        )

    if any(x in q for x in (
        "when", "date", "time", "tca"
    )):
        return (
            f"The recorded time of closest approach for "
            f"{encounter_id} is {tca} UTC."
        )

    return (
        f"Encounter Details: {encounter_id}\n\n"
        f"Object 1: {obj1}\n"
        f"Object 1 NORAD ID: {id1}\n"
        f"Object 2: {obj2}\n"
        f"Object 2 NORAD ID: {id2}\n"
        f"Recorded TCA (UTC): {tca}\n"
        f"Minimum separation: {distance} km\n"
        f"Relative speed: {speed} km/s\n"
        f"Recorded Max_Probability: {probability}\n\n"
        "These are historical dataset values, "
        "not confirmed future collisions."
    )


# ============================================================
# 5. SATELLITE LOOKUP IN HISTORICAL DATA
# ============================================================

def answer_satellite_lookup(norad_id, project):
    """Find recorded encounters involving a NORAD object."""

    df = project["encounters"]

    id1 = pd.to_numeric(
        df["Object1_NORAD"], errors="coerce"
    )

    id2 = pd.to_numeric(
        df["Object2_NORAD"], errors="coerce"
    )

    matches = df[(id1 == norad_id) | (id2 == norad_id)]

    if matches.empty:
        return (
            f"NORAD {norad_id} was not found in the project's "
            "historical encounter dataset. This does not mean "
            "the satellite does not exist."
        )

    lines = [
        f"Historical satellite records for NORAD {norad_id}",
        f"Recorded encounters found: {len(matches)}",
        ""
    ]

    for _, row in matches.head(5).iterrows():
        primary = normalize_norad(row["Object1_NORAD"])

        if primary == norad_id:
            name = field(row, "Object1_Name")
            other = field(row, "Object2_Name")
            other_id = field(row, "Object2_NORAD")
        else:
            name = field(row, "Object2_Name")
            other = field(row, "Object1_Name")
            other_id = field(row, "Object1_NORAD")

        lines.extend([
            f"Satellite: {name}",
            f"Encounter: {field(row, 'Encounter_ID')}",
            f"Other object: {other} (NORAD {other_id})",
            f"Recorded TCA: {field(row, 'TCA_UTC')} UTC",
            f"Minimum separation: {field(row, 'Min_Range_km')} km",
            f"Relative speed: {field(row, 'Relative_Speed_km_s')} km/s",
            ""
        ])

    lines.append(
        "Source: Historical encounter dataset. "
        "These are not current satellite tracking results."
    )

    return "\n".join(lines)


# ============================================================
# 6. DATASET ANALYTICS
# ============================================================

def answer_dataset_analytics(question, project):
    q = question.lower()
    df = project["encounters"]

    metrics = {
        "relative speed": ("Relative_Speed_km_s", "km/s"),
        "speed": ("Relative_Speed_km_s", "km/s"),
        "miss distance": ("Min_Range_km", "km"),
        "minimum range": ("Min_Range_km", "km"),
        "separation": ("Min_Range_km", "km"),
        "maximum probability": ("Max_Probability", ""),
        "probability": ("Max_Probability", ""),
    }

    if (
        any(x in q for x in ("how many", "number of", "count"))
        and any(x in q for x in ("encounters", "records"))
    ):
        return f"The dataset contains {len(df):,} encounter records."

    if "columns" in q and "dataset" in q:
        return "Dataset columns: " + ", ".join(df.columns)

    selected = next(
        (
            (alias, col, unit)
            for alias, (col, unit) in sorted(
                metrics.items(),
                key=lambda item: -len(item[0])
            )
            if alias in q and col in df.columns
        ),
        None
    )

    if selected is None:
        return None

    # Avoid treating general science definitions as statistics.
    aggregate_terms = (
        "average", "mean", "median", "minimum",
        "maximum", "highest", "lowest",
        "smallest", "largest", "fastest",
        "slowest", "statistics", "summary",
        "in our dataset", "in the dataset"
    )

    if not any(term in q for term in aggregate_terms):
        return None

    alias, column, unit = selected

    values = pd.to_numeric(
        df[column], errors="coerce"
    ).dropna()

    if values.empty:
        return f"No valid values are available for {alias}."

    if any(x in q for x in ("highest", "maximum", "largest", "fastest")):
        idx = values.idxmax()
        label = "Highest"
        value = values.loc[idx]

    elif any(x in q for x in ("lowest", "minimum", "smallest", "slowest")):
        idx = values.idxmin()
        label = "Lowest"
        value = values.loc[idx]

    elif "median" in q:
        return f"Median {alias}: {values.median():.4f} {unit}".strip()

    elif "statistics" in q or "summary" in q:
        return (
            f"{alias.title()} statistics:\n"
            f"Average: {values.mean():.4f} {unit}\n"
            f"Minimum: {values.min():.4f} {unit}\n"
            f"Maximum: {values.max():.4f} {unit}"
        )

    else:
        return f"Average {alias}: {values.mean():.4f} {unit}".strip()

    encounter = field(df.loc[idx], "Encounter_ID")

    return (
        f"{label} {alias}: {value:.4f} {unit} "
        f"(encounter {encounter})."
    ).strip()


def answer_from_project_dataset(question, project):
    """Handle general questions about the loaded dataset."""

    q = question.lower()

    if "how many" in q and "encounter" in q:
        return (
            f"The dataset contains "
            f"{len(project['encounters']):,} encounters."
        )

    if "dataset columns" in q:
        return ", ".join(project["encounters"].columns)

    return None


# ============================================================
# 7. XGBOOST RISK CLASSIFICATION
# ============================================================

def predict_encounter_from_dataset(encounter_id, project):
    encounter_id = normalize_encounter_id(encounter_id)

    if not encounter_id:
        return {
            "success": False,
            "answer": "Please provide an encounter ID."
        }

    row = get_encounter_row(encounter_id, project)

    if row is None:
        return {
            "success": False,
            "answer": f"Encounter {encounter_id} was not found."
        }

    features = project["features"]

    missing = [
        name for name in features
        if name not in row.index
    ]

    if missing:
        return {
            "success": False,
            "answer": (
                "Missing model features: " + ", ".join(missing)
            )
        }

    values = pd.to_numeric(
        row[features], errors="coerce"
    )

    model_input = pd.DataFrame(
        [values.to_numpy()],
        columns=features
    )

    transformed = project["imputer"].transform(model_input)

    model = project["model"]

    prediction = int(model.predict(transformed)[0])

    probabilities = model.predict_proba(transformed)[0]

    classes = list(model.classes_)

    class_probabilities = {
        int(cls): float(prob)
        for cls, prob in zip(classes, probabilities)
    }

    answer = (
        f"Prediction for {encounter_id}\n"
        f"Predicted dataset risk class: {prediction}\n"
        f"Class 0 probability: "
        f"{class_probabilities.get(0, 0.0):.2%}\n"
        f"Class 1 probability: "
        f"{class_probabilities.get(1, 0.0):.2%}\n\n"
        "These are XGBoost model probabilities for "
        "dataset-derived classes, not calibrated "
        "probabilities of an actual satellite collision."
    )

    return {
        "success": True,
        "encounter_id": encounter_id,
        "predicted_class": prediction,
        "class_probabilities": class_probabilities,
        "answer": answer
    }


# ============================================================
# 8. GROQ AI
# ============================================================

def get_groq_client():
    key = os.environ.get("GROQ_API_KEY")

    if not key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    return Groq(
        api_key=key,
        timeout=30.0,
        max_retries=1
    )


def get_groq_model():
    return os.environ.get(
        "GROQ_MODEL", "openai/gpt-oss-20b"
    )


def groq_fallback_answer(question):
    try:
        client = get_groq_client()

        response = client.chat.completions.create(
            model=get_groq_model(),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Space Intelligence, an academic "
                        "space-science assistant. Answer clearly, "
                        "accurately, and concisely, normally in "
                        "120-200 words. Finish your answer rather "
                        "than starting a long incomplete table. "
                        "Explain satellites, astronomy, orbital "
                        "mechanics and space science. "
                        "Never invent project dataset records, "
                        "NORAD-specific orbital results, collision "
                        "dates, or ML predictions. Do not claim "
                        "access to real-time orbital tracking."
                    )
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            max_tokens=650,
            temperature=0.3
        )

        answer = response.choices[0].message.content

        return (
            answer.strip()
            if answer
            else "The AI provider returned no answer."
        )

    except Exception as exc:
        return (
            "The general AI service is unavailable right now "
            f"({type(exc).__name__}). "
            "Historical encounter analysis and ML predictions "
            "are still available."
        )


# ============================================================
# 9. BASIC SPACE-SCIENCE EXPLANATIONS
# ============================================================

def basic_space_answer(question):
    q = question.lower().strip(" ?.!")
    
    if re.search(
        r"\b(what is|what are|define|explain|meaning of)\b",
        q
    ) and "close approach" in q:
        return (
            "A close approach, also called a conjunction, occurs "
            "when two objects in space pass near one another. "
            "Scientists estimate the time of closest approach "
            "(TCA), the minimum separation or miss distance, "
            "and their relative speed. A close approach does "
            "not necessarily mean a collision will occur."
        )

    facts = {
        "moon": "The Moon is Earth's only natural satellite. It orbits Earth in about 27.3 days relative to the stars. Its changing appearance (phases) comes from the changing view of its sunlit half. It influences ocean tides and has no substantial atmosphere.",
        "sun": "The Sun is the star at the centre of our Solar System. Its gravity keeps planets in orbit, and nuclear fusion in its core produces the energy that reaches Earth as sunlight.",
        "satellite": "A satellite is an object orbiting a larger body. Natural satellites include moons; artificial satellites are spacecraft used for communication, navigation, Earth observation, and science.",
        "orbit": "An orbit is the curved path of an object moving under gravity. A satellite remains in orbit because its forward motion and gravitational acceleration combine to produce continuous free fall around Earth.",
        "space debris": "Space debris is human-made material in orbit that no longer serves a useful function, such as defunct satellites and fragments. It can threaten operational spacecraft at high relative speeds.",
        "black hole": "A black hole is a region of spacetime where gravity is so strong that light cannot escape from inside its event horizon. Black holes can form when massive stars collapse.",
        "mars": "Mars is the fourth planet from the Sun, known for its reddish appearance from iron-rich surface minerals. It has a thin atmosphere, polar ice, and two small moons, Phobos and Deimos.",
        "earth": "Earth is the third planet from the Sun and the only world currently known to support life. Its atmosphere, oceans, magnetic field, and orbit make its environment distinctive.",
        "iss": "The International Space Station (ISS) is a crewed research laboratory in low Earth orbit. It supports experiments in microgravity and international scientific cooperation.",
        "conjunction": "A conjunction is a predicted close approach between two orbiting objects. Analysts assess time of closest approach, miss distance, relative velocity and orbital uncertainty; a conjunction is not proof of a collision.",
    }
    if re.search(r"\b(what is|what's|what are|tell me about|explain|define|describe)\b", q):
        for topic in sorted(facts, key=len, reverse=True):
            if re.search(r"\b" + re.escape(topic) + r"\b", q):
                return facts[topic]

    return None


# ============================================================
# 10. ORBITAL SCREENING
# ============================================================

def is_orbital_question(question):
    q = question.lower()

    # Definitions are general science questions.
    if re.search(
        r"\b(what is|what are|define|meaning of|explain)\b",
        q
    ) and not extract_norad_id(question):
        return False

    phrases = (
        "find close approach",
        "find the next close approach",
        "show close approach",
        "closest approach for",
        "next close approach",
        "screen for",
        "conjunction for",
        "collide with",
        "will it collide",
        "will it hit",
        "when will satellite",
        "miss distance for",
        "near miss for",
    )

    return any(x in q for x in phrases)


def get_orbital_catalog():
    global _ORBITAL_CATALOG_RECORDS

    import space_orbital_engine as orbital

    now_jd = time.time() / 86400.0 + 2440587.5

    def fresh_records(records):
        return [
            r for r in records
            if 0 <= now_jd - float(r["epoch_jd"])
            <= MAX_TLE_AGE_DAYS
        ]

    if _ORBITAL_CATALOG_RECORDS is not None:
        valid = fresh_records(_ORBITAL_CATALOG_RECORDS)

        if valid:
            return valid

    records = orbital.load_live_catalog()

    valid = fresh_records(records)

    if not valid:
        raise RuntimeError(
            "No sufficiently recent TLE records are available."
        )

    _ORBITAL_CATALOG_RECORDS = valid

    return valid


def answer_orbital_question(question, norad_id=None, project=None):
    """Try current screening; fall back to labelled historical data."""

    import space_orbital_engine as orbital

    if norad_id is None:
        norad_id = extract_norad_id(question)

    if norad_id is None:
        return (
            "Please provide a NORAD ID for orbital screening, "
            "for example: Find close approaches for NORAD 56389."
        )

    try:
        records = get_orbital_catalog()

        target = next(
            (r for r in records if int(r["norad_id"]) == int(norad_id)),
            None
        )

        if target is None:
            raise RuntimeError(
                f"No recent TLE found for NORAD {norad_id}."
            )

        result = orbital.answer_close_approach_question(
            norad_id=int(norad_id),
            records=records,
            window_hours=6,
            step_minutes=1,
            max_tle_age_days=MAX_TLE_AGE_DAYS,
            top_n=5
        )

        answer = result[0] if isinstance(result, tuple) else result

        return answer

    except Exception:
        warning = (
            f"Live orbital screening for NORAD {norad_id} "
            "is unavailable because a sufficiently recent "
            "TLE catalog could not be obtained.\n\n"
            "I cannot confirm when or whether this satellite "
            "will collide with another object.\n\n"
        )

        if project is not None:
            historical = answer_satellite_lookup(
                int(norad_id), project
            )
            return warning + historical

        return warning + (
            "You can still ask general orbital questions."
        )


# ============================================================
# 11. DOMAIN FILTER
# ============================================================

def is_space_question(question):
    q = question.lower()

    terms = (
        "space", "satellite", "orbit", "orbital",
        "planet", "earth", "moon", "sun",
        "star", "galaxy", "universe", "cosmos",
        "rocket", "nasa", "isro", "esa",
        "astronaut", "astronomy", "asteroid",
        "comet", "telescope", "debris",
        "collision", "conjunction", "encounter",
        "norad", "tle", "sgp4", "eccentricity",
        "inclination", "apogee", "perigee",
        "kepler", "gravity", "gravitational",
        "mars", "jupiter", "venus", "saturn",
        "black hole", "spacecraft", "launch",
        "meteor", "exoplanet", "relative speed",
        "miss distance", "dataset", "risk",
        "geostationary", "geosynchronous",
    )

    if any(term in q for term in terms):
        return True

    return bool(
        re.search(r"\b(leo|geo|meo|heo|iss|gps)\b", q)
    )


# ============================================================
# 12. MAIN CHATBOT ROUTER
# ============================================================

def space_intelligence_chat(
    user_message,
    project=None,
    orbital_data=None
):
    global _LAST_ENCOUNTER_ID
    global _LAST_NORAD_ID
    global _LAST_CONTEXT_TYPE

    question = str(user_message or "").strip()
    q = question.lower()

    if not question:
        return {
            "source": "chatbot",
            "answer": "Please enter a question."
        }

    if q in ("hi", "hello", "hey", "good morning"):
        return {
            "source": "chatbot",
            "answer": (
                "Hello! I'm Space Intelligence. "
                "Ask me about satellites, historical encounters, "
                "ML predictions, or space science."
            )
        }

    # Automatically load the dataset for every chatbot session.
    if project is None:
        try:
            project = load_project()
        except Exception as exc:
            return {
                "source": "project_error",
                "answer": (
                    "Project data could not be loaded: "
                    f"{type(exc).__name__}: {exc}"
                )
            }

    # 1. ML prediction has the highest priority.
    prediction_intent = any(
        term in q for term in (
            "predict", "prediction", "classify",
            "classification", "risk for",
            "risk of encounter"
        )
    )

    encounter_id = normalize_encounter_id(question)

    if prediction_intent:
        if encounter_id is None:
            if _LAST_CONTEXT_TYPE == "encounter":
                encounter_id = _LAST_ENCOUNTER_ID

        if encounter_id is None:
            return {
                "source": "ml_model",
                "answer": (
                    "Please provide an encounter ID, "
                    "such as ENC_0001."
                )
            }

        try:
            result = predict_encounter_from_dataset(
                encounter_id, project
            )

            if result["success"]:
                _LAST_ENCOUNTER_ID = encounter_id
                _LAST_CONTEXT_TYPE = "encounter"

            return {
                "source": "ml_model",
                "answer": result["answer"],
                "details": result
            }

        except Exception as exc:
            return {
                "source": "ml_model",
                "answer": (
                    "Prediction failed: "
                    f"{type(exc).__name__}: {exc}"
                )
            }

    # 2. Explicit historical encounter ID.
    if encounter_id is not None:
        answer = answer_encounter_question(
            question, encounter_id, project
        )

        if get_encounter_row(encounter_id, project) is not None:
            _LAST_ENCOUNTER_ID = encounter_id
            _LAST_CONTEXT_TYPE = "encounter"

        return {
            "source": "encounter_dataset",
            "answer": answer
        }

    # 2b. Object-name search in historical encounters, before external AI.
    name_match = re.search(r"\b(?:STARLINK[- ]\d+|ONEWEB[- ]\d+)\b", question, re.IGNORECASE)
    if name_match:
        name = name_match.group(0).upper().replace(" ", "-")
        df = project["encounters"]
        a = df["Object1_Name"].astype(str).str.upper().str.strip()
        b = df["Object2_Name"].astype(str).str.upper().str.strip()
        matches = df[(a == name) | (b == name)]
        if matches.empty:
            answer = f"No historical encounter involving {name} was found in the loaded dataset. This does not establish future safety."
        else:
            lines = [f"Historical recorded approaches for {name}: {len(matches)} encounter(s)."]
            for _, row in matches.head(5).iterrows():
                other = field(row, "Object2_Name") if str(field(row, "Object1_Name")).upper() == name else field(row, "Object1_Name")
                lines.append(f"{field(row, 'Encounter_ID')}: with {other}; recorded closest approach {field(row, 'TCA_UTC')} UTC; minimum separation {field(row, 'Min_Range_km')} km.")
            lines.append("These are historical dataset entries, not upcoming or verified collisions.")
            answer = "\n".join(lines)
        return {"source": "encounter_dataset", "answer": answer}

    # 3. General space concepts.
    concept = basic_space_answer(question)

    if concept is not None:
        return {
            "source": "space_knowledge",
            "answer": concept
        }

    # 4. Explicit NORAD references.
    norad_id = extract_norad_id(question)

    if norad_id is not None:
        _LAST_NORAD_ID = norad_id
        _LAST_CONTEXT_TYPE = "orbital"

        if is_orbital_question(question):
            answer = answer_orbital_question(
                question, norad_id, project
            )

            return {
                "source": "orbital_engine",
                "answer": answer
            }

        return {
            "source": "satellite_dataset",
            "answer": answer_satellite_lookup(
                norad_id, project
            )
        }

    # 5. Orbital follow-up.
    orbital_followup = (
        _LAST_CONTEXT_TYPE == "orbital"
        and _LAST_NORAD_ID is not None
        and any(term in q for term in (
            "its next approach",
            "its miss distance",
            "when will it collide",
            "when will it hit",
            "show its close approach",
            "next close approach",
        ))
    )

    if orbital_followup:
        return {
            "source": "orbital_engine",
            "answer": answer_orbital_question(
                question, _LAST_NORAD_ID, project
            )
        }

    # 6. Historical encounter follow-up.
    if (
        _LAST_CONTEXT_TYPE == "encounter"
        and _LAST_ENCOUNTER_ID is not None
    ):
        followup = any(term in q for term in (
            "its norad", "its speed",
            "its relative speed", "its miss distance",
            "second object", "first object",
            "object 1", "object 2",
            "recorded date", "recorded time",
            "what was its", "tell me its",
            "what is its"
        ))

        if followup:
            return {
                "source": "encounter_dataset",
                "answer": answer_encounter_question(
                    question,
                    _LAST_ENCOUNTER_ID,
                    project
                )
            }

    # 7. Dataset statistics.
    analytics = answer_dataset_analytics(
        question, project
    )

    if analytics is not None:
        return {
            "source": "dataset_analytics",
            "answer": analytics
        }

    dataset_answer = answer_from_project_dataset(
        question, project
    )

    if dataset_answer is not None:
        return {
            "source": "dataset",
            "answer": dataset_answer
        }

    # 8. Live screening request without an ID.
    if is_orbital_question(question):
        return {
            "source": "orbital_engine",
            "answer": (
                "Please provide a NORAD ID to request "
                "close-approach screening."
            )
        }

    # 9. Reject unrelated questions.
    if not is_space_question(question):
        return {
            "source": "scope_filter",
            "answer": (
                "I'm a Space Intelligence assistant. "
                "Please ask about satellites, orbital mechanics, "
                "encounters, astronomy or space science."
            )
        }

    # 10. Groq general-space fallback.
    return {
        "source": "groq",
        "answer": groq_fallback_answer(question)
    }


# ============================================================
# 13. OPTIONAL COMMAND-LINE CHATBOT
# ============================================================

def run_chatbot():
    print("=" * 60)
    print("SPACE INTELLIGENCE CHATBOT")
    print("Type 'exit' to stop.")
    print("=" * 60)

    load_project()

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        result = space_intelligence_chat(question)

        print("\nSource:", result["source"])
        print("Bot:", result["answer"])


if __name__ == "__main__":
    run_chatbot()

# ==========================================
# SPACE INTELLIGENCE - OFFLINE AI KNOWLEDGE
# ==========================================

import re

SPACE_KNOWLEDGE = {
    "universe": (
        "The universe includes all space, time, matter, and energy. "
        "It contains billions of galaxies, each containing stars, "
        "planets, gas, and dust. The observable universe is about "
        "92 billion light-years across. Its expansion began about "
        "13.8 billion years ago."
    ),
    "milky way": (
        "The Milky Way is the galaxy containing our Solar System. "
        "It is a barred spiral galaxy with hundreds of billions "
        "of stars. Our Sun is located in the Orion Arm region, "
        "about 26,000 light-years from the galactic center."
    ),
    "galaxy": (
        "A galaxy is a gravitationally bound system of stars, "
        "gas, dust, and dark matter. Galaxies can be spiral, "
        "elliptical, or irregular."
    ),
    "black hole": (
        "A black hole is a region of spacetime where gravity "
        "is so strong that light cannot escape from inside "
        "its event horizon. Black holes can form when massive "
        "stars collapse."
    ),
    "solar system": (
        "The Solar System consists of the Sun, eight planets, "
        "their moons, dwarf planets, asteroids, and comets. "
        "The planets orbit the Sun due to gravity."
    ),
    "moon": (
        "The Moon is Earth's natural satellite. It orbits Earth "
        "approximately every 27.3 days and is responsible for "
        "much of Earth's ocean tides."
    ),
    "satellite": (
        "A satellite is an object that orbits a larger body. "
        "Artificial satellites are used for communication, "
        "navigation, weather monitoring, Earth observation, "
        "and scientific research."
    ),
    "space debris": (
        "Space debris consists of nonfunctional human-made "
        "objects in orbit, including abandoned satellites, "
        "rocket fragments, and collision debris. "
        "It creates hazards for operational spacecraft."
    ),
    "orbit": (
        "An orbit is the curved path followed by an object "
        "under gravity. Satellites remain in orbit because "
        "their forward velocity and gravitational acceleration "
        "combine to produce continuous free fall."
    ),
    "star": (
        "A star is a massive, luminous sphere of plasma held "
        "together by gravity. Stars generate energy primarily "
        "through nuclear fusion."
    ),
    "earth": (
        "Earth is the third planet from the Sun and the only "
        "world currently known to support life. It has one "
        "natural moon and an atmosphere dominated by nitrogen "
        "and oxygen."
    ),
    "mars": (
        "Mars is the fourth planet from the Sun. It is called "
        "the Red Planet because iron oxide gives its surface "
        "a reddish appearance."
    ),
}

def offline_space_answer(question):
    """Return a built-in astronomy answer when a topic is recognized."""
    q = re.sub(r"\s+", " ", question.lower()).strip()

    # Specific topics before general topics
    topics = sorted(SPACE_KNOWLEDGE, key=len, reverse=True)

    for topic in topics:
        if re.search(r"\b" + re.escape(topic) + r"\b", q):
            return SPACE_KNOWLEDGE[topic]

    return None


# Preserve the existing chatbot function.
_original_space_intelligence_chat = space_intelligence_chat


def space_intelligence_chat(question, *args, **kwargs):
    """
    Handle general astronomy questions offline while preserving
    the existing encounter lookup and ML prediction functions.
    """

    q = question.lower().strip()

    # Keep dataset and ML questions on the original route.
    dataset_terms = (
        "enc_", "norad", "collision", "collide",
        "encounter", "risk", "predict", "miss distance",
        "relative speed", "dataset", "tca"
    )

    if not any(term in q for term in dataset_terms):
        answer = offline_space_answer(question)

        if answer:
            return {
                "answer": answer,
                "source": "space_knowledge"
            }

    return _original_space_intelligence_chat(
        question, *args, **kwargs
    )
