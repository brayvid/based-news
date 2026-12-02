# Author: Blake Rayvid <https://github.com/brayvid/based-news>

import os
import sys
import csv
import logging
import json
import re
import time
import random
from datetime import datetime, timedelta
import xml.etree.ElementTree as ET
import requests
from zoneinfo import ZoneInfo
from email.utils import parsedate_to_datetime
from dotenv import load_dotenv
from google import genai
from google.genai import types
import psycopg2
from psycopg2 import extras
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.data import find
import nltk
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

# --- Robust HTTP Fetcher with Retries ---
def fetch_url_with_retry(url, max_retries=3):
    """
    Fetches URL with automatic backoff retries.
    Returns response string on success, or None on failure.
    """
    session = requests.Session()
    retries = Retry(
        total=max_retries,
        backoff_factor=3,  # Waits 3s, 6s, 12s between retries
        status_forcelist=[500, 502, 503, 504],
        raise_on_status=False
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))

    try:
        # timeout tuple: (10s connect timeout, 35s read timeout)
        response = session.get(url, timeout=(10, 35))
        response.raise_for_status()
        return response.text
    except Exception as e:
        logging.warning(f"Fetch failed after retries: {e}")
        return None
        
# --- SETUP: LOAD ENVIRONMENT VARIABLES FIRST ---
load_dotenv()

try:
    BASE_DIR = os.path.dirname(os.path.realpath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

DATABASE_URL = os.environ.get('DATABASE_URL')
CONFIG_CSV_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vTWCrmL5uXBJ9_pORfhESiZyzD3Yw9ci0Y-fQfv0WATRDq6T8dX0E7yz1XNfA6f92R7FDmK40MFSdH4/pub?gid=446667252&single=true&output=csv"
TOPICS_CSV_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vTWCrmL5uXBJ9_pORfhESiZyzD3Yw9ci0Y-fQfv0WATRDq6T8dX0E7yz1XNfA6f92R7FDmK40MFSdH4/pub?gid=0&single=true&output=csv"
KEYWORDS_CSV_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vTWCrmL5uXBJ9_pORfhESiZyzD3Yw9ci0Y-fQfv0WATRDq6T8dX0E7yz1XNfA6f92R7FDmK40MFSdH4/pub?gid=314441026&single=true&output=csv"
OVERRIDES_CSV_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vTWCrmL5uXBJ9_pORfhESiZyzD3Yw9ci0Y-fQfv0WATRDq6T8dX0E7yz1XNfA6f92R7FDmK40MFSdH4/pub?gid=1760236101&single=true&output=csv"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def ensure_nltk_data():
    if os.getenv('CI'):
        nltk_data_dir = os.path.join(BASE_DIR, "nltk_data")
        os.makedirs(nltk_data_dir, exist_ok=True)
        nltk.data.path.append(nltk_data_dir)
    else:
        nltk.data.path.append(os.path.expanduser("~/nltk_data"))
    for resource in ['wordnet', 'omw-1.4']:
        try: find(f'corpora/{resource}')
        except LookupError: nltk.download(resource, download_dir=nltk.data.path[-1], quiet=True)
ensure_nltk_data()

def load_config_from_sheet(url):
    csv_text = fetch_url_with_retry(url)
    if not csv_text:
        return None
    config = {}
    reader = csv.reader(csv_text.splitlines())
    next(reader, None)
    for row in reader:
        if len(row) >= 2:
            key, val = row[0].strip(), row[1].strip()
            try:
                config[key] = int(val) if '.' not in val else float(val)
            except ValueError:
                config[key] = {'true': True, 'false': False}.get(val.lower(), val)
    return config

def load_csv_data(url, is_overrides=False):
    csv_text = fetch_url_with_retry(url)
    if csv_text is None:
        return None
    data = {}
    reader = csv.reader(csv_text.splitlines())
    next(reader, None)
    for row in reader:
        if len(row) >= 2:
            key, val = row[0].strip(), row[1].strip()
            if is_overrides:
                data[key.lower()] = val.lower()
            else:
                try:
                    data[key] = int(val)
                except ValueError:
                    continue
    return data

# --- LOAD CONFIG & DATA (SKIP RUN CLEANLY ON FAILURE) ---
CONFIG = load_config_from_sheet(CONFIG_CSV_URL)
TOPIC_WEIGHTS = load_csv_data(TOPICS_CSV_URL)
KEYWORD_WEIGHTS = load_csv_data(KEYWORDS_CSV_URL)
OVERRIDES = load_csv_data(OVERRIDES_CSV_URL, is_overrides=True)

if any(x is None for x in [CONFIG, TOPIC_WEIGHTS, KEYWORD_WEIGHTS, OVERRIDES]):
    logging.warning("Failed to load configuration from Google Sheets after retries. Skipping run.")
    sys.exit(0)  # Exit code 0 tells Railway Cron the job finished cleanly

MAX_ARTICLE_HOURS = int(CONFIG.get("MAX_ARTICLE_HOURS", 12))
MAX_TOPICS = int(CONFIG.get("MAX_TOPICS", 7))
MAX_ARTICLES_PER_TOPIC = int(CONFIG.get("MAX_ARTICLES_PER_TOPIC", 1))
MAX_HISTORY_DIGESTS = int(CONFIG.get("MAX_HISTORY_DIGESTS", 12))
GEMINI_MODEL_NAME = CONFIG.get("DIGEST_GEMINI_MODEL_NAME", "gemini-2.5-flash-lite")
ZONE = ZoneInfo(CONFIG.get("TIMEZONE", "America/New_York"))
MAX_CANDIDATES_FOR_LLM = int(CONFIG.get("MAX_CANDIDATES_FOR_LLM", 50))
BATCH_SIZE = 10

# --- General Format & Character Helpers ---
def has_foreign_script(text: str) -> bool:
    """Rejects non-Latin writing systems (Cyrillic, Arabic, CJK, etc.) generally without hardcoding."""
    return any(ord(char) > 0x024F and char.isalpha() for char in text)

def has_date_or_day_ticker(text: str) -> bool:
    """Detects embedded calendar dates or 'Day XYZ' live trackers in headlines."""
    cleaned = text.rsplit(' - ', 1)[0].lower()
    # Live tracker e.g. "Day 1,733:" or "Day 42"
    if re.search(r'\bday\s+[\d,]+', cleaned):
        return True
    # Explicit dates e.g. "Aug 2", "November 23", "24 Oct", "2026"
    if re.search(r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}\b', cleaned):
        return True
    if re.search(r'\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b', cleaned):
        return True
    if re.search(r'\b202\d\b', cleaned):
        return True
    # Explainer prefixes e.g. "FILE --"
    if cleaned.startswith("file --") or cleaned.startswith("file:"):
        return True
    return False

def normalize(text):
    words = re.findall(r'\b\w+\b', text.lower())
    return " ".join([lemmatizer.lemmatize(stemmer.stem(w)) for w in words])

def create_title_fingerprint(title: str) -> str:
    return normalize(title.rsplit(' - ', 1)[0])

def calculate_local_score(article_title, topic, topic_weights, keyword_weights):
    score = topic_weights.get(topic, 0)
    normalized_title = normalize(article_title)
    for keyword, weight in keyword_weights.items():
        if keyword in normalized_title: score += weight
    return score

def fetch_articles_for_batch(topics_batch):
    query_string = " OR ".join([f'"{t}"' for t in topics_batch])
    url = f"https://news.google.com/rss/search?q={requests.utils.quote(f'({query_string})')}&hl=en-US&gl=US&ceid=US:en"
    user_agents = ["Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"]
    
    for attempt in range(3):
        try:
            response = requests.get(url, headers={"User-Agent": random.choice(user_agents)}, timeout=25)
            if response.status_code == 503:
                time.sleep((attempt + 1) * 7); continue
            response.raise_for_status()
            root = ET.fromstring(response.content)
            cutoff = datetime.now(ZoneInfo("UTC")) - timedelta(hours=MAX_ARTICLE_HOURS)
            articles = []
            for item in root.findall("./channel/item"):
                title = item.find("title").text.strip()
                link = item.find("link").text
                pubDate = item.find("pubDate").text
                try:
                    pub_dt = parsedate_to_datetime(pubDate).astimezone(ZoneInfo("UTC"))
                    if pub_dt > cutoff: articles.append({"title": title, "link": link, "pubDate": pubDate})
                except: continue
            return articles
        except Exception as e:
            if attempt == 2: logging.error(f"Batch fetch error: {e}")
            time.sleep(2)
    return []

def contains_banned_keyword(text, banned_terms):
    return any(term in normalize(text) for term in banned_terms if term)

# --- DB Logic ---
def get_db_connection():
    return psycopg2.connect(DATABASE_URL)

def load_recent_titles_for_dedup(hours_to_check: int):
    try:
        conn = get_db_connection(); cur = conn.cursor()
        cur.execute("SELECT a.title FROM articles a JOIN digests d ON a.digest_id = d.id WHERE d.created_at >= NOW() - INTERVAL '%s hours'", (hours_to_check,))
        titles = [row[0] for row in cur.fetchall()]
        cur.close(); conn.close()
        return titles
    except: return []

def load_history_from_db(max_digests):
    try:
        conn = get_db_connection(); cur = conn.cursor()
        cur.execute("SELECT id FROM digests ORDER BY created_at DESC LIMIT %s", (max_digests,))
        ids = [row[0] for row in cur.fetchall()]
        if not ids: return []
        cur.execute("SELECT title FROM articles WHERE digest_id = ANY(%s) ORDER BY pub_date DESC", (ids,))
        headlines = [row[0] for row in cur.fetchmany(150)]
        cur.close(); conn.close()
        return headlines
    except: return []

def save_digest_to_db(digest_list):
    try:
        conn = get_db_connection(); cur = conn.cursor()
        cur.execute("INSERT INTO digests (created_at) VALUES (NOW()) RETURNING id")
        digest_id = cur.fetchone()[0]
        articles_to_insert = []
        for rank, (topic, articles) in enumerate(digest_list):
            for art in articles:
                articles_to_insert.append((digest_id, topic, art["title"], art["link"], parsedate_to_datetime(art["pubDate"]).astimezone(ZoneInfo("UTC")), rank))
        extras.execute_values(cur, "INSERT INTO articles (digest_id, topic, title, link, pub_date, display_order) VALUES %s", articles_to_insert)
        conn.commit(); cur.close(); conn.close()
        logging.info(f"Successfully saved digest {digest_id} to database.")
    except Exception as e: logging.error(f"Database save failed: {e}")

# --- Gemini Interaction ---
digest_tool_schema = {
    "type": "object",
    "properties": {
        "selected_digest_entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic_name": {
                        "type": "string",
                        "description": "MUST exactly match one of the predefined topics passed in topic_weights."
                    },
                    "selected_article_ids": {"type": "array", "items": {"type": "string"}},
                    "importance_rank": {
                        "type": "integer",
                        "description": "Sequential consequence rank: 1 is the most globally or nationally consequential news event, 2 is next, etc."
                    }
                },
                "required": ["topic_name", "selected_article_ids", "importance_rank"]
            }
        }
    },
    "required": ["selected_digest_entries"]
}

SELECT_DIGEST_ARTICLES_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="format_digest_selection",
            description="Formats the selected news articles using their unique IDs and assigns an importance rank to each topic.",
            parameters=digest_tool_schema
        )
    ]
)

def prioritize_with_gemini(candidates_to_send, digest_history, gemini_api_key, topic_weights, keyword_weights, overrides):
    client = genai.Client(
        api_key=gemini_api_key,
        http_options={'api_version': 'v1beta'}
    )
    pref_data = {
        "topic_weights": topic_weights, 
        "keyword_weights": keyword_weights, 
        "banned_terms": [k for k, v in overrides.items() if v == "ban"], 
        "demoted_terms": [k for k, v in overrides.items() if v == "demote"]
    }
    
    prompt = (
        "You are an Advanced News Synthesis Engine. Your function is to act as an expert, hyper-critical news curator. Your single most important mission is to produce a high-signal, non-redundant, and deeply relevant news digest for a user. You must be ruthless in eliminating noise, repetition, and low-quality content.\n\n"
        f"### Inputs Provided\n1.  **User Preferences (including authorized topics):**\n```json\n{json.dumps(pref_data, indent=2)}\n```\n"
        f"2.  **Candidate Articles:** Each article has a unique `id` and preliminary topic.\n```json\n{json.dumps(candidates_to_send, indent=2)}\n```\n"
        f"3.  **Digest History:**\n```json\n{json.dumps(digest_history, indent=2)}\n```\n\n"
        "### Core Processing Pipeline (Follow these steps sequentially)\n\n"
        "**Step 1: Cross-Topic Semantic Clustering & Deduplication (CRITICAL FIRST STEP)**\n"
        "Analyze ALL `Candidate Articles`. Identify and group all articles from ALL topics that cover the same core news event (e.g. an aviation crash, a legal indictment, a policy rollout covered by multiple outlets). Across all topics, select ONLY ONE champion article for that entire event. Discard all other articles in that cluster immediately.\n\n"
        "**Step 2: History-Based Filtering**\n"
        "Compare each candidate against `Digest History`. If any article covers the exact same event that has already been published in recent digests, DISCARD it.\n\n"
        "**Step 3: Rigorous Relevance & Quality Filtering**\n"
        "For the remaining articles, apply the following strict criteria:\n"
        f"*   **Output Limits:** Adhere strictly to a maximum of **{MAX_TOPICS} topics** and **{MAX_ARTICLES_PER_TOPIC} headlines** per topic.\n"
        "*   **Strict Topic Names:** You may ONLY use topic names that are explicitly present as keys in `topic_weights`. Do NOT rename, rephrase, or invent new topic names.\n"
        "*   **True Semantic Alignment (CRITICAL):** Use deep contextual understanding to ensure the headline is genuinely and directly about the intended meaning of the topic:\n"
        "    *   *Homonyms & Entities:* Disambiguate entities (e.g., Apple Inc. vs Apple Valley municipal news; natural disaster Hurricanes vs sports teams; Large Hadron Collider vs generic vehicle collisions).\n"
        "    *   *Incidental Mentions:* Reject headlines that only mention a topic in passing or as a tangential keyword.\n"
        "*   **No Negated Event Claims:** If a headline states that an event did NOT happen (e.g. 'FAA communications failure NOT caused by cyberattack', 'No evidence of hacking'), DO NOT categorize or select it under that event topic (e.g. Cyberattack). Absence or denial of an event is not news of that event.\n"
        "*   **US-Centric Perspective (CRITICAL):** The digest is for a **US-specific audience**. General topics like 'Corruption', 'Government', 'Economy', or 'Education' MUST refer to events occurring in or directly impacting the United States. AGGRESSIVELY REJECT regional or municipal stories from other nations that have no significant impact on a US audience.\n"
        "*   **No Basic Explainers or Evergreen Content:** AGGRESSIVELY REJECT civics guides, educational explainers, FAQs, and background summaries (e.g., 'Election Day: Government branches explained', 'What is...', 'Everything to know'). Accept only fresh reporting on current news events.\n"
        "*   **Headline Informativeness & Tone:** Prioritize self-contained statements of fact. Reject vague clickbait teasers, unanswered questions, and opinion/op-ed pieces.\n\n"
        "**Step 4: Consequential Ranking**\n"
        "From the filtered articles, assign a sequential numerical `importance_rank` (where 1 is the most consequential story to national security, economy, geopolitical stability, or public governance, 2 is next, etc.).\n\n"
        "### Final Output\n"
        "Provide your curated selection using the 'format_digest_selection' tool. Ensure all topic names match configured topic keys and return the unique `id` of each selected article."
    )

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL_NAME, 
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[SELECT_DIGEST_ARTICLES_TOOL], 
                    tool_config=types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(mode="ANY")
                    )
                )
            )
            for part in response.candidates[0].content.parts:
                if part.function_call:
                    entries = part.function_call.args.get("selected_digest_entries", [])
                    # Verify topic names strictly exist in configured topic weights
                    valid_topics = {t.lower(): t for t in topic_weights.keys()}
                    results = []
                    for e in entries:
                        t_name = e.get("topic_name", "")
                        canonical = valid_topics.get(t_name.lower())
                        if canonical:
                            results.append((int(e.get("importance_rank", 99)), canonical, e.get("selected_article_ids", [])))
                    results.sort(key=lambda x: x[0])
                    return results
            return []
        except Exception as e:
            if "503" in str(e) and attempt < 2:
                logging.warning(f"Gemini 503 (Busy). Retrying in 10s... (Attempt {attempt+1}/3)")
                time.sleep(10)
                continue
            logging.error(f"Gemini error: {e}"); return []
    return []

def main():
    logging.info("--- Main execution starting ---")
    try:
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        recent_history = load_history_from_db(MAX_HISTORY_DIGESTS)
        recent_raw = load_recent_titles_for_dedup(48)
        published_fingerprints = {create_title_fingerprint(t) for t in recent_raw}

        all_candidates = []
        seen_run = set()
        banned = [normalize(k) for k, v in OVERRIDES.items() if v == "ban"]

        topic_keys = list(TOPIC_WEIGHTS.keys())
        random.shuffle(topic_keys)
        batches = [topic_keys[i:i + BATCH_SIZE] for i in range(0, len(topic_keys), BATCH_SIZE)]
        
        logging.info(f"--- Starting Article Fetching (Batch Mode: {len(batches)} batches) ---")

        for batch in batches:
            batch_arts = fetch_articles_for_batch(batch)
            time.sleep(random.uniform(1.5, 3.0))

            for art in batch_arts:
                title = art['title']

                # Reject non-Latin scripts, dates in titles, live day tickers, and file markers
                if has_foreign_script(title) or has_date_or_day_ticker(title):
                    continue

                fingerprint = create_title_fingerprint(title)
                if fingerprint in published_fingerprints or fingerprint in seen_run:
                    continue

                if contains_banned_keyword(title, banned):
                    continue
                
                # Semantic candidate pre-matching
                norm_title = normalize(title)
                best_topic, highest_w = None, -1
                for topic in batch:
                    norm_topic = normalize(topic)
                    topic_words = norm_topic.split()
                    
                    # For multi-word topics, all words (or the phrase) must be present
                    # For single-word topics, the word must be present
                    if len(topic_words) > 1:
                        matches = (norm_topic in norm_title) or all(w in norm_title.split() for w in topic_words)
                    else:
                        matches = norm_topic in norm_title.split()

                    if matches:
                        weight = TOPIC_WEIGHTS.get(topic, 0)
                        if weight > highest_w:
                            highest_w, best_topic = weight, topic
                
                # Discard articles that don't match any topic in this query batch
                if not best_topic:
                    continue

                score = calculate_local_score(title, best_topic, TOPIC_WEIGHTS, KEYWORD_WEIGHTS)
                all_candidates.append({'score': score, 'article_data': art, 'topic': best_topic})
                seen_run.add(fingerprint)

        logging.info(f"Locally scored {len(all_candidates)} unique candidate articles.")

        if not all_candidates:
            logging.warning("No new unique headlines found. Exiting."); return

        all_candidates.sort(key=lambda x: x['score'], reverse=True)
        top_candidates = all_candidates[:MAX_CANDIDATES_FOR_LLM]

        id_map, llm_in = {}, []
        for i, cand in enumerate(top_candidates):
            aid = f"art_{i:03d}"
            id_map[aid] = cand['article_data']
            llm_in.append({"id": aid, "topic": cand['topic'], "title": cand['article_data']['title']})

        logging.info(f"Sending {len(llm_in)} candidates to Gemini for final curation.")
        ranked_topics = prioritize_with_gemini(llm_in, recent_history, gemini_api_key, TOPIC_WEIGHTS, KEYWORD_WEIGHTS, OVERRIDES)
        
        if not ranked_topics:
            logging.warning("Gemini returned no results. Exiting."); return

        logging.info(f"Gemini curated {len(ranked_topics)} topics.")
        final_digest, seen_ids = [], set()
        for rank, topic, aids in ranked_topics[:MAX_TOPICS]:
            topic_arts = []
            for aid in aids[:MAX_ARTICLES_PER_TOPIC]:
                if aid in seen_ids or aid not in id_map: continue
                topic_arts.append(id_map[aid]); seen_ids.add(aid)
            if topic_arts: final_digest.append((topic, topic_arts))
        
        if final_digest: save_digest_to_db(final_digest)

    except Exception as e: logging.critical(f"Unhandled error: {e}", exc_info=True)
    finally: logging.info("--- Worker script finished ---")

if __name__ == "__main__":
    main()
    sys.exit(0)