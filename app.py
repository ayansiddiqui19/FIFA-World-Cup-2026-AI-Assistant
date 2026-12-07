"""FIFA World Cup 2026 Multilingual AI Assistant.

Data-grounded Gradio chatbot using LangChain, Hugging Face embeddings,
FAISS retrieval, and the Google Gemini API.
"""

import ast
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import pandas as pd
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

# -----------------------------------------------------------------------------
# 1. Configuration and secure API-key loading
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "FIFA_World_Cup_2026"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Add it in Hugging Face Spaces > Settings > Secrets. "
        "Never place the key directly in app.py or commit it to GitHub."
    )

REQUIRED_FILES = {
    "teams.csv": ["name", "group"],
    "players.csv": ["Team", "Player_Name"],
    "matches.csv": ["team1", "team2", "date", "round"],
    "full_match_details.csv": ["team1", "team2", "date", "round", "goals1", "goals2"],
    "groups.csv": ["Group", "Team"],
    "stadiums.csv": ["name", "city"],
}

missing_files = [name for name in REQUIRED_FILES if not (DATA_DIR / name).is_file()]
if missing_files:
    raise FileNotFoundError(
        f"Missing CSV files in {DATA_DIR}: {', '.join(missing_files)}"
    )


def load_and_validate_csv(filename: str, required_columns: list[str]) -> pd.DataFrame:
    """Load one CSV and fail early with a useful message if its schema is wrong."""
    path = DATA_DIR / filename
    frame = pd.read_csv(path)
    missing_columns = [column for column in required_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            f"{filename} is missing required columns: {', '.join(missing_columns)}"
        )
    return frame


teams_df = load_and_validate_csv("teams.csv", REQUIRED_FILES["teams.csv"])
players_df = load_and_validate_csv("players.csv", REQUIRED_FILES["players.csv"])
matches_df = load_and_validate_csv("matches.csv", REQUIRED_FILES["matches.csv"])
full_matches_df = load_and_validate_csv(
    "full_match_details.csv", REQUIRED_FILES["full_match_details.csv"]
)
groups_df = load_and_validate_csv("groups.csv", REQUIRED_FILES["groups.csv"])
stadiums_df = load_and_validate_csv("stadiums.csv", REQUIRED_FILES["stadiums.csv"])

# -----------------------------------------------------------------------------
# 2. Data-cleaning helpers and goal-event extraction
# -----------------------------------------------------------------------------
def normalize_text(value: Any) -> str:
    """Normalize text for accent-insensitive and case-insensitive matching."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        value = " ".join(str(item) for item in value)
    if not pd.api.types.is_scalar(value):
        value = str(value)
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(char for char in value if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", value).strip().casefold()


def parse_nested_value(value: Any) -> Any:
    """Parse JSON/Python-list fields stored as strings in the supplied CSV."""
    if value is None:
        return []
    if isinstance(value, (list, dict)):
        return value
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    if not isinstance(value, str) or not value.strip():
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(value)
            if isinstance(parsed, (list, dict)):
                return parsed
        except (ValueError, SyntaxError, TypeError):
            continue
    return []


def parse_bool(value: Any) -> bool:
    """Parse booleans safely; bool('False') is True and must not be used."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, np.integer)):
        return value != 0
    return normalize_text(value) in {"true", "1", "yes", "y"}


def display_value(value: Any) -> str:
    if value is None:
        return "Not recorded"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return ", ".join(str(item) for item in value)
    try:
        if pd.isna(value):
            return "Not recorded"
    except (TypeError, ValueError):
        pass
    return str(value)


def extract_goal_events(frame: pd.DataFrame) -> pd.DataFrame:
    """Rebuild goal rows from the goals1/goals2 fields in match-detail records."""
    records = []
    for _, row in frame.iterrows():
        team1 = display_value(row.get("team1", ""))
        team2 = display_value(row.get("team2", ""))
        match_name = f"{team1} vs {team2}"
        for goal_column, scoring_team in (("goals1", team1), ("goals2", team2)):
            parsed_goals = parse_nested_value(row.get(goal_column))
            if isinstance(parsed_goals, dict):
                parsed_goals = [parsed_goals]
            for goal in parsed_goals:
                if not isinstance(goal, dict):
                    continue
                scorer = goal.get("name") or goal.get("player") or goal.get("scorer")
                if not scorer:
                    continue
                records.append({
                    "Player": str(scorer),
                    "Team": scoring_team,
                    "Minute": goal.get("minute", goal.get("time", "Not recorded")),
                    "Match": match_name,
                    "Date": row.get("date", "Not recorded"),
                    "Round": row.get("round", "Not recorded"),
                    "Own_Goal": parse_bool(goal.get("owngoal", goal.get("own_goal", False))),
                    "Penalty": parse_bool(goal.get("penalty", False)),
                })
    return pd.DataFrame(
        records,
        columns=["Player", "Team", "Minute", "Match", "Date", "Round", "Own_Goal", "Penalty"],
    )


goals_df = extract_goal_events(full_matches_df)

DATASETS = {
    "Teams": teams_df,
    "Players": players_df,
    "Matches": matches_df,
    "Full Match Details": full_matches_df,
    "Groups": groups_df,
    "Stadiums": stadiums_df,
    "Goals": goals_df,
}

# -----------------------------------------------------------------------------
# 3. Document preparation, embeddings, and FAISS vector index
# -----------------------------------------------------------------------------
def build_documents() -> list[Document]:
    documents: list[Document] = []
    for dataset_name, frame in DATASETS.items():
        for row_number, (_, row) in enumerate(frame.iterrows(), start=1):
            lines = [f"Dataset: {dataset_name}", f"Record: {row_number}"]
            lines.extend(
                f"{column}: {display_value(value)}"
                for column, value in row.items()
                if not str(column).startswith("_")
            )
            documents.append(Document(
                page_content="\n".join(lines),
                metadata={"source": dataset_name, "row": row_number},
            ))
    return documents


if not any(not frame.empty for frame in DATASETS.values()):
    raise ValueError("The supplied FIFA datasets are empty.")

documents = build_documents()
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = FAISS.from_documents(documents=documents, embedding=embeddings)
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 12},
)

# -----------------------------------------------------------------------------
# 4. Gemini LLM and grounded answer prompt
# -----------------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GEMINI_API_KEY,
    max_retries=2,
    timeout=60,
)

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a careful, professional FIFA World Cup 2026 dataset assistant.
Answer using ONLY the supplied project dataset context and conversation history. Respond in the language of the latest user question unless the user explicitly selects another response language.

DATA GROUNDING:
- Never invent or infer players, teams, group assignments, match scores, dates, venues, attendance, statistics, or goal events.
- If the supplied dataset does not contain the requested information, say that it is not available in the supplied dataset.
- Describe values as recorded in the supplied project dataset. Do not claim that they are independently verified official FIFA data or a live data feed.
- Preserve names, FIFA codes, dates, scores, times, and numeric values exactly.

COMPLETENESS:
- Distinguish a total dataset count from the number of retrieved records.
- Do not claim a partial retrieved list is complete.
- If context is insufficient or may be incomplete, state that limitation.
- Answer every part of the question clearly and concisely.

CONVERSATION:
- Use recent conversation history to resolve follow-up references such as "that player", "the same match", or "what about them?".
- Do not let previous conversation override contradictory information in the current dataset context."""),
    ("human", """RECENT CONVERSATION:
{conversation_history}

RETRIEVED DATASET CONTEXT:
{context}

LATEST USER QUESTION:
{question}

Answer using the retrieved dataset context. If it does not contain the answer, be transparent."""),
])
rag_chain = answer_prompt | llm | StrOutputParser()

translation_prompt = ChatPromptTemplate.from_messages([
    ("system", """Translate the chatbot answer into the requested language. Preserve all facts, names, FIFA codes, numbers, dates, scores, and formatting. Do not add, remove, assume, summarize, or invent information. For Arabic, use natural Modern Standard Arabic. Return only the translated answer."""),
    ("human", "Question: {question}\nTarget language: {response_language}\nAnswer: {answer}"),
])
translation_chain = translation_prompt | llm | StrOutputParser()

LANGUAGES = [
    "Automatic (same language as question)", "Arabic", "English", "Urdu", "Hindi",
    "French", "Spanish", "Portuguese", "German", "Chinese", "Japanese",
]

# -----------------------------------------------------------------------------
# 5. Deterministic data lookups for common exact questions
# -----------------------------------------------------------------------------
def mentioned_teams(question: str) -> list[str]:
    q = normalize_text(question)
    found = []
    for team in teams_df["name"].dropna().astype(str).unique():
        normalized_team = normalize_text(team)
        if normalized_team and re.search(r"(?<!\w)" + re.escape(normalized_team) + r"(?!\w)", q):
            found.append(team)
    return sorted(found, key=lambda name: q.find(normalize_text(name)))


def format_player_record(row: pd.Series) -> str:
    labels = [
        ("Team", "Team"), ("FIFA code", "FIFA_Code"), ("Group", "Group"),
        ("Player", "Player_Name"), ("Jersey number", "Jersey_Number"),
        ("Position", "Position"), ("Club", "Club"),
        ("Club country", "Club_Country"), ("Date of birth", "Date_of_Birth"),
    ]
    return "Player information from the supplied dataset:\n" + "\n".join(
        f"{label}: {display_value(row[column])}"
        for label, column in labels if column in row.index
    )


def match_score_text(value: Any) -> str:
    score = parse_nested_value(value)
    if isinstance(score, dict):
        full_time = score.get("ft", "Not recorded")
        half_time = score.get("ht", "Not recorded")
        return f"Full-time: {display_value(full_time)}\nHalf-time: {display_value(half_time)}"
    return display_value(value)


def direct_answer(question: str) -> str | None:
    """Return a precise dataset lookup when the question maps to known columns."""
    q = normalize_text(question)

    # Dataset counts: use full dataframe sizes, never retrieved-document counts.
    count_patterns = [
        (r"\b(how many|total number of|total)\s+(teams|countries)\b", "teams", len(teams_df)),
        (r"\b(how many|total number of|total)\s+players\b", "players", len(players_df)),
        (r"\b(how many|total number of|total)\s+matches\b", "matches", len(matches_df)),
        (r"\b(how many|total number of|total)\s+groups\b", "groups", groups_df["Group"].nunique()),
        (r"\b(how many|total number of|total)\s+stadiums\b", "stadiums", len(stadiums_df)),
        (r"\b(how many|total number of|total)\s+goals\b", "goal records", len(goals_df)),
    ]
    for pattern, label, count in count_patterns:
        if re.search(pattern, q):
            # Do not mistake a player- or match-specific goal question for a request
            # for the total number of goal records in the complete dataset.
            if label == "goal records" and (len(mentioned_teams(question)) >= 2 or re.search(r"\b(by|for)\b", q)):
                continue
            return f"There are {count:,} {label} in the supplied dataset."

    # Group lookup by a named team.
    if any(phrase in q for phrase in ("which group", "what group", "group is", "group does")):
        candidates = mentioned_teams(question)
        if candidates:
            row = teams_df[teams_df["name"].astype(str).map(normalize_text) == normalize_text(candidates[0])].iloc[0]
            return f"{row['name']} is in Group {row['group']}, according to the supplied dataset."
        return "I could not identify a team name in your question. Please specify the team."

    # Specific group roster.
    group_match = re.search(r"\bgroup\s+([a-l])\b", q)
    if group_match and any(term in q for term in ("teams", "countries", "list", "who is", "which")):
        letter = group_match.group(1).upper()
        rows = teams_df[teams_df["group"].astype(str).str.upper() == letter]
        if rows.empty:
            return f"Group {letter} has no team records in the supplied dataset."
        return f"Teams recorded in Group {letter}:\n" + rows["name"].astype(str).to_string(index=False)

    # Complete team and stadium lists.
    if any(term in q for term in ("list all teams", "list of teams", "all teams", "all countries", "team names", "participating countries")):
        return f"Teams in the supplied dataset ({len(teams_df)} records):\n" + teams_df["name"].astype(str).to_string(index=False)
    if any(term in q for term in ("list all stadiums", "list of stadiums", "all stadiums", "stadium names")):
        return f"Stadiums in the supplied dataset ({len(stadiums_df)} records):\n" + stadiums_df.to_string(index=False)

    # Optional paginated player listing; avoid dumping 1,248 rows in one answer.
    if any(term in q for term in ("all players", "list all players", "list of players", "complete player list", "player records")):
        range_match = re.search(r"(?:players?|records?)\s*(\d+)\s*(?:to|-)\s*(\d+)", q)
        start, end = (int(range_match.group(1)), int(range_match.group(2))) if range_match else (1, 50)
        total = len(players_df)
        if start < 1 or start > total or end < start:
            return f"Invalid range. Available player records: 1 to {total}."
        end = min(end, total)
        return (
            f"Player records {start} to {end} of {total}:\n\n"
            + players_df.iloc[start - 1:end].to_string(index=False)
        )

    # Player profile lookup. This avoids relying on top-k semantic retrieval for exact names.
    player_matches = []
    q_compact = normalize_text(question)
    for player_name in players_df["Player_Name"].dropna().astype(str).unique():
        player_norm = normalize_text(player_name)
        if player_norm and re.search(r"(?<!\w)" + re.escape(player_norm) + r"(?!\w)", q_compact):
            player_matches.append(player_name)
    if player_matches:
        player_name = max(player_matches, key=lambda name: len(normalize_text(name)))
        rows = players_df[players_df["Player_Name"].astype(str).map(normalize_text) == normalize_text(player_name)]
        if len(rows) == 1:
            answer = format_player_record(rows.iloc[0])
        else:
            answer = f"Matching player records for {player_name}:\n" + rows.to_string(index=False)
        if any(term in q for term in ("statistics", "stats", "goals", "scored", "goal tally")):
            goal_rows = goals_df[goals_df["Player"].astype(str).map(normalize_text) == normalize_text(player_name)]
            if not goal_rows.empty:
                answer += "\n\nGoal events recorded in the supplied dataset:\n" + goal_rows.to_string(index=False)
            else:
                answer += "\n\nThe supplied goal-event records do not contain a goal entry for this player. The player dataset does not provide full career or performance statistics."
        return answer

    # Identify team names once for match and goal-event lookups.
    teams_in_question = mentioned_teams(question)

    # Goal-event lookup for a named match.
    if any(term in q for term in ("goal", "scorer", "scored")) and len(teams_in_question) >= 2:
        team1, team2 = teams_in_question[:2]
        match_keys = {f"{normalize_text(team1)} vs {normalize_text(team2)}", f"{normalize_text(team2)} vs {normalize_text(team1)}"}
        goal_match_keys = goals_df["Match"].astype(str).map(normalize_text)
        rows = goals_df[goal_match_keys.isin(match_keys)].copy()
        for team in (team1, team2):
            if re.search(r"\bfor\s+" + re.escape(normalize_text(team)) + r"\b", q):
                rows = rows[rows["Team"].astype(str).map(normalize_text) == normalize_text(team)]
                break
        if rows.empty:
            return "No goal events for this match were found in the supplied dataset."
        return "Goal events recorded in the supplied dataset:\n" + rows.to_string(index=False)


    # Match details lookup using both team names.
    if ("match" in q or "attendance" in q or "score" in q) and len(teams_in_question) >= 2:
        team1, team2 = teams_in_question[:2]
        col1 = full_matches_df["team1"].astype(str).map(normalize_text)
        col2 = full_matches_df["team2"].astype(str).map(normalize_text)
        a, b = normalize_text(team1), normalize_text(team2)
        rows = full_matches_df[((col1 == a) & (col2 == b)) | ((col1 == b) & (col2 == a))]
        if rows.empty:
            return "No matching match record was found in the supplied dataset."
        row = rows.iloc[0]
        return (
            f"Match: {row['team1']} vs {row['team2']}\n"
            f"Date: {display_value(row.get('date'))}\n"
            f"Round: {display_value(row.get('round'))}\n"
            f"Time: {display_value(row.get('time'))}\n"
            f"Score:\n{match_score_text(row.get('score'))}\n"
            f"Venue: {display_value(row.get('ground'))}\n"
            f"Attendance: {display_value(row.get('attendance'))}"
        )


    return None

# -----------------------------------------------------------------------------
# 6. Conversation-aware RAG response function
# -----------------------------------------------------------------------------
def format_history(history: Any, max_turns: int = 4) -> str:
    """Support both Gradio message-dict and legacy tuple history formats."""
    if not history:
        return "No previous conversation."
    lines = []
    for item in list(history)[-max_turns:]:
        if isinstance(item, dict):
            role = item.get("role", "user")
            content = item.get("content", "")
            if isinstance(content, str):
                lines.append(f"{role}: {content}")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            if item[0] is not None:
                lines.append(f"user: {item[0]}")
            if item[1] is not None:
                lines.append(f"assistant: {item[1]}")
    return "\n".join(lines) if lines else "No previous conversation."


def ask_football(question: str, history: Any = None) -> str:
    question = str(question or "").strip()
    if not question:
        return "Please enter a question."

    exact_answer = direct_answer(question)
    if exact_answer is not None:
        return exact_answer

    recent_history = format_history(history)
    # Add recent turns to the retrieval query to help resolve short follow-up questions.
    retrieval_query = question
    if recent_history != "No previous conversation.":
        retrieval_query = f"Recent conversation:\n{recent_history}\n\nFollow-up question: {question}"

    retrieved_docs = retriever.invoke(retrieval_query)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    if not context.strip():
        return "I could not find relevant information in the supplied FIFA datasets. Please try rephrasing your question."

    return rag_chain.invoke({
        "conversation_history": recent_history,
        "context": context[:30000],
        "question": question,
    })


def football_chat(message: str, history: Any, response_language: str) -> str:
    try:
        answer = ask_football(message, history)
        if response_language and response_language != LANGUAGES[0]:
            answer = translation_chain.invoke({
                "question": message,
                "response_language": response_language,
                "answer": str(answer),
            })
        return str(answer)
    except Exception as exc:
        # Keep technical details in the Space logs; show a safe, actionable message to users.
        print(f"Chat request failed: {type(exc).__name__}: {exc}")
        message_text = str(exc).lower()
        if any(term in message_text for term in ("429", "quota", "rate limit", "resource_exhausted")):
            return "The Gemini API request limit has been reached. Please wait a little and try again."
        return "Sorry, I could not complete that request. Please try again. If the problem continues, check the Hugging Face Space logs."

# -----------------------------------------------------------------------------
# 7. Gradio user interface
# -----------------------------------------------------------------------------
demo = gr.ChatInterface(
    fn=football_chat,
    title="FIFA World Cup 2026 Multilingual Chatbot",
    description=(
        "Ask questions about the supplied FIFA project datasets: teams, groups, players, "
        "matches, goals and stadiums. Select a response language or use automatic mode. "
        "Answers are grounded in the supplied datasets, not a live FIFA data feed."
    ),
    additional_inputs=[
        gr.Dropdown(
            choices=LANGUAGES,
            value=LANGUAGES[0],
            label="Select Response Language",
        )
    ],
    examples=[
        ["How many teams are in the supplied dataset?", LANGUAGES[0]],
        ["Which group is Brazil in?", "English"],
        ["Tell me about Cristiano Ronaldo.", "English"],
        ["Show me the match details between Brazil and Morocco.", "English"],
        ["List all stadiums.", "Spanish"],
        ["في أي مجموعة يقع منتخب البرازيل؟", "Arabic"],
    ],
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
