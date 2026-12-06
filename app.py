import spaces  # Keep before Gradio/ML imports for Hugging Face ZeroGPU.
import ast
import json
import os
import re
import unicodedata
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI


# ---------------------------------------------------------------------
# Configuration and dataset loading
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "FIFA_World_Cup_2026"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Add it under Hugging Face Space "
        "Settings > Variables and secrets."
    )

REQUIRED_FILES = [
    "teams.csv",
    "players.csv",
    "matches.csv",
    "full_match_details.csv",
    "groups.csv",
    "stadiums.csv",
]


def load_dataset_csv(filename):
    """Load a required, non-empty CSV from the project data directory."""
    csv_path = DATA_DIR / filename

    if not csv_path.exists():
        raise FileNotFoundError(f"Required dataset file not found: {csv_path}")

    if csv_path.stat().st_size == 0:
        raise ValueError(
            f"{filename} is empty. Upload the original CSV to {DATA_DIR}."
        )

    try:
        dataframe = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{filename} contains no readable CSV data.") from exc

    if dataframe.empty or len(dataframe.columns) == 0:
        raise ValueError(f"{filename} has no data rows or columns.")

    dataframe.columns = [str(column).strip() for column in dataframe.columns]
    return dataframe


missing_files = [
    filename for filename in REQUIRED_FILES
    if not (DATA_DIR / filename).is_file()
]
if missing_files:
    raise FileNotFoundError(
        f"Missing files in {DATA_DIR}: {', '.join(missing_files)}"
    )

teams_df = load_dataset_csv("teams.csv")
players_df = load_dataset_csv("players.csv")
matches_df = load_dataset_csv("matches.csv")
full_matches_df = load_dataset_csv("full_match_details.csv")
groups_df = load_dataset_csv("groups.csv")
stadiums_df = load_dataset_csv("stadiums.csv")


# ---------------------------------------------------------------------
# Shared data helpers
# ---------------------------------------------------------------------
def normalize_text(value):
    """Normalize text for accent-insensitive and case-insensitive matching."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(
        character for character in value
        if not unicodedata.combining(character)
    )
    return re.sub(r"\s+", " ", value).strip().casefold()


def find_column(dataframe, candidates):
    """Find a dataframe column using case-insensitive candidate names."""
    lookup = {
        normalize_text(column).replace(" ", "_"): column
        for column in dataframe.columns
    }
    for candidate in candidates:
        key = normalize_text(candidate).replace(" ", "_")
        if key in lookup:
            return lookup[key]
    return None


def parse_nested_value(value):
    """Parse JSON/Python-list/dict strings stored inside CSV cells."""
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
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            continue
    return []


def parse_bool(value):
    """Interpret common true/false values without treating 'False' as true."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)) and not pd.isna(value):
        return bool(value)

    normalized = normalize_text(value)
    return normalized in {"true", "1", "yes", "y", "是"}


def value_to_text(value):
    """Convert CSV values to readable text for embedding documents."""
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


def dataframe_to_text(dataframe):
    if dataframe.empty:
        return "No matching records were found in the supplied dataset."
    return dataframe.to_string(index=False)


# Identify the important columns once. This also supports minor CSV header
# variations such as Player Name versus Player_Name.
TEAM_NAME_COL = find_column(teams_df, ["name", "team", "team_name", "country"])
TEAM_GROUP_COL = find_column(teams_df, ["group", "group_name"])

PLAYER_TEAM_COL = find_column(
    players_df, ["team", "country", "national_team", "team_name"]
)
PLAYER_NAME_COL = find_column(
    players_df, ["player_name", "player name", "name", "player"]
)

if TEAM_NAME_COL is None:
    raise ValueError(
        "teams.csv must contain a team-name column such as 'name' or 'team'."
    )
if PLAYER_TEAM_COL is None or PLAYER_NAME_COL is None:
    raise ValueError(
        "players.csv must contain player-name and team/country columns. "
        f"Found columns: {list(players_df.columns)}"
    )


# ---------------------------------------------------------------------
# Build goal-event table from the nested goals1/goals2 match columns
# ---------------------------------------------------------------------
goal_records = []

for _, match_row in full_matches_df.iterrows():
    team1 = match_row.get("team1", "")
    team2 = match_row.get("team2", "")
    match_name = f"{team1} vs {team2}"

    for goal_column, scoring_team in (
        ("goals1", team1),
        ("goals2", team2),
    ):
        if goal_column not in full_matches_df.columns:
            continue

        parsed_goals = parse_nested_value(match_row.get(goal_column))
        if isinstance(parsed_goals, dict):
            parsed_goals = [parsed_goals]

        for goal in parsed_goals:
            if not isinstance(goal, dict):
                continue

            player_name = (
                goal.get("name")
                or goal.get("player")
                or goal.get("scorer")
            )
            if not player_name:
                continue

            goal_records.append({
                "Player": str(player_name),
                "Team": str(scoring_team),
                "Minute": goal.get("minute", goal.get("time", "Unknown")),
                "Match": match_name,
                "Date": match_row.get("date", ""),
                "Round": match_row.get("round", ""),
                "Own_Goal": parse_bool(
                    goal.get("owngoal", goal.get("own_goal", False))
                ),
                "Penalty": parse_bool(goal.get("penalty", False)),
            })

goals_df = pd.DataFrame(
    goal_records,
    columns=[
        "Player", "Team", "Minute", "Match", "Date", "Round",
        "Own_Goal", "Penalty",
    ],
)

datasets = {
    "Teams": teams_df,
    "Players": players_df,
    "Matches": matches_df,
    "Full Match Details": full_matches_df,
    "Groups": groups_df,
    "Stadiums": stadiums_df,
    "Goals": goals_df,
}


# ---------------------------------------------------------------------
# Dataset totals
# ---------------------------------------------------------------------
if TEAM_GROUP_COL is not None and teams_df[TEAM_GROUP_COL].notna().any():
    TOTAL_GROUPS = int(
        teams_df[TEAM_GROUP_COL].dropna().astype(str).str.strip().nunique()
    )
else:
    group_col = find_column(groups_df, ["group", "group_name", "name"])
    if group_col is not None:
        TOTAL_GROUPS = int(
            groups_df[group_col].dropna().astype(str).str.strip().nunique()
        )
    else:
        TOTAL_GROUPS = int(len(groups_df))


# ---------------------------------------------------------------------
# Embeddings, FAISS, and Gemini
# ---------------------------------------------------------------------
documents = []

for dataset_name, dataframe in datasets.items():
    for row_number, (_, row) in enumerate(dataframe.iterrows(), start=1):
        lines = [
            f"Dataset: {dataset_name}",
            f"Record: {row_number}",
        ]
        lines.extend(
            f"{column}: {value_to_text(value)}"
            for column, value in row.items()
            if not str(column).startswith("_")
        )
        documents.append(
            Document(
                page_content="\n".join(lines),
                metadata={"source": dataset_name, "row": row_number},
            )
        )

if not documents:
    raise ValueError("No searchable documents were created from the datasets.")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = FAISS.from_documents(
    documents=documents,
    embedding=embeddings,
)

# k is the number of retrieved document chunks, not the embedding chunk size.
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 25},
)

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=API_KEY,
    temperature=0,
    max_retries=2,
    timeout=60,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a professional FIFA World Cup 2026 multilingual data assistant.

Answer using only the supplied dataset context. Do not use outside knowledge
to fill missing information. Never invent players, teams, matches, scores,
dates, venues, statistics, group assignments, or goal events.

Describe information as recorded in the supplied project dataset. Do not claim
independent official verification. Preserve names, FIFA codes, dates, scores,
numbers, and recorded values.

If the context does not contain enough information, say so clearly. Distinguish
retrieved records from complete dataset totals. Never claim a retrieved sample
is a complete list. Answer every part of the question when the context supports it.

Respond in the language of the user's question. Be accurate, clear, and concise.""",
    ),
    (
        "human",
        "DATASET CONTEXT:\n{context}\n\nUSER QUESTION:\n{question}",
    ),
])

rag_chain = prompt | llm | StrOutputParser()


# ---------------------------------------------------------------------
# Direct lookup helpers
# ---------------------------------------------------------------------
def find_mentioned_teams(question):
    """Return team names found in the question, in the order they appear."""
    normalized_question = normalize_text(question)
    found = []

    for team_value in teams_df[TEAM_NAME_COL].dropna().astype(str):
        normalized_team = normalize_text(team_value)
        if not normalized_team:
            continue

        pattern = r"(?<!\w)" + re.escape(normalized_team) + r"(?!\w)"
        match = re.search(pattern, normalized_question)
        if match:
            found.append((match.start(), team_value))

    found.sort(key=lambda item: item[0])

    # Remove duplicates while preserving order.
    result = []
    seen = set()
    for _, team_value in found:
        key = normalize_text(team_value)
        if key not in seen:
            seen.add(key)
            result.append(team_value)
    return result


def get_team_players(team_name):
    team_key = normalize_text(team_name)
    player_team_values = players_df[PLAYER_TEAM_COL].astype(str).map(normalize_text)
    return players_df[player_team_values == team_key].copy()


def get_team_group(team_name):
    if TEAM_GROUP_COL is None:
        return None

    team_key = normalize_text(team_name)
    team_values = teams_df[TEAM_NAME_COL].astype(str).map(normalize_text)
    rows = teams_df[team_values == team_key]

    if rows.empty:
        return None
    return rows.iloc[0][TEAM_GROUP_COL]


def get_match_rows(team1, team2):
    team1_col = find_column(full_matches_df, ["team1", "home_team", "home"])
    team2_col = find_column(full_matches_df, ["team2", "away_team", "away"])

    if team1_col is None or team2_col is None:
        return full_matches_df.iloc[0:0].copy()

    first = full_matches_df[team1_col].astype(str).map(normalize_text)
    second = full_matches_df[team2_col].astype(str).map(normalize_text)
    a = normalize_text(team1)
    b = normalize_text(team2)

    return full_matches_df[
        ((first == a) & (second == b))
        | ((first == b) & (second == a))
    ].copy()


def format_match_record(match_row):
    team1_col = find_column(full_matches_df, ["team1", "home_team", "home"])
    team2_col = find_column(full_matches_df, ["team2", "away_team", "away"])
    score_value = match_row.get("score", "Not available")
    parsed_score = parse_nested_value(score_value)

    if isinstance(parsed_score, dict):
        score_text = (
            f"Full-time: {parsed_score.get('ft', 'Not available')}\n"
            f"Half-time: {parsed_score.get('ht', 'Not available')}"
        )
    else:
        score_text = value_to_text(score_value)

    fields = [
        ("Match", f"{match_row.get(team1_col, 'Unknown')} vs {match_row.get(team2_col, 'Unknown')}"
         if team1_col and team2_col else "Not available"),
        ("Date", value_to_text(match_row.get("date"))),
        ("Round", value_to_text(match_row.get("round"))),
        ("Time", value_to_text(match_row.get("time"))),
        ("Score", score_text),
        ("Venue", value_to_text(match_row.get("ground", match_row.get("venue")))),
        ("Attendance", value_to_text(match_row.get("attendance"))),
    ]
    return "\n".join(f"{label}: {value}" for label, value in fields)


# ---------------------------------------------------------------------
# Main question-answering function
# ---------------------------------------------------------------------
def ask_football(question):
    question = str(question or "").strip()
    if not question:
        return "Please enter a question."

    question_lower = question.lower()
    normalized_question = normalize_text(question)
    context = ""

    # 1. Team-specific squad count/list must be checked before general totals.
    mentioned_teams = find_mentioned_teams(question)
    asks_for_squad = any(
        keyword in normalized_question
        for keyword in ("squad", "players in", "players for", "team players")
    )

    count_requested = bool(re.search(
        r"\b(how many|total|number of|count of|count)\b",
        normalized_question,
    ))

    if count_requested and asks_for_squad and mentioned_teams:
        squad = get_team_players(mentioned_teams[0])
        return (
            f"{mentioned_teams[0]} has {len(squad)} player records "
            "in the supplied dataset."
        )

    # 2. Exact aggregate counts from complete DataFrames.
    if count_requested:
        count_items = [
            (r"\b(team|teams|country|countries)\b",
             f"Teams: {len(teams_df)} records"),
            (r"\b(player|players)\b",
             f"Players: {len(players_df)} records"),
            (r"\b(group|groups)\b",
             f"Groups: {TOTAL_GROUPS} distinct groups"),
            (r"\b(match|matches|game|games)\b",
             f"Matches: {len(matches_df)} records"),
            (r"\b(stadium|stadiums|venue|venues)\b",
             f"Stadiums: {len(stadiums_df)} records"),
            (r"\b(goal|goals)\b",
             f"Goals: {len(goals_df)} records"),
        ]

        matched_counts = [
            answer for pattern, answer in count_items
            if re.search(pattern, normalized_question)
        ]

        if matched_counts:
            return (
                "Dataset totals (calculated from the complete loaded "
                "DataFrames):\n" + "\n".join(matched_counts)
            )

    # 3. Direct team-to-group lookup.
    asks_group_assignment = (
        "which group" in normalized_question
        or "what group" in normalized_question
        or "group is" in normalized_question
        or "group does" in normalized_question
    )
    if asks_group_assignment and mentioned_teams:
        team_name = mentioned_teams[0]
        group_value = get_team_group(team_name)
        if group_value is None or pd.isna(group_value):
            return f"Group information for {team_name} is not recorded."
        return f"{team_name} is in Group {group_value}."

    # 4. Direct list of a specific team's complete squad.
    player_list_intent = any(
        phrase in normalized_question
        for phrase in (
            "all players", "list all players", "list of players",
            "every player", "complete player list", "player records",
            "show players", "squad", "players in", "players for",
        )
    )

    if player_list_intent and mentioned_teams:
        team_name = mentioned_teams[0]
        team_players = get_team_players(team_name)

        if team_players.empty:
            return (
                f"No player records for {team_name} were found using "
                f"the '{PLAYER_TEAM_COL}' column in the supplied players dataset."
            )

        return (
            f"Complete squad records for {team_name}: "
            f"{len(team_players)} players\n\n"
            + dataframe_to_text(team_players)
        )

    # 5. All-player list with batch/range support.
    all_player_intent = any(
        phrase in normalized_question
        for phrase in (
            "all players", "list all players", "list of players",
            "every player", "complete player list", "player records",
            "show players",
        )
    )

    if all_player_intent:
        start, end = 1, 50

        range_match = re.search(
            r"(?:players?|records?)\s*(\d+)\s*(?:to|-)\s*(\d+)",
            normalized_question,
        )
        if range_match:
            start = int(range_match.group(1))
            end = int(range_match.group(2))
        else:
            # Also accept requests such as "show batch 3" (50 records/batch).
            batch_match = re.search(r"\bbatch\s*(\d+)\b", normalized_question)
            if batch_match:
                batch_number = int(batch_match.group(1))
                if batch_number < 1:
                    return "Batch number must be 1 or greater."
                start = (batch_number - 1) * 50 + 1
                end = start + 49

        total = len(players_df)
        if start < 1 or start > total or end < start:
            return f"Invalid range. Available player records: 1 to {total}."

        end = min(end, total)
        next_instruction = (
            f"\n\nNext: ask for player records {end + 1} to "
            f"{min(end + 50, total)}."
            if end < total else "\n\nAll player records have been displayed."
        )

        return (
            f"Player records {start} to {end} of {total}\n\n"
            + dataframe_to_text(players_df.iloc[start - 1:end])
            + next_instruction
        )

    # 6. Direct complete team list.
    team_list_intent = any(
        phrase in normalized_question
        for phrase in (
            "all countries", "country names", "all country names",
            "all teams", "team names", "list of teams", "list all teams",
            "participating countries", "participating teams",
            "list teams", "list countries",
        )
    )
    if team_list_intent:
        columns = [TEAM_NAME_COL]
        if TEAM_GROUP_COL is not None:
            columns.append(TEAM_GROUP_COL)
        return (
            f"All {len(teams_df)} team records in the supplied dataset:\n\n"
            + dataframe_to_text(teams_df[columns])
        )

    # 7. Direct group roster, for example "List all teams in Group C".
    group_match = re.search(r"\bgroup\s+([a-l])\b", normalized_question)
    if group_match and (
        "team" in normalized_question
        or "country" in normalized_question
        or "list" in normalized_question
        or "which" in normalized_question
    ):
        if TEAM_GROUP_COL is not None:
            letter = group_match.group(1).upper()
            group_values = teams_df[TEAM_GROUP_COL].astype(str).str.upper().str.strip()
            group_rows = teams_df[group_values == letter]
            return (
                f"Teams in Group {letter}: {len(group_rows)}\n\n"
                + dataframe_to_text(group_rows)
            )

    # 8. Direct complete stadium list.
    stadium_list_intent = any(
        phrase in normalized_question
        for phrase in (
            "all stadiums", "list all stadiums", "list of stadiums",
            "stadium names", "show stadiums",
        )
    )
    if stadium_list_intent:
        return (
            f"All {len(stadiums_df)} stadium records in the supplied dataset:\n\n"
            + dataframe_to_text(stadiums_df)
        )

    # 9. Individual player lookup from the complete players DataFrame.
    if PLAYER_NAME_COL is not None:
        matched_player_rows = []
        for player_name in players_df[PLAYER_NAME_COL].dropna().astype(str):
            normalized_name = normalize_text(player_name)
            if len(normalized_name) >= 3 and normalized_name in normalized_question:
                matched_player_rows.append(player_name)

        if matched_player_rows:
            selected_names = set(matched_player_rows)
            player_rows = players_df[
                players_df[PLAYER_NAME_COL].astype(str).isin(selected_names)
            ]
            return (
                "Player information from the supplied dataset:\n\n"
                + dataframe_to_text(player_rows)
            )

    # 10. Direct goal-event lookup for a named match.
    goal_question = any(
        keyword in normalized_question
        for keyword in ("goal", "goals", "scored", "scorer", "scorers")
    )
    if goal_question and len(mentioned_teams) >= 2:
        team1, team2 = mentioned_teams[:2]
        first_team = goals_df["Team"].astype(str).map(normalize_text)
        match_key_a = normalize_text(f"{team1} vs {team2}")
        match_key_b = normalize_text(f"{team2} vs {team1}")
        match_values = goals_df["Match"].astype(str).map(normalize_text)

        goal_rows = goals_df[
            match_values.isin({match_key_a, match_key_b})
        ].copy()

        # If the user asks which player scored for one named team, narrow it.
        for team_name in (team1, team2):
            if re.search(
                r"\bfor\s+" + re.escape(normalize_text(team_name)) + r"\b",
                normalized_question,
            ):
                goal_rows = goal_rows[
                    goal_rows["Team"].astype(str).map(normalize_text)
                    == normalize_text(team_name)
                ]
                break

        if goal_rows.empty:
            return (
                f"No goal records for {team1} vs {team2} were found "
                "in the supplied dataset."
            )

        return (
            "Goal events recorded in the supplied dataset:\n\n"
            + dataframe_to_text(
                goal_rows[
                    ["Player", "Team", "Minute", "Own_Goal", "Penalty"]
                ]
            )
        )

    # 11. Direct match lookup for two named teams.
    match_question = (
        "match" in normalized_question
        or "attendance" in normalized_question
        or "score" in normalized_question
        or "result" in normalized_question
    )
    if match_question and len(mentioned_teams) >= 2:
        match_rows = get_match_rows(
            mentioned_teams[0], mentioned_teams[1]
        )
        if match_rows.empty:
            return (
                f"No match record for {mentioned_teams[0]} vs "
                f"{mentioned_teams[1]} was found in the supplied dataset."
            )

        return "\n\n".join(
            format_match_record(row)
            for _, row in match_rows.iterrows()
        )

    if match_question and len(mentioned_teams) < 2:
        # A general match question can still be answered through retrieval.
        pass

    # 12. Retrieval fallback for questions not covered by exact data lookups.
    try:
        retrieved_docs = retriever.invoke(question)
    except Exception as exc:
        return (
            "I could not retrieve the relevant dataset information. "
            f"Retrieval error: {type(exc).__name__}: {exc}"
        )

    context = "\n\n".join(
        document.page_content for document in retrieved_docs
    )

    if not context.strip():
        return "No relevant information was found in the supplied dataset."

    try:
        return rag_chain.invoke({
            "context": context[:30000],
            "question": question,
        })
    except Exception as exc:
        return (
            "I could not generate an answer at the moment. "
            f"Gemini error: {type(exc).__name__}: {exc}"
        )


# ---------------------------------------------------------------------
# Multilingual response selection and Gradio chat
# ---------------------------------------------------------------------
LANGUAGES = [
    "Automatic (same language as question)",
    "Arabic",
    "English",
    "Urdu",
    "Hindi",
    "French",
    "Spanish",
    "Portuguese",
    "German",
    "Chinese",
    "Japanese",
]

translation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a professional multilingual translator for a FIFA World Cup
chatbot. Translate the supplied answer into the requested language. Preserve
all facts, names, numbers, dates, scores, statistics, tables, bullets, headings,
and formatting. Do not add, remove, assume, invent, summarize, or shorten
information. For Arabic, use natural Modern Standard Arabic. Return only the
translated answer.""",
    ),
    (
        "human",
        "USER QUESTION:\n{question}\n\n"
        "REQUESTED RESPONSE LANGUAGE:\n{response_language}\n\n"
        "CHATBOT ANSWER:\n{answer}",
    ),
])

translation_chain = translation_prompt | llm | StrOutputParser()


def football_chat(message, history, response_language):
    answer = ask_football(message)

    print("USER QUESTION:", message)
    print("RAW ANSWER BEFORE TRANSLATION:", answer)
    print("SELECTED LANGUAGE:", response_language)

    if (
        response_language
        and response_language != "Automatic (same language as question)"
    ):
        try:
            answer = translation_chain.invoke({
                "question": message,
                "response_language": response_language,
                "answer": str(answer),
            })
        except Exception as exc:
            # Preserve the original factual answer if translation is unavailable.
            print("TRANSLATION ERROR:", repr(exc))
            answer = (
                str(answer)
                + "\n\n"
                + "Note: Translation was unavailable; the original answer is shown."
            )

    return str(answer)


# ZeroGPU startup marker: keep this registered event handler for the Space.
@spaces.GPU(duration=1)
def _zerogpu_startup_marker():
    return None


with gr.Blocks() as demo:
    gr.ChatInterface(
        fn=football_chat,
        title="FIFA World Cup 2026 Multilingual Chatbot",
        description=(
            "Ask questions about the supplied FIFA project datasets: "
            "teams, groups, players, matches, goals, and stadiums. "
            "Supports multiple response languages."
        ),
        additional_inputs=[
            gr.Dropdown(
                choices=LANGUAGES,
                value=LANGUAGES[0],
                label="Select Response Language",
            )
        ],
        examples=[
            ["How many teams are participating?", LANGUAGES[0]],
            ["Which group is Brazil in?", "English"],
            ["في أي مجموعة يقع منتخب البرازيل؟", "Arabic"],
            ["Tell me about Neymar.", "French"],
            ["Show the match details between Brazil and Morocco.", "English"],
            ["List all stadiums.", "Spanish"],
            ["List all players in Brazil's squad.", "English"],
        ],
    )

    hidden_gpu_marker = gr.Button(visible=False)
    hidden_gpu_marker.click(
        fn=_zerogpu_startup_marker,
        inputs=None,
        outputs=None,
        api_name=False,
    )


if __name__ == "__main__":
    demo.launch()
