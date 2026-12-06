# FIFA World Cup 2026 AI Assistant

An AI-powered, multilingual chatbot that answers questions about FIFA
World Cup 2026 using a structured football dataset and a
Retrieval-Augmented Generation (RAG) workflow.

The application is built with Python, LangChain, Hugging Face sentence
embeddings, FAISS, Google Gemini, and Gradio. It is deployed as a
Hugging Face Space.

## Project overview

The chatbot lets users ask natural-language questions about:

-   National teams and group assignments
-   Players and available player details
-   Match information and results
-   Goal events and scorers
-   Stadiums and their available location details
-   Dataset totals and other information contained in the supplied files

The assistant retrieves relevant information from the project dataset
and uses Gemini to generate a grounded response. For supported
structured questions, the application also uses direct dataset lookups
so that counts and exact records do not depend only on semantic
retrieval.

> **Data note:** Answers reflect the contents of the project's supplied
> dataset. They should not be treated as independently verified live
> tournament information. If the dataset is updated, rebuild or reload
> the application's data and vector index as required.

## Technology stack

  Technology                                 Purpose
  ------------------------------------------ --------------------------------------------------
  Python                                     Application logic and data processing
  Pandas                                     Loading and working with CSV datasets
  LangChain                                  Document preparation, retrieval and LLM workflow
  Sentence Transformers                      Creating text embeddings
  `sentence-transformers/all-MiniLM-L6-v2`   Embedding model
  FAISS                                      Similarity search over embedded documents
  Google Gemini                              Natural-language answer generation
  Gradio                                     Chat interface and language selection
  Hugging Face Spaces                        Application hosting and deployment
  ZeroGPU (`spaces`)                         GPU-related Space integration where configured

## Dataset

The application loads the following CSV files from the
`FIFA_World_Cup_2026/` directory:

``` text
FIFA_World_Cup_2026/
├── teams.csv
├── players.csv
├── matches.csv
├── full_match_details.csv
├── groups.csv
└── stadiums.csv
```

Goal-event records are also prepared from the goal information available
in the match-details data.

The current dataset was checked in the project with these totals:

  Dataset item     Records
  -------------- ---------
  Teams                 48
  Players            1,248
  Matches              104
  Groups                12
  Stadiums              16
  Goal events          308

These are dataset record counts, not a claim that the data is a live
feed.

## How it works

1.  **Load data:** Pandas reads the CSV files into DataFrames.
2.  **Prepare documents:** Dataset rows are converted into text
    documents with source metadata.
3.  **Create embeddings:** The sentence-transformer model converts
    document text into numerical vectors.
4.  **Build the vector index:** FAISS stores the vectors and supports
    similarity search.
5.  **Retrieve context:** When a user asks a question, the retriever
    finds relevant documents.
6.  **Generate an answer:** The retrieved context is passed to Gemini
    with instructions to answer from the supplied information and avoid
    unsupported claims.
7.  **Handle structured questions:** For supported questions such as
    dataset totals, team groups, player lists, match records and goal
    events, the app can query the relevant DataFrame directly.
8.  **Respond in the selected language:** The Gradio interface supports
    a language choice, including automatic language handling.

### RAG workflow

``` tested
CSV datasets
     |
     v
Pandas DataFrames
     |
     v
LangChain Documents
     |
     v
Sentence Transformer Embeddings
     |
     v
FAISS Vector Database
     |
     v
User Question
     |
     v
Relevant Context Retrieval
     |
     v
Gemini + Grounded Prompt
     |
     v
Chatbot Response
```

## Features

-   Natural-language question answering
-   Retrieval-Augmented Generation using FAISS
-   Direct lookups for supported structured questions
-   Team, group, player, match, goal and stadium queries
-   Player-list responses in manageable batches
-   Multilingual response options
-   Gradio chat interface
-   Hugging Face Spaces deployment
-   API key managed through environment secrets rather than hard-coded
    in the source

## Example questions

``` tested
How many teams are recorded in the dataset?
Which group is Brazil in?
List the teams in Group C.
Tell me the available details about Neymar.
List the players in Brazil's squad.
Show the match details between Brazil and Morocco.
Who scored the goals in the Brazil vs Morocco match?
List all stadiums in the dataset.
```

The chatbot can also answer supported follow-up questions using the
conversation history provided by the chat interface.

## Run locally

1.  Clone or download this repository.
2.  Install the dependencies listed in `requirements.txt`.
3.  Ensure the `FIFA_World_Cup_2026/` directory contains all required
    CSV files.
4.  Set your Gemini API key as an environment variable.
5.  Run the application.

Example commands:

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_PROJECT_FOLDER>

pip install -r requirements.txt

# macOS / Linux
export GEMINI_API_KEY="your_api_key"

# Windows PowerShell
$env:GEMINI_API_KEY="your_api_key"

python app.py
```

Do not commit your real API key to GitHub. Use environment variables
locally and the Space's Secrets settings for Hugging Face deployment.

## Deployed on Hugging Face Spaces

1.  Create or open a Hugging Face Space.
2.  Select the Gradio SDK and the hardware supported by the application.
3.  Upload `app.py`, `requirements.txt`, `README.md`, and the
    `FIFA_World_Cup_2026/` dataset directory.
4.  Add `GEMINI_API_KEY` under the Space's **Settings → Secrets**.
5.  Commit the files and wait for the Space to build.
6.  Review the build logs and test the chatbot after it starts.

The application also uses the `spaces` package for its configured
ZeroGPU integration. The Space hardware and configuration must match the
code and dependency setup.

## Security

-   Keep API keys out of source code, notebooks, screenshots and Git
    history.
-   Store `GEMINI_API_KEY` as a secret in Hugging Face Spaces.
-   If a key has ever been exposed publicly, revoke it and create a
    replacement.
-   Do not publish private or licensed datasets unless you have
    permission to share them.

## Current validation

The deployed application was tested for:

-   Gemini response generation
-   FAISS-based retrieval
-   Follow-up questions in the chat
-   Dataset-based football questions

Additional validation should cover the exact player rosters, match
records, goal events and each supported response language after any
dataset or code update.

## Future improvements

-   Added scheduled dataset refreshes from trusted data sources.
-   Added source-level citations or record references to answers.
-   Added more robust filtering for player, team and match queries.
-   Added automated tests for dataset schemas, record counts and retrieval
    quality.
-   Added monitoring for API quota, latency and application errors.

## Disclaimer

This is an educational and portfolio project. Responses depend on the
data files supplied to the application and the behavior of the connected
language model. Verify important facts against official sources.
