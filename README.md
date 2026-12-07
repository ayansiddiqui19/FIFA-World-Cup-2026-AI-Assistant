## 🚀 Live Demo

[Click here to try the FIFA World Cup 2026 AI Assistant](https://huggingface.co/spaces/siddiqui19/fifa-world-cup-2026-ai-assistant)

FIFA World Cup 2026 AI Assistant
Live demo: Open the FIFA World Cup 2026 AI
Assistant

A multilingual AI chatbot that answers natural-language questions about
FIFA World Cup 2026 using a structured football dataset and a
Retrieval-Augmented Generation (RAG) workflow.

Built with Python, Pandas, LangChain, Hugging Face sentence embeddings,
FAISS, Google Gemini and Gradio. Deployed on Hugging Face Spaces.
Try the live chatbot
Open the deployed Hugging Face
Space
and try:
- How many teams are recorded in the dataset?
- Which group is Brazil in?
- List the teams in Group C.
- Tell me the available details about Neymar.
- List the players in Brazil's squad.
- Show the match details between Brazil and Morocco.
- Who scored the goals in the Brazil vs Morocco match?
- List all stadiums in the dataset.
Project overview
The chatbot answers questions about teams, groups, players, matches,
goal events and stadiums. It retrieves relevant information from the
supplied dataset and uses Gemini to generate grounded natural-language
responses. Supported structured questions can also use direct DataFrame
lookups for exact counts and records.
Data note: Answers reflect the supplied project dataset. This is
not a live data feed or independent verification of official
tournament information. The dataset may contain planned, illustrative
or otherwise unverified records.

Technology stack
  Technology                                 Role
  Python                                     Application logic
Pandas                                     CSV loading and data processing
LangChain                                  Document preparation and retrieval workflow
Hugging Face Sentence Transformers         Text embeddings
sentence-transformers/all-MiniLM-L6-v2   Embedding model
FAISS                                      Vector similarity search
Google Gemini                              Natural-language answer generation
Gradio                                     Chat interface and language selection
Hugging Face Spaces                        Application hosting
spaces                                   Configured ZeroGPU integration
Dataset
The application reads these files from FIFA_World_Cup_2026/:
FIFA_World_Cup_2026/
├── teams.csv
├── players.csv
├── matches.csv
├── full_match_details.csv
├── groups.csv
└── stadiums.csv
Goal-event records are prepared from goal information in the
match-details data.
Dataset totals checked during project testing
  Dataset item     Records
  Teams                 48
Players            1,248
Matches              104
Groups                12
Stadiums              16
Goal events          308

These are counts from the project dataset, not independently verified
live tournament statistics.
Architecture
                 FIFA CSV DATASETS
                         |
                         v
                 Pandas DataFrames
                    /         \\
                   v           v
          Structured       LangChain
           lookups         Documents
                              |
                              v
                     Sentence Transformers
                              |
                              v
                         Embeddings
                              |
                              v
                         FAISS Index
                              |
User question ----------> Retriever
                              |
                              v
                       Retrieved context
                              |
                              v
                    Gemini + grounded prompt
                              |
                              v
                        Chatbot answer
                              |
                              v
                  Gradio multilingual interface
How it works
1. Pandas loads the CSV files into DataFrames.
2. Dataset rows are converted into LangChain documents with source
   metadata.
3. all-MiniLM-L6-v2 converts document text into vector embeddings.
4. FAISS stores the vectors and enables similarity search.
5. The retriever finds documents relevant to the user's question.
6. Retrieved context is sent to Gemini with instructions to stay
   grounded in the supplied information.
7. Supported structured questions can use direct DataFrame lookups.
8. Gradio presents the chatbot and language-selection interface.
Features
- Natural-language question answering
- RAG retrieval using FAISS
- Direct lookups for supported structured questions
- Team, group, player, match, goal and stadium queries
- Player-list responses in batches
- Multilingual response options
- Follow-up conversation support
- Gradio interface
- Hugging Face Spaces deployment
- API key supplied through environment secrets
Repository structure
FIFA-World-Cup-2026-AI-Assistant/
├── app.py
├── requirements.txt
├── README.md
└── FIFA_World_Cup_2026/
    ├── teams.csv
    ├── players.csv
    ├── matches.csv
    ├── full_match_details.csv
    ├── groups.csv
    └── stadiums.csv
Run locally
1. Clone the repository.
2. Install dependencies from requirements.txt.
3. Ensure the dataset folder and required CSV files are present.
4. Set your Gemini API key as an environment variable.
5. Run the application.
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_PROJECT_FOLDER>
pip install -r requirements.txt
Windows PowerShell
$env:GEMINI_API_KEY="your_api_key"
python app.py
macOS / Linux
export GEMINI_API_KEY="your_api_key"
python app.py
Never commit a real API key, .env file or credentials to GitHub.
Hugging Face Spaces deployment
Live application: FIFA World Cup 2026 AI
Assistant

Deployment setup: 1. Create or open a Hugging Face Space using the
Gradio SDK. 2. Upload app.py, requirements.txt, README.md and the
dataset directory. 3. Add GEMINI_API_KEY under Settings → Secrets.
4. Ensure the Space hardware/configuration is compatible with the
application's spaces ZeroGPU integration. 5. Commit the files, review
build logs and test the chatbot.
Validation performed
The deployed application was tested for Gemini response generation,
FAISS-based retrieval, follow-up questions, dataset-based football
questions and a Running deployment status.

Repeat tests after changes to code, dependencies or datasets, especially
for exact player rosters, match records, goal events and supported
languages.
Security
- Never publish API keys in source code, notebooks, screenshots or Git
  history.
- Store GEMINI_API_KEY as a Hugging Face Space secret.
- If a key is exposed, revoke it and create a replacement.
- Publish only datasets you have permission to share.
Future improvements
- Refresh datasets from trusted sources and track update dates.
- Add source references to answers.
- Expand automated tests for data schemas, counts and retrieval
  quality.
- Improve handling of ambiguous player and team names.
- Monitor API quota, latency and application errors.
Disclaimer
This is an educational and portfolio project. Answers depend on the
supplied data files and the connected language model. Verify important
facts against official sources.
