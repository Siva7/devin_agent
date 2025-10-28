# AI System Backend

FastAPI backend with LangGraph and Google Gemini integration.

## Setup

1. Install dependencies:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Configure environment:
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

3. Run the server:
```bash
uvicorn main:app --reload
```

The API will be available at http://localhost:8000

## API Endpoints

- `GET /` - Root endpoint
- `GET /health` - Health check
- `POST /api/chat` - Chat with AI
  - Request: `{"message": "your message"}`
  - Response: `{"response": "AI response", "conversation_id": "id"}`
