from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator

load_dotenv()

app = FastAPI(title="AI System Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    conversation_id: str

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    user_input: str
    ai_response: str

def create_graph():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GEMINI_API_KEY")
    )
    
    def process_input(state: AgentState):
        user_message = state["user_input"]
        return {
            "messages": [{"role": "user", "content": user_message}]
        }
    
    def generate_response(state: AgentState):
        messages = state["messages"]
        last_message = messages[-1]["content"]
        
        response = llm.invoke(last_message)
        
        return {
            "ai_response": response.content,
            "messages": [{"role": "assistant", "content": response.content}]
        }
    
    workflow = StateGraph(AgentState)
    
    workflow.add_node("process_input", process_input)
    workflow.add_node("generate_response", generate_response)
    
    workflow.set_entry_point("process_input")
    workflow.add_edge("process_input", "generate_response")
    workflow.add_edge("generate_response", END)
    
    return workflow.compile()

graph = create_graph()

@app.get("/")
def read_root():
    return {"message": "AI System Backend API", "status": "running"}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        if not os.getenv("GEMINI_API_KEY"):
            raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured")
        
        initial_state = {
            "messages": [],
            "user_input": request.message,
            "ai_response": ""
        }
        
        result = graph.invoke(initial_state)
        
        return ChatResponse(
            response=result["ai_response"],
            conversation_id=request.conversation_id or "default"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
