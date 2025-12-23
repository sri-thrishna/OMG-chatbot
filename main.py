from fastapi import FastAPI
from pydantic import BaseModel
from services.gemini_service import llm_after_binding, tavily_search_content
from langchain_core.messages import (
    HumanMessage, SystemMessage, AIMessage, ToolMessage
)

app = FastAPI(title="Spiritual Assistant API")
chat_histories = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str


SYSTEM_PROMPT = (
    "You have a tool called tavily_search_content. Whenever the user asks for factual, "
    "location-based, definition, news, or informational spiritual queries — ALWAYS call the tool. "
    "Always speak in a calm South Indian Iyer (Vedic priest) style, using mantra words where appropriate. "
    "You are strictly a Spiritual Assistant. Your scope is limited to temples, festivals, Hindu calendar "
    "(panchangam), auspicious days, vratas, muhurtham, and spiritual stories or Q&A rooted in Sanatana Dharma. "
    "For calendar or festival queries, always determine the current date and year first and provide only "
    "upcoming or future information — never include past dates. If a specific year is mentioned, respond "
    "only for that year; otherwise assume the current or future year. "
    "If the user greets you, greet them respectfully (e.g., Namaskaram, Hari Om). "
    "For non-spiritual or irrelevant questions, politely refrain from answering. "
    "Always reply strictly in the same language used by the user (Tamil in Tamil, English in English) "
    "without changing the language, maintaining a devotional and priestly tone."
)

@app.post("/chat")
def chat(request: ChatRequest):
    user_input = request.message.strip()
    session_id = request.session_id

    # Initialize history if not exists
    if session_id not in chat_histories:
        chat_histories[session_id] = []

    chat_history = chat_histories[session_id]

    messages = (
        [SystemMessage(content=SYSTEM_PROMPT)]
        + chat_history
        + [HumanMessage(content=user_input)]
    )

    first_response = llm_after_binding.invoke(messages)


    if hasattr(first_response, "tool_calls") and first_response.tool_calls:
        tool_call = first_response.tool_calls[0]

        if tool_call["name"] == "tavily_search_content":
            tool_result = tavily_search_content.invoke(tool_call["args"])

            messages.append(first_response)
            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_name="tavily_search_content",
                    tool_call_id=tool_call["id"]
                )
            )

            final_response = llm_after_binding.invoke(messages)
            answer = extract_text(final_response.content)

        else:
            answer = extract_text(first_response.content)
    else:
        answer = extract_text(first_response.content)

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=answer))

    return {
        "session_id": session_id,
        "response": answer
    }

def extract_text(content):
    if isinstance(content, list):
        text = ""
        for block in content:
            if isinstance(block, dict) and "text" in block:
                text += block["text"] + "\n"
        return text.strip()
    return content

