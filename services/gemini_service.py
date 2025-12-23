import os
from services.tavily_service import tavily_search_content
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash",
#     temperature=0.7,
#     max_output_tokens=2048,
#     google_api_key=os.getenv("GEMINI_API_KEY")
#     )

llm = ChatOpenAI(
    model="gpt-4o-mini",     
    temperature=0.2,
    max_tokens=512,         
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# llm =ChatGroq(
#    model="llama-3.1-8b-instant",
#    temperature=0.2,
#    max_tokens=512,    
#    groq_api_key=os.getenv("GROQ_API_KEY") 
# )


llm_after_binding = llm.bind_tools([tavily_search_content])



