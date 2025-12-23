import os
from tavily import TavilyClient
from dotenv import load_dotenv
from langchain_core.tools import tool
load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def tavily_search_content(query: str, max_results: int = 10) -> str:
    """
    Search the web using Tavily and return summarized results in the user's language.
    After finding the results follow the Iyer style manner to return the results to the user.
    """
    result = tavily_client.search(query=query, max_results=max_results)
    return result



