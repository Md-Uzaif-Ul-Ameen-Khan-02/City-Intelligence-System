from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient


# ==========================================
# API CONFIGURATION
# ==========================================

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


# ==========================================
# WEATHER TOOL
# ==========================================

@tool
def get_weather(city: str) -> dict:
    """
    Get current weather conditions of an Indian city.
    """

    if not OPENWEATHER_API_KEY:
        return {"error": "OpenWeather API key is missing."}

    try:
        geo_url = "https://api.openweathermap.org/geo/1.0/direct"

        geo_params = {
            "q": f"{city},IN",
            "limit": 1,
            "appid": OPENWEATHER_API_KEY
        }

        geo_response = requests.get(
            geo_url,
            params=geo_params,
            timeout=10
        )

        geo_response.raise_for_status()

        locations = geo_response.json()

        if not locations:
            return {"error": f"Location not found: {city}"}

        lat = locations[0]["lat"]
        lon = locations[0]["lon"]

        weather_url = "https://api.openweathermap.org/data/2.5/weather"

        weather_params = {
            "lat": lat,
            "lon": lon,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric"
        }

        response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        return {
            "city": data["name"],
            "temperature": data["main"]["temp"],
            "feels_like": data["main"]["feels_like"],
            "humidity": data["main"]["humidity"],
            "weather": data["weather"][0]["description"],
            "wind_speed": data["wind"]["speed"],
            "pressure": data["main"]["pressure"]
        }

    except requests.RequestException as e:
        return {"error": f"Weather API request failed: {str(e)}"}

    except (KeyError, IndexError, ValueError) as e:
        return {"error": f"Unexpected weather response: {str(e)}"}


# ==========================================
# TAVILY NEWS CLIENT
# ==========================================

client = TavilyClient(api_key=TAVILY_API_KEY) if TAVILY_API_KEY else None


# ==========================================
# NEWS SEARCH TOOL
# ==========================================

@tool
def search_city_news(city: str) -> dict:
    """
    Search for the latest news and important updates
    about a particular Indian city.
    """

    if not TAVILY_API_KEY or client is None:
        return {"error": "Tavily API key is missing."}

    try:
        query = (
            f"Latest news, breaking news and important "
            f"local updates in {city}, India"
        )

        response = client.search(
            query=query,
            search_depth="advanced",
            topic="news",
            time_range="day",
            max_results=10,
            include_answer=False,
            include_raw_content=False
        )

        news_articles = []

        for article in response.get("results", []):

            news_articles.append({
                "title": article.get("title"),
                "description": article.get("content"),
                "url": article.get("url"),
                "published_date": article.get("published_date"),
                "source": article.get("url")
            })

        if not news_articles:
            return {
                "city": city,
                "message": "No recent news articles found.",
                "articles": []
            }

        return {
            "city": city,
            "total_articles": len(news_articles),
            "articles": news_articles
        }

    except Exception as e:
        return {"error": f"News search failed: {str(e)}"}


# ==========================================
# LLM CONFIGURATION
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-helium",
    thinking_level="low"
)


# ==========================================
# TOOL REGISTRY
# ==========================================

tools = {
    "get_weather": get_weather,
    "search_city_news": search_city_news
}

llm_with_tool = llm.bind_tools([
    get_weather,
    search_city_news
])


# ==========================================
# AGENT LOOP
# ==========================================

messages = []

print("\n" + "=" * 55)
print("             CITY INTELLIGENCE SYSTEM")
print("=" * 55)
print(" Get latest Indian city weather and news updates.")
print(" Type 'exit' to quit.")
print("=" * 55)


while True:

    user_input = input("\nYou: ").strip()

    if user_input.lower() == "exit":
        print("\nAgent: Thank you for using City Intelligence System!")
        break

    if not user_input:
        continue

    messages.append(HumanMessage(content=user_input))

    while True:

        result = llm_with_tool.invoke(messages)

        messages.append(result)

        if result.tool_calls:

            for tool_call in result.tool_calls:

                tool_name = tool_call["name"]

                print(f"\n[TOOL REQUEST] {tool_name}")

                confirm = input(
                    f"Agent wants to execute {tool_name}. Approve (yes/no): "
                ).strip().lower()

                if confirm != "yes":

                    print("[SYSTEM] Tool execution denied.")

                    tool_result = {
                        "error": f"User denied execution of {tool_name}."
                    }

                else:

                    print(f"[SYSTEM] Executing {tool_name}...")

                    tool_result = tools[tool_name].invoke(
                        tool_call["args"]
                    )

                    print("[SYSTEM] Tool execution completed.")

                messages.append(
                    ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_call["id"]
                    )
                )

            continue

        else:

            print("\n" + "=" * 55)
            print("CITY INTELLIGENCE REPORT")
            print("=" * 55)

            def print_response(content):

                if isinstance(content, str):
                    print(content)
                    return

                if isinstance(content, list):
                    for block in content:

                        if isinstance(block, dict):
                            if block.get("type") == "text":
                                print(block.get("text", ""), end="")

                        elif isinstance(block, str):
                                print(block, end="")

                    print()

            print_response(result.content)

            print("=" * 55)

            break
