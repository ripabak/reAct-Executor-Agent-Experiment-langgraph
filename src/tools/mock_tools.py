from .base import BaseTool


class MockSearchTool(BaseTool):
    name = "search"
    description = "Search factual database for specific keywords. Use simple words like 'tokyo weather' or 'japan population'. Not for general overviews."

    def __init__(self, knowledge_base: dict[str, str] | None = None):
        self._knowledge = knowledge_base or {
            "weather tokyo": "Tokyo weather: 18°C, partly cloudy, humidity 65%",
            "population japan": "Japan population: approximately 125 million (2025)",
            "capital japan": "The capital of Japan is Tokyo, one of the 47 prefectures",
            "tokyo history": "Tokyo, originally called Edo, became Japan's capital in 1868 during the Meiji Restoration. It was rebuilt after the 1923 earthquake and WWII.",
            "japan language": "The official language of Japan is Japanese (Nihongo)",
            "japan currency": "The currency of Japan is the Japanese Yen (JPY)",
            "japan geography": "Japan is an archipelago of 6,852 islands. Four main islands: Honshu, Hokkaido, Kyushu, Shikoku.",
            "tokyo population": "Tokyo metro area: 37 million people, world's most populous.",
            "japan culture": "Japan blends ancient traditions (tea ceremony, calligraphy, kabuki) with modern pop culture (anime, manga, J-pop).",
            "tokyo attractions": "Shibuya Crossing, Senso-ji Temple, Tokyo Skytree, Imperial Palace, Akihabara.",
        }

    def execute(self, query: str) -> str:
        q = query.lower().strip().strip('"').strip("'")
        exact = self._knowledge.get(q)
        if exact:
            return exact
        for key, value in self._knowledge.items():
            if q in key or key in q:
                return value
        qwords = set(q.split())
        if len(qwords) == 1:
            word = next(iter(qwords))
            for key, value in self._knowledge.items():
                if word in key.split():
                    return value
        best = None
        best_score = 0
        for key, value in self._knowledge.items():
            kwords = set(key.split())
            overlap = len(qwords & kwords)
            if overlap >= 2 and overlap > best_score:
                best_score = overlap
                best = value
        if best:
            return best
        return f"No results found for: {query}"

    def add_knowledge(self, key: str, value: str) -> None:
        self._knowledge[key.lower()] = value


class MockCalculatorTool(BaseTool):
    name = "calculator"
    description = "Evaluate a mathematical expression. Input: a math expression string."

    def execute(self, query: str) -> str:
        try:
            result = eval(query, {"__builtins__": {}}, {})
            return str(result)
        except Exception as e:
            return f"Error evaluating expression: {e}"


class MockWeatherTool(BaseTool):
    name = "weather"
    description = "Get current weather for a city. Input: city name."

    def execute(self, query: str) -> str:
        weather_data = {
            "tokyo": "Tokyo: 18°C, partly cloudy, humidity 65%",
            "new york": "New York: 22°C, sunny, humidity 45%",
            "london": "London: 12°C, rainy, humidity 80%",
            "paris": "Paris: 16°C, overcast, humidity 70%",
        }
        return weather_data.get(
            query.lower().strip(),
            f"Weather data not available for: {query}",
        )
