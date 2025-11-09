import math
from langchain_ollama import ChatOllama
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents import initialize_agent, Tool, AgentType
llm=ChatOllama(model="mistral")
wiki=WikipediaAPIWrapper(lang="en")
def calculator(expr: str) -> str:
    try:
        result = eval(expr, {"__builtins__": {}})
        return str(result)
    except Exception as e:
        return f"Error: {e}"
tools=[
    Tool(
        name="Wikipedia",
        func=wiki.run,
        description="Look up factual information from Wikipedia."
    ),
    Tool(
        name="Calculator",
        func=calculator,
        description="Do arithmetic like +, -, *, /, **, sqrt()."
    ),
]
agent=initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)
if __name__ == "__main__":
    query = "What is 256km plus distance between sun and earth in km?"
    response = agent.run(query)
    print("\nFinal Answer:", response)