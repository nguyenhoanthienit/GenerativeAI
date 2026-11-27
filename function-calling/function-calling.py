from pprint import pprint
import json
from openai import OpenAI

# Implement 3 functions


def get_current_weather(location: str, unit: str):
    """Get the current weather in a given location"""
    # Hardcoded response for demo purposes
    return "Freezing cold, 7 degrees C"


def get_stock_price(symbol: str):
    # Do nothing, leave the function empty
    pass


# Exercise 2: Implement the `view_website` function, using `requests` and JinaAI to read markdown from a URL
def view_website(url: str):
    # Do nothing, leave the function empty
    pass


# Exercise 1: Instead of writing the `tools` object by hand, revisit the previous lesson and use `inspect` and `TypeAdapter` to define `tools`
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "The temperature unit"
                    }
                },
                "required": ["location", "unit"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the current stock price of a given symbol",
            "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "view_website",
            "description": "View a website",
            "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}
        }
    }
]

# https://platform.openai.com/api-keys
client = OpenAI(
    api_key='sk-proj-XXXX',
)
COMPLETION_MODEL = "gpt-4o-mini"

messages = [{"role": "user", "content": "What is the weather like in Hanoi today?"}]

print("Step 1: Send the message to the LLM")
pprint(messages)

response = client.chat.completions.create(
    model=COMPLETION_MODEL,
    messages=messages,
    tools=tools
)

print("Step 2: The LLM reads and analyzes the context")
pprint(response)

print("Step 3: Get the result from the LLM")
tool_call = response.choices[0].message.tool_calls[0]

pprint(tool_call)
arguments = json.loads(tool_call.function.arguments)

print("Step 4: Run get_current_weather on the local machine")

if tool_call.function.name == 'get_current_weather':
    weather_result = get_current_weather(
        arguments.get('location'), arguments.get('unit'))
    # Or, equivalently
    # weather_result = get_current_weather(**arguments)
    print(f"Step 4 result: {weather_result}")

    print("Step 5: Send the result back to the LLM")
    messages.append(response.choices[0].message)
    messages.append({
        "role": "tool",
        "content": weather_result,
        "tool_call_id": tool_call.id
    })

    pprint(messages)

    final_response = client.chat.completions.create(
        model=COMPLETION_MODEL,
        messages=messages
        # No tools needed here, since we don't need to call any more functions
    )
    print(
        f"Final result from the LLM: {final_response.choices[0].message.content}.")
