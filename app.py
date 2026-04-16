from typing import TypedDict
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Gemini Model

llm = ChatGoogleGenerativeAI(
    model = "gemini-3.1-flash-lite-preview",
    temperature=0.3
)

# Shared State

class BookingState(TypedDict):
    user_message:str
    name: str
    date: str
    time: str
    status: str
    reply: str

#Step 1 Extract booking Details

def extract_details(state: BookingState):
    msg = state["user_message"]

    prompt = f"""
Extract booking details from this message.

Message: {msg}

Return exactly in this format:
name: ...
date: ...
time: ...

If missing, leave it blank.
"""

    response = llm.invoke(prompt)
    content = response.content

    # Convert Gemini/LangChain content into plain text
    if isinstance(content, str):
        result = content
    elif isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                # common LangChain content-block pattern
                if item.get("type") == "text" and "text" in item:
                    parts.append(item["text"])
                elif "text" in item:
                    parts.append(item["text"])
        result = "\n".join(parts)
    else:
        result = str(content)

    name = ""
    date = ""
    time = ""

    for line in result.splitlines():
        low = line.lower().strip()
        if low.startswith("name:"):
            name = line.split(":", 1)[1].strip()
        elif low.startswith("date:"):
            date = line.split(":", 1)[1].strip()
        elif low.startswith("time:"):
            time = line.split(":", 1)[1].strip()

    return {"name": name, "date": date, "time": time}

def check_details(state: BookingState):
    if state["name"] and state["date"] and state["time"]:
        return {"status": "complete"}
    return {"status": "missing"}

# Step 3A: ask for missing details
def ask_missing(state: BookingState):
    missing = []

    if not state["name"]:
        missing.append("name")
    if not state["date"]:
        missing.append("date")
    if not state["time"]:
        missing.append("time")

    return {"reply": f"I need your {', '.join(missing)} to complete the booking."}

# Step 3B: confirm booking
# def confirm_booking(state: BookingState):
#     return {
#         "reply": f"Your booking is confirmed for {state['name']} on {state['date']} at {state['time']}."
#     }


import json

def confirm_booking(state: BookingState):
    booking = {
        "name": state["name"],
        "date": state["date"],
        "time": state["time"]
    }

    with open("bookings.json", "a") as f:
        f.write(json.dumps(booking) + "\n")

    return {
        "reply": f"Booked for {state['name']} on {state['date']} at {state['time']}."
    }

# Router
def route_booking(state: BookingState):
    if state["status"] == "complete":
        return "confirm_booking"
    return "ask_missing"

# Build the graph
builder = StateGraph(BookingState)

builder.add_node("extract_details", extract_details)
builder.add_node("check_details", check_details)
builder.add_node("ask_missing", ask_missing)
builder.add_node("confirm_booking", confirm_booking)

builder.add_edge(START, "extract_details")
builder.add_edge("extract_details", "check_details")

builder.add_conditional_edges(
    "check_details",
    route_booking,
    {
        "confirm_booking": "confirm_booking",
        "ask_missing": "ask_missing",
    },
)

builder.add_edge("ask_missing", END)
builder.add_edge("confirm_booking", END)

graph = builder.compile()

# Run it
if __name__ == "__main__":
    msg = input("Enter booking request: ")

    result = graph.invoke(
        {
            "user_message": msg,
            "name": "",
            "date": "",
            "time": "",
            "status": "",
            "reply": "",
        }
    )

    print("\n" + result["reply"])