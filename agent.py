import json
import os
from typing import TypedDict, Annotated, List
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

load_dotenv()

with open("knowledge_base.json") as f:
    kb = json.load(f)

KB_TEXT = f"""
AutoStream Pricing & Plans:
- Basic Plan: {kb['plans']['basic']['price']}, {kb['plans']['basic']['videos']}, {kb['plans']['basic']['resolution']} resolution
- Pro Plan: {kb['plans']['pro']['price']}, {kb['plans']['pro']['videos']}, {kb['plans']['pro']['resolution']} resolution, Features: {', '.join(kb['plans']['pro']['features'])}

Company Policies:
- Refund Policy: {kb['policies']['refund']}
- Support Policy: {kb['policies']['support']}
"""

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
)


class AgentState(TypedDict):
    messages: Annotated[List, add_messages]
    intent: str
    lead_mode: bool
    name: str | None
    email: str | None
    platform: str | None
    lead_captured: bool


@tool
def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """Captures lead information after collecting name, email, and platform."""
    print(f"\nLead captured successfully: {name}, {email}, {platform}\n")
    return f"Lead captured successfully: {name}, {email}, {platform}"


def detect_intent_node(state: AgentState) -> AgentState:
    last_message = state["messages"][-1].content

    prompt = f"""Classify the following user message into exactly one of these intents:
- greeting: casual hello or hi
- product_query: asking about pricing, features, plans, refunds, or support
- high_intent: user wants to buy, subscribe, try, or sign up
- other: anything else

User message: "{last_message}"

Respond with only the intent label (one word, lowercase)."""

    response = llm.invoke([HumanMessage(content=prompt)])
    intent = response.content.strip().lower()

    if intent not in ["greeting", "product_query", "high_intent", "other"]:
        intent = "other"

    return {**state, "intent": intent}


def rag_response_node(state: AgentState) -> AgentState:
    last_message = state["messages"][-1].content
    history = state["messages"][:-1]

    system_prompt = f"""You are AutoStream's helpful sales assistant. Answer questions using ONLY the knowledge base below.
Be concise, friendly, and accurate. If something isn't in the knowledge base, say you don't have that info.

KNOWLEDGE BASE:
{KB_TEXT}"""

    messages = [SystemMessage(content=system_prompt)] + history + [HumanMessage(content=last_message)]
    response = llm.invoke(messages)

    return {**state, "messages": state["messages"] + [AIMessage(content=response.content)]}


def greeting_node(state: AgentState) -> AgentState:
    response = AIMessage(content="Hi! Welcome to AutoStream. I can help you with pricing, features, or getting started. What would you like to know?")
    return {**state, "messages": state["messages"] + [response]}


def high_intent_node(state: AgentState) -> AgentState:
    response = AIMessage(content="That's great! I'd love to get you started. Let me collect a few quick details.\n\nWhat's your full name?")
    return {**state, "lead_mode": True, "messages": state["messages"] + [response]}


def lead_collection_node(state: AgentState) -> AgentState:
    last_message = state["messages"][-1].content

    if state["name"] is None:
        new_state = {**state, "name": last_message}
        response = AIMessage(content="Got it! What's your email address?")
        return {**new_state, "messages": state["messages"] + [response]}

    elif state["email"] is None:
        new_state = {**state, "email": last_message}
        response = AIMessage(content="Which platform do you mainly create content on? (e.g. YouTube, Instagram, TikTok)")
        return {**new_state, "messages": state["messages"] + [response]}

    elif state["platform"] is None:
        platform = last_message.capitalize()
        new_state = {**state, "platform": platform}

        mock_lead_capture.invoke({
            "name": new_state["name"],
            "email": new_state["email"],
            "platform": platform
        })

        response = AIMessage(
            content=f"You're all set, {new_state['name']}! Our team will reach out to you soon.\n\nLet me know if you have any other questions about AutoStream."
        )
        return {**new_state, "messages": state["messages"] + [response], "lead_captured": True, "lead_mode": False}

    return state


def fallback_node(state: AgentState) -> AgentState:
    response = AIMessage(content="Could you rephrase that? I can help with pricing, features, or signing up for AutoStream.")
    return {**state, "messages": state["messages"] + [response]}


def router(state: AgentState) -> str:
    if state.get("lead_mode") and not state.get("lead_captured"):
        return "lead_collection"

    intent = state.get("intent", "other")
    if intent == "greeting":
        return "greeting"
    elif intent == "product_query":
        return "rag_response"
    elif intent == "high_intent":
        return "high_intent"
    else:
        return "fallback"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("detect_intent", detect_intent_node)
    graph.add_node("greeting", greeting_node)
    graph.add_node("rag_response", rag_response_node)
    graph.add_node("high_intent", high_intent_node)
    graph.add_node("lead_collection", lead_collection_node)
    graph.add_node("fallback", fallback_node)

    graph.set_entry_point("detect_intent")

    graph.add_conditional_edges("detect_intent", router, {
        "greeting": "greeting",
        "rag_response": "rag_response",
        "high_intent": "high_intent",
        "lead_collection": "lead_collection",
        "fallback": "fallback",
    })

    graph.add_edge("greeting", END)
    graph.add_edge("rag_response", END)
    graph.add_edge("high_intent", END)
    graph.add_edge("lead_collection", END)
    graph.add_edge("fallback", END)

    return graph.compile()


_graph = build_graph()

_state: AgentState = {
    "messages": [],
    "intent": "",
    "lead_mode": False,
    "name": None,
    "email": None,
    "platform": None,
    "lead_captured": False,
}


def agent_reply(user_input: str) -> str:
    global _state
    _state["messages"] = _state["messages"] + [HumanMessage(content=user_input)]
    _state = _graph.invoke(_state)
    return _state["messages"][-1].content