# AutoStream – Social-to-Lead Agentic Workflow

A conversational AI agent built for AutoStream, a fictional SaaS product for automated video editing. The agent handles product queries, detects when a user is ready to sign up, and captures their details through a structured flow.

Built as part of the ServiceHive Machine Learning Intern assignment.

---

## How to Run Locally

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/autostream-agent.git
cd autostream-agent
```

**2. Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate       # Mac/Linux
venv\Scripts\activate          # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add your API key**
```bash
cp .env.example .env
```
Open `.env` and paste your Groq API key. You can get one free at https://console.groq.com.

**5. Start the agent**
```bash
python app.py
```

---

## Sample Conversation

```
You: Hi
Bot: Hi! Welcome to AutoStream. I can help you with pricing, features, or getting started. What would you like to know?

You: What plans do you offer?
Bot: We have two plans: 

1. Basic Plan: $29/month, 10 videos/month, 720p resolution
2. Pro Plan: $79/month, Unlimited videos, 4K resolution, with additional features like AI captions, Priority rendering, and Advanced analytics.

Which one sounds interesting to you?

You: I want to try the pro plan for my youtube channel
Bot: That's great! I'd love to get you started. Let me collect a few quick details.

What's your full name?

You: Punit
Bot: Got it! What's your email address?

You: punit@gmail.com
Bot: Which platform do you mainly create content on? (e.g. YouTube, Instagram, TikTok)

You: Youtube

Lead captured successfully: Punit, punit@gmail.com, Youtube

Bot: You're all set, Punit! Our team will reach out to you soon.

Let me know if you have any other questions about AutoStream.

You: Thanks
Bot: Could you rephrase that? I can help with pricing, features, or signing up for AutoStream.

You: Bye
Bot: Could you rephrase that? I can help with pricing, features, or signing up for AutoStream.

You: 
Goodbye!
```

---

## Architecture

The agent is built using **LangGraph** with **Groq (Llama3-8b)** as the LLM.

I chose LangGraph because it lets you define the agent as an explicit state machine with typed nodes and conditional edges. This makes the conversation flow predictable and easy to debug — especially important for a lead capture workflow where order matters (name → email → platform must happen in sequence). Unlike just chaining LLM calls, LangGraph gives you full control over when tools fire and how state evolves across turns.

State is managed through a `TypedDict` called `AgentState` that holds the full message history, current intent, lead mode flag, and all collected lead fields. This state object is passed into the graph on every turn and updated by whichever node handles the message. Because the entire history is in state, the agent remembers everything across 5–6+ turns without any external memory store.

The knowledge base is a local JSON file. On each product query, the relevant content is injected into the LLM's system prompt, which is a lightweight form of RAG that works well for a small, structured knowledge base like this one.

The `mock_lead_capture` function is wrapped as a LangChain tool and is only called inside `lead_collection_node` after all three fields are confirmed — so there's no risk of it firing early.

---

## WhatsApp Integration

To connect this agent to WhatsApp, I would use the Twilio WhatsApp API with a webhook-based setup.

The flow would work like this: when a user sends a WhatsApp message, Twilio forwards it as a POST request to a backend server (built with FastAPI or Flask). The server extracts the message and user ID, retrieves that user's `AgentState` from a Redis store, passes the message to `agent_reply()`, gets the response, saves the updated state back to Redis, and sends the reply through the Twilio API back to the user.

```
User (WhatsApp)
     ↓
Twilio Webhook → POST /webhook
     ↓
FastAPI Server
     ↓ load state from Redis (keyed by phone number)
agent_reply(user_input)
     ↓ save updated state to Redis
Twilio API → User (WhatsApp)
```

Using Redis for state storage means each user's conversation persists across server restarts and the system can handle multiple users simultaneously.

---

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.9+ |
| LLM | Groq – llama-3.3-70b-versatile |
| Agent Framework | LangGraph + LangChain |
| State Management | LangGraph StateGraph (TypedDict) |
| Knowledge Base | Local JSON (injected as RAG context) |
| Tool Execution | LangChain `@tool` decorator |
