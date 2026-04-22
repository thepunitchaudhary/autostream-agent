from agent import agent_reply

print("AutoStream Assistant (type 'exit' to quit)\n")

while True:
    try:
        user_input = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye!")
        break

    if not user_input:
        continue

    if user_input.lower() == "exit":
        print("Bot: Thanks for chatting. Goodbye!")
        break

    response = agent_reply(user_input)
    print(f"Bot: {response}\n")