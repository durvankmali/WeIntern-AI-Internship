from .chatbot import get_response, load_intents


def main() -> None:
    try:
        data = load_intents()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not load intents.json: {error}") from error

    print("CampusConnect - Placement Assistant")
    print("Placement details are examples for a sample drive.")
    print("Type 'help' for topics or 'exit' to quit.\n")

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCampusConnect: Goodbye!")
            break

        if not message:
            print("CampusConnect: Please enter a message.")
            continue

        tag, reply = get_response(message, data)
        print(f"CampusConnect: {reply}")

        if tag == "farewell":
            break


if __name__ == "__main__":
    main()
