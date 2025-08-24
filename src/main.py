from llama_index.llms.gemini import Gemini
from llama_index.core import Settings
from classes.Milvus import Milvus

import asyncio
import os
from dotenv import load_dotenv
from agent.gemin_code_doc_agent import GeminiCodeDocumentationReActAgent

load_dotenv()


async def main():

    # Initialize the Gemini Agent
    agent_app = GeminiCodeDocumentationReActAgent()

    agent_app.connect_milvus()
    agent_app.initialize_agent(model_name="models/gemini-1.5-flash")

    while True:
        user_query = input("Enter your query (or 'exit' to quit): ")
        if user_query.lower() == 'exit':
            break

        file_path = input(
            "Enter the file path (optional, press Enter to skip): ")
        file_path = file_path if file_path else None

        # Invoke the agent with the user query and optional file path
        response = await agent_app.invoke(user_query, file_path)


if __name__ == "__main__":
    llm = Gemini(
        model="models/gemini-1.5-flash",
        # uses GOOGLE_API_KEY env var by default
        api_key=os.getenv("GEMINI_API_KEY"),
    )
    print("----- Gemini LLM Initialized -----")
    Settings.llm = llm
    asyncio.run(main())
