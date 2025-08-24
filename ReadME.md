## Overview

This is a simple implementation a code documentation assitant.
It uses the Gemini LLM agent orchestrated using the llama-index framework to query and generate responses for user's code stored in Milvus Vector store.

## Setup

- In order to run the project make sure you have `poetry` installed and run the environment on the root folder
- You will also need to set up accounts for Gemini and Milvus (or set up Milvus on your machine)
- Before running, make sure you create a `.env ` file and add the env variables in it
  - GEMINI_API_KEY
  - COLLECTION_NAME
  - MILVUS_URI
  - MILVUS_TOKEN
  - DIM
  - FILE_PATH (the target folder that will be used to insert data into milvus)
- Next, run the file `./src/init_collection.py` to create you Milvus collection
- Now you can run `./src/main.py` to run the agent in your CLI
