import dotenv
import os
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import (
    MetadataFilter,
    MetadataFilters,
    FilterOperator,
)
import json
from FileNode import FileNode
from dotenv import load_dotenv

load_dotenv()


FILE_TYPE_MAPPING = {
    '.py': 'python',
    '.js': 'javascript'
}


class Milvus():
    def __init__(self):
        print("---- Milvus Initialization ----")
        self.storage_ctx = None
        self.vector_store = None
        self.index = None
        self.embed_model = None

    def connect(self, overwrite: bool = False, dim: int = 768) -> VectorStoreIndex:
        self.vector_store = MilvusVectorStore(
            uri=os.getenv("MILVUS_URI"),
            token=os.getenv("MILVUS_TOKEN"),
            collection_name=os.getenv(
                "MILVUS_COLLECTION_NAME", "source_code_collection"),
            dim=dim,  # Vector dimension depends on the embedding model
            overwrite=overwrite,  # Drop collection if exists
        )
        self.storage_ctx = StorageContext.from_defaults(
            vector_store=self.vector_store)

        self.embed_model = GeminiEmbedding(
            model_name="models/embedding-001",  # Default Gemini embedding model
            api_key=os.getenv("GEMINI_API_KEY")
        )

        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.storage_ctx.vector_store,
            embed_model=self.embed_model,
            transformations=[],  # do not apply any transformations
            show_progress=True
        )

        print("----- Milvus Connected And Index Set Up-----")

        return self.index

    def insert_data(self):
        if (self.index is None):
            print("Index is not set up. Call connect() first.")
            return

        target_path = os.getenv("FILE_PATH")

        file_data = self._generate_file_nodes(folder_path=target_path)

        if not file_data:
            print("No files to process")
            return False

        client = self.index.vector_store.client
        nodes_to_insert = []
        delete_batch = []

        for file in file_data:
            # Single query for both checking and gathering deletable nodes
            collection_name = os.getenv(
                "MILVUS_COLLECTION_NAME", "source_code_collection")
            results = client.query(
                collection_name=collection_name,
                filter=f'file_path == "{file.file_path}"',
                output_fields=["_node_content", "file_last_updated_at"],
                limit=1000
            )

            needs_insert = True
            current_nodes = []

            for r in results:
                node_content = json.loads(r["_node_content"])
                # Check if exact same file version exists
                if float(r["file_last_updated_at"]) == file.file_last_updated_at:
                    needs_insert = False
                    break
                current_nodes.append(node_content["id_"])

            if needs_insert:
                if current_nodes:
                    delete_batch.extend(current_nodes)
                nodes_to_insert.extend(file.nodes)

        # Batch process deletions and inserts
        if delete_batch:
            print("---- Deleting Nodes ----")
            print(f"Deleting {len(delete_batch)} nodes")
            self.index.delete_nodes(node_ids=delete_batch)
        if nodes_to_insert:
            print("---- Inserting Nodes ----")
            print(f"Inserting {len(nodes_to_insert)} nodes")
            self.index.insert_nodes(nodes_to_insert)

        return bool(delete_batch or nodes_to_insert)

    def _generate_file_nodes(folder_path: str) -> list[FileNode]:

        nodes: list[FileNode] = []

        for root, _, files in os.walk(folder_path):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in FILE_TYPE_MAPPING:
                    file_path = os.path.join(root, file)
                    try:
                        file_node = FileNode(file_path)
                        nodes.append(file_node)
                    except Exception as e:
                        print(f"Skipping {file_path} due to error: {e}")

        return nodes

    def retrieve_nodes(self, query: str = None, file_path: str = None) -> list[TextNode]:
        if (query is None and file_path is None):
            return []
        if (query is None):
            # query all nodes for the file
            nodes = self._get_all_nodes_of_file(file_path)
            return nodes
        filters = None
        if (file_path is None):
            filters = MetadataFilters(
                filters=[
                    MetadataFilter(
                        key='metadata["file_path"]', value=file_path, operator=FilterOperator.EQ
                    )
                ]
            )

        retriever = self.index.as_retriever(
            similarity_top_k=10, filters=filters)

        nodes = retriever.retrieve()

        print(f"Retrieved {len(nodes)} nodes for file: {file_path}")

        return nodes

    def _get_all_nodes_of_file(self, file_path: str) -> list[TextNode]:
        client = self.vector_store.client
        print("---- Querying Directly From Milvus Collection ----")
        print("Running query:")
        print(
            f'file_path == "{file_path}"')
        results = client.query(
            collection_name="source_code_collection",
            filter=f'file_path == "{file_path}"',
            output_fields=["text", "_node_content"],
            limit=1000
        )
        if not results:
            print(f"No results found for file: {file_path}")
            return []

        print(f"Found {len(results)} results for file: {file_path}")

        # Convert to TextNode objects
        text_nodes = [
            TextNode(
                text=r["text"],
                metadata=(json.loads(r["_node_content"]))["metadata"]
            )
            for r in results
        ]

        return text_nodes
