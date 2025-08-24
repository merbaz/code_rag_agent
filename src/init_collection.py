
import os
from classes.Milvus import Milvus


def project_init():
    """
    Initialize the collection and index and insert documents without pre-checks
    Only run this for a new collection or when you want to reset everything.
    """
    milvus = Milvus()
    milvus.connect(overwrite=True, dim=int(os.getenv("DIM", 768)))
    milvus.insert_data()


if __name__ == "__main__":
    project_init()
