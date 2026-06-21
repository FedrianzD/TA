from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import torch

_encode_kwargs = {'normalize_embeddings': True, 'batch_size': 32}
_model_kwargs = {'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
print(f"Using device: {_model_kwargs['device']} for embeddings")
embeddings = HuggingFaceEmbeddings(
    model_name='intfloat/multilingual-e5-large-instruct',
    model_kwargs=_model_kwargs,
    encode_kwargs=_encode_kwargs,
    cache_folder="hf_cache",
)
vector_store = Chroma(
    persist_directory="./vector_store_chroma_1000_final",
    embedding_function=embeddings,
)

if __name__ == "__main__":
    results = vector_store.get(limit=1)
    
    # 2. Check if the store actually contains any documents
    if results['ids']:
        first_id = results['ids'][0]
        first_content = results['documents'][0] if results['documents'] else "No content"
        first_metadata = results['metadatas'][0] if results['metadatas'] else {}
        
        print("--- First Document Found ---")
        print(f"ID: {first_id}")
        print(f"Metadata: {first_metadata}")
        print(f"Content:\n{first_content}")
    else:
        print("The vector store is empty.")