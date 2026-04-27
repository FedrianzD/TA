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
    persist_directory="./vector_store_chroma_1000",
    embedding_function=embeddings,
)