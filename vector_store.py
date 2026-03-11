import os
import gc
import time
import pandas as pd
import torch
from tqdm.auto import tqdm

# Integrasi LangChain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from util import get_evidences_from_row

# Load Dataset
df = pd.read_csv("data/423-both-exist.csv")

# 1. Inisialisasi Model Embedding (Menggunakan E5)
# LangChain akan menangani pemindahan ke GPU secara otomatis jika tersedia
model_name = 'intfloat/multilingual-e5-large-instruct'
encode_kwargs = {'normalize_embeddings': True, 'batch_size': 32}
model_kwargs = {'device': 'cuda' if torch.cuda.is_available() else 'cpu'}

embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs,
    cache_folder="hf_cache"
)

print("Membangun Vector Store LangChain dan Menghitung Statistik...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", ".", " ", ""]
)

documents = []
total_ids = len(df)
total_evidences = 0
total_chunks = 0

for row in tqdm(df.itertuples(), total=total_ids, desc="Creating Documents"):
    evidence_list = get_evidences_from_row(row)
    num_evidences_in_row = len(evidence_list)
    total_evidences += num_evidences_in_row

    for e_idx, evidence in enumerate(evidence_list, 1):
        raw_evidence = f"passage: {evidence}"
        chunks = text_splitter.split_text(raw_evidence)
        num_chunks_in_evidence = len(chunks)
        total_chunks += num_chunks_in_evidence

        for c_idx, chunk in enumerate(chunks, 1):
            doc = Document(
                page_content=chunk,
                metadata={
                    "original_id": row.id,
                    "evidence_id": e_idx,
                    "chunk_id": c_idx,
                }
            )
            documents.append(doc)

# Kalkulasi Rata-rata
# Menghindari pembagian dengan nol jika dataset kosong
avg_evidence_per_id = total_evidences / total_ids if total_ids > 0 else 0
avg_chunk_per_evidence = total_chunks / total_evidences if total_evidences > 0 else 0
avg_chunk_per_id = total_chunks / total_ids if total_ids > 0 else 0

print("\n" + "="*40)
print("STATISTIK DATASET")
print("-" * 40)
print(f"Total ID (Baris)           : {total_ids}")
print(f"Total Evidence             : {total_evidences}")
print(f"Total Chunk (Dokumen)      : {total_chunks}")
print("-" * 40)
print(f"Rata-rata Evidence per ID  : {avg_evidence_per_id:.2f}")
print(f"Rata-rata Chunk per Evidence: {avg_chunk_per_evidence:.2f}")
print(f"Rata-rata Chunk per ID      : {avg_chunk_per_id:.2f}")
print("="*40)


# Konfigurasi
batch_size = 200
checkpoint_interval = 1000
vector_store = None
index_path = "./vector_store_chroma"

def get_start_index_from_drive(index_path, documents):
    """
    Mengecek jumlah data di Chroma dan menentukan start_index berikutnya.
    """
    if os.path.exists(os.path.join(index_path, "chroma.sqlite3")):
        # Muat index yang ada
        temp_vs = Chroma(
            persist_directory=index_path,
            embedding_function=embeddings
        )
        # Ambil jumlah vektor saat ini
        current_count = temp_vs._collection.count()

        print(f"Berhasil memuat {current_count} dokumen dari Drive.")

        if current_count >= len(documents):
            print("Proses indexing sudah selesai seluruhnya.")
            return None, temp_vs

        return current_count, temp_vs
    else:
        print("Indeks tidak ditemukan. Memulai proses dari awal.")
        return 0, None

# --- EKSEKUSI RESUME ---
start_pos, vector_store = get_start_index_from_drive(index_path, documents)

if start_pos is not None:
    print(f"Melanjutkan indexing dari posisi ke-{start_pos}...")

    # Loop Utama
    for i in tqdm(range(start_pos, len(documents), batch_size), desc="Proses Indexing"):
        batch_docs = documents[i : i + batch_size]

        try:
            if vector_store is None:
                vector_store = Chroma.from_documents(batch_docs, embeddings, persist_directory=index_path)
            else:
                vector_store.add_documents(batch_docs)

            # Checkpoint berkala (Chroma auto-persists ke disk)
            processed_now = i + len(batch_docs)
            if processed_now % checkpoint_interval == 0:
                print(f"Checkpoint: {processed_now} total dokumen tersimpan.")

            # Membersihkan sisa memori cache GPU/RAM
            gc.collect()

        except Exception as e:
            print(f"Terjadi kesalahan pada batch ke-{i}: {e}")
            # Chroma auto-persists, progres terakhir sudah tersimpan
            break

    # Chroma auto-persists ke persist_directory
    if vector_store:
        total_docs = vector_store._collection.count()
        print(f"Selesai. Total {total_docs} dokumen telah tersimpan di Drive.")