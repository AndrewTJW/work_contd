import ollama
from helper.helper_func import read_json_file, destructure_dict
from helper.cache_helpers import _load_cached_matrix, _save_matrix, _append_matrix
from pathlib import Path
from typing import Dict, Optional, Any, List
import pprint
from dataclasses import dataclass
import numpy as np

# declare constant
EMBEDDER_MODEL = 'qwen3-embedding:4b'
BASE_DIR = Path(__file__).parent.parent
DATA_PATH = BASE_DIR / 'data' / 'NEW2_selector_listbox.json'
NUM_OF_EMBED = 20
# declare class

@dataclass
class Vector:
    array_of_num: List[float]

def embed_text(arg_list_of_str_to_embed: List[str]) -> List[Vector]:
    batch_of_embedded_vector: List[Vector] = []
    print(f"\n\n--STARTING EMBEDDING PROCESS--\n\n")
    total = len(arg_list_of_str_to_embed)
    # for each string in the list embed each and everyone of them
    cached = _load_cached_matrix()
    already_done = 0 if cached is None else int(cached.shape[0])

    if already_done >= total:
        print(f"[Resume] Already embedded all items: {already_done}/{total}")
        return []

    start = already_done
    end = min(total, start + NUM_OF_EMBED)

    print(f"[Resume] cached_rows={already_done}, embedding range: [{start}:{end}] out of {total}")

    # ---- EMBED ONLY THE NEXT CHUNK ----
    new_rows = []  # will become np.ndarray (k, D)    
    
    '''
    batch_embedment = ollama.embed(
        model= EMBEDDER_MODEL,
        input= arg_list_of_str_to_embed
    )
    print(len(batch_embedment['embeddings']))
    '''  
    for i, text in enumerate(arg_list_of_str_to_embed[start:end], start=start): # for now embedding limited to 5 change the 
        try:
            print(f"\n[{i + 1}/{total} Embedding Text]")
            print(text[:1000])
            embed = ollama.embed(
                model= EMBEDDER_MODEL,
                input= text
            )
            vector = embed['embeddings'][0]
            print(f"Example componenet in vector: {vector[0]}")
            print(f"Length/Dimension of vector: {len(vector)}")
            print(vector)
            batch_of_embedded_vector.append(Vector(vector))
            new_mat = np.array(new_rows, dtype=np.float32)  # shape (k, D)
            combined = _append_matrix(cached, new_mat)
            _save_matrix(combined)
        except KeyboardInterrupt:
            print("\n[Interrupted] Progress has been saved up to the last completed embedding.")
            break
        # saved after every embedding

    print(f"\n---EMBEDDING COMPLETED---")
    print(f"[Resume] Saved embeddings: {combined.shape[0]}/{total}")

    return batch_of_embedded_vector

# test embed_text() 
# vectors = embed_text(list_of_text_to_embed)

def embed_query(arg_query:str):
    embedded_query = ollama.embed(
        model= EMBEDDER_MODEL,
        input= arg_query
    )
    query_vector = embedded_query['embeddings'][0]
    return Vector(query_vector)


# change this
'''
QUERY = "give me the helpbutton in the main window"

data = read_json_file(DATA_PATH)
list_of_text_to_embed = destructure_dict(data)
datasource_vectors = embed_text(list_of_text_to_embed)
query_vector = embed_query(QUERY)
'''
