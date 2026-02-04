from helper.helper_func import read_json_file, destructure_dict
from helper.embedder import embed_text, embed_query
from helper.faiss_index import create_faiss_index
from helper.tranform_cosine import convert_to_numpy_arr, convert_query_to_numpy_arr, normalize_for_cosine_similarity_search

from pathlib import Path
from typing import Dict, Optional, List, Any
import pprint
import faiss
import numpy as np

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / 'data' / 'NEW2_selector_listbox.json'
FAISS_INDEX = BASE_DIR / 'faiss_index_ui.bin'
QUERY = "menu item"
NEAREST_NEIGHBOR = 5


def save_faiss_index(arg_faiss_index: faiss.Index, arg_path_to_save_file: Path):
    stringify_filepath = str(arg_path_to_save_file)
    try:
        faiss.write_index(arg_faiss_index, stringify_filepath)
        print(f"Faiss index saved successfully into: {arg_path_to_save_file}")
    except RuntimeError as err:
        print(f"Can't save faiss index: {err}")
    except NotImplementedError as err:
        print(f"Can't save faiss index: {err}")

def load_saved_faiss_index(arg_faiss_index_path: Path) -> faiss.Index:
    index = faiss.read_index(arg_faiss_index_path)
    return index

def map_to_json_list(ls_of_idx: np.ndarray,arg_list_of_UI_element: List[str]):
    ls_of_relevant_UI: List[Dict[str, Any]] = []
    can_index = ls_of_idx.tolist()
    for index in can_index:
        print(arg_list_of_UI_element[index])
        ls_of_relevant_UI.append(arg_list_of_UI_element[index])
    return ls_of_relevant_UI



def search_for_similarity(arg_normalized_query_matrix, arg_k: int, arg_faissindex: faiss.Index):
    return arg_faissindex.search(arg_normalized_query_matrix, arg_k)

def main():
    # read data
    data = read_json_file(DATA_PATH)
    data_source = destructure_dict(data)

    #if not FAISS_INDEX.is_file():
    embedded_content_from_json = embed_text(data_source)


    # convert to suitable format for cosine calculation
    content_matrix = convert_to_numpy_arr(embedded_content_from_json)


    # cosine calculation
    normalized_content_matrix = normalize_for_cosine_similarity_search(content_matrix)

    #create faiss index

    dimension_of_content_matrix = normalized_content_matrix.shape[1]
    # the follow line 44 creates the faiss vector database on RAM
    faiss_index = create_faiss_index(normalized_content_matrix, arg_dimenion_of_arr= dimension_of_content_matrix) 
    # score, matches = search_for_similarity(normalized_query_matrix, nearest_neighbors, faiss_index)

    save_faiss_index(faiss_index, FAISS_INDEX)
    # else:
    embedded_query = embed_query(QUERY)
    query_matrix = convert_query_to_numpy_arr(embedded_query)
    normalized_query_matrix = normalize_for_cosine_similarity_search(query_matrix)
    stringified_filepath = str(FAISS_INDEX)
    index = load_saved_faiss_index(stringified_filepath)
    score, matches = index.search(normalized_query_matrix, NEAREST_NEIGHBOR)
    print(f"\nUser query: {QUERY}")
    print(f"\nClosest neighbor's cosine similarity: (read left to right): {score[0]}")
    print(f"Matching elements: ")
    map_to_json_list(matches[0], data_source)
    return None
    
    embedded_query = embed_query(QUERY)
    query_matrix = convert_query_to_numpy_arr(embedded_query)
    normalized_query_matrix = normalize_for_cosine_similarity_search(query_matrix)
    stringified_filepath = str(FAISS_INDEX)
    index = load_saved_faiss_index(stringified_filepath)
    score, matches = index.search(normalized_query_matrix, NEAREST_NEIGHBOR)
    print(f"\nUser query: {QUERY}")
    print(f"\nClosest neighbor's cosine similarity: (read left to right): {score[0]}")
    print(f"Matching elements: ")
    map_to_json_list(matches[0], data_source)


if __name__ == "__main__":
    main()
