import json
from pathlib import Path
from helper.helper_func import read_json_file, destructure_dict
from helper.embedder import embed_query
from helper.tranform_cosine import convert_query_to_numpy_arr, normalize_for_cosine_similarity_search
from helper.embedder import Vector
from testing import load_saved_faiss_index, map_to_json_list, search_for_similarity
import pprint
from typing import Dict, List, Any
import numpy as np

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / 'data' / 'NEW2_selector_listbox.json'
TARGET_PATH = BASE_DIR / "data" / "log_file.json"
FAISS_INDEX = BASE_DIR / 'faiss_index_ui.bin'

NEAREST_NEIGHBOR = 5

data = read_json_file(DATA_PATH)
data_source = destructure_dict(data)


def extract_failing_test(arg_target_path: Path):
    list_failed_test: List[Dict, str] = []
    response = read_json_file(arg_target_path)
    for item in response:
        if item.get("outcome") != "failed":
            continue
        list_failed_test.append(item)
    return list_failed_test


def extract_fail_test_selector_key(ls_of_failed_test: List[Dict, str]) -> str:
    list_of_failed_selector_key: List[str] = []
    for item in ls_of_failed_test:
        failed_selector_key = item.get("failed_key")
        print(f"Failed selector key: {failed_selector_key}")
        list_of_failed_selector_key.append(failed_selector_key)
    return list_of_failed_selector_key


def data_transformation(arg_list_failed_selector_key: List[str]):
    list_of_embedded_selector: List[np.ndarray] = []
    for selector in arg_list_failed_selector_key:
        print(f"embedding {selector}...")
        embedded_selector = embed_query(selector)
        print(f"embedded result: {embedded_selector}")
        selector_nparr = convert_query_to_numpy_arr(embedded_selector)
        print(f"ndarray: {selector_nparr}")
        normalized_query = normalize_for_cosine_similarity_search(selector_nparr)
        list_of_embedded_selector.append(normalized_query)
    return list_of_embedded_selector
    
def compare_old_to_new(arg_list_of_embedded_selector:List[np.ndarray]):
    stringified_index_path = str(FAISS_INDEX)
    index = load_saved_faiss_index(stringified_index_path)
    for selector in arg_list_of_embedded_selector:
        score, matches = search_for_similarity(selector, NEAREST_NEIGHBOR, index)
        print(f"\nClosest neighbor's cosine similarity: (read left to right): {score[0]}")
        print(f"Matching elements: ")
        map_to_json_list(matches[0], data_source)
    
failed_test = extract_failing_test(TARGET_PATH)
list_failed_selector_key = extract_fail_test_selector_key(failed_test)

pprint.pprint(list_failed_selector_key)

list_of_embedded = data_transformation(list_failed_selector_key)
compare_old_to_new(list_of_embedded)