# why we need to setup tools is to let the AI model process faster 
from typing import List, Dict, Optional, Any
import json
from pathlib import Path
import pprint
import faiss
import numpy as np

from langchain.tools import tool 
from helper.faiss_index import create_faiss_index
from helper.helper_func import read_json_file, destructure_dict


BASE_DIR = Path(__file__).parent
FAISS_INDEX = BASE_DIR / 'faiss_index_ui.bin'
DATA_PATH = BASE_DIR / 'data' / 'NEW2_selector_listbox.json'

ROOT_DIR = BASE_DIR.parent.parent
TEST_LOG_PATH = ROOT_DIR / "ui_automation" / "test_case" / "log_dir" / "log_file.json"

def load_saved_faiss_index(arg_faiss_index_path: Path) -> faiss.Index:
    index = faiss.read_index(arg_faiss_index_path)
    return index

def map_to_json_list(ls_of_idx: np.ndarray,arg_list_of_UI_element: List[str]):
    can_index = ls_of_idx.tolist()
    for index in can_index:
        print(arg_list_of_UI_element[index])

def search_for_similarity(arg_normalized_query_matrix, arg_k: int, arg_faissindex: faiss.Index):
    return arg_faissindex.search(arg_normalized_query_matrix, arg_k)

# tools for the localLLM to call and use
@tool
def read_data(arg_path: Path) -> Any:
    '''
    Read from data source and gain context
    '''

    '''
    Args: Path to both new and old ui structure for that particular use case scenario
    '''
    try:
        with open(arg_path, 'r') as file:
            data = json.load(file)
            print("Data loaded: \n")
            pprint.pprint(data)
            return data
    except FileNotFoundError as err:
        print(f"Error: Cannot read content from {file} exited with error: {err}...")
    except json.JSONDecodeError:
        print(f"Error: Failed to decode JSON from the file: {file}")

@tool("read test script log", description= "Read test script TestReport by pytest and understand the state of test script, dont ask the user for path, path is provided in tool")
def read_test_logs():
    try:
        arg_testlog_file_path = TEST_LOG_PATH
        with open(str(arg_testlog_file_path), "r") as file:
            data = json.load(file)
            print("Test Log file loaded\n")
            pprint.pprint(data)
            return data
    except FileNotFoundError as err:
        print(f"Error: Cannot read content from {str(arg_testlog_file_path)} exited with error: {err}...")
    except json.JSONDecodeError:
        print(f"Error: Failed to decode JSON from the file: {str(arg_testlog_file_path)}")

@tool("Query vector database", description= "Query vector database and get the most relevant UI element for the failed selectors")
def query_and_search_vector_database(arg_query_matrice):
    data_source = read_json_file(DATA_PATH)
    index = load_saved_faiss_index(str(FAISS_INDEX))
    score, matches = search_for_similarity(arg_query_matrice, arg_k= 5, arg_faissindex= index)
    return map_to_json_list(matches[0], arg_list_of_UI_element= destructure_dict(data_source))