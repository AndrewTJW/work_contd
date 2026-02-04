from typing import Dict, Optional, Any, List
from pathlib import Path
import json
import pprint

# read json file
def read_json_file(arg_path: Path) -> Dict[str, Any]:
    try:
        with open(arg_path, 'r') as file:
            data = json.load(file)
            print("Data loaded: \n")
            pprint.pprint(data)
            return data
    except FileNotFoundError as err:
        print(f"ERR: File with path {arg_path} not found... Err: {err}")
    except json.JSONDecodeError as err:
        print(f"ERR: Could not decde JSON file: {arg_path} exited with error: {err}")

#test read_json_file() works!

def unpack_path_token(arg_path_token: List[Dict[str, Any]]) -> str:
    list_of_stringified_path = []
    path_token_stringified: str = None
    for path in arg_path_token:
        control_type = path.get("control_type") if path.get("control_type") else None
        auto_id = path.get("auto_id") if path.get("auto_id") else None
        title = path.get("title") if path.get("title") else None

        # if got found index
        if path.get("Found Index"):
            found_index = path.get("Found Index")
            path_token_stringified = f"[control_type: {control_type} auto_id: {auto_id} title: {title} found_index: {found_index}]"
        else:
            path_token_stringified = f"[control_type: {control_type} auto_id: {auto_id} title: {title}]"
        
        list_of_stringified_path.append(path_token_stringified)
    return list_of_stringified_path

def destructure_dict(arg_data: Dict[Dict[Dict[str, Any]]]) -> List[str]:
    list_of_str_to_embed = []
    STR_TO_EMBED: str = None
    for node_id, node_identifier in arg_data.items():
        identifier = node_identifier.get("primary")
        tmp_path = node_identifier.get("path_tokens")
        tmp_list_of_str_path = unpack_path_token(tmp_path)
        path = " > ".join(tmp_list_of_str_path)

        identifier_control_type = identifier.get("control_type") if identifier.get("control_type") else None
        identifier_auto_id = identifier.get("auto_id") if identifier.get("auto_id") else None
        identifier_title = identifier.get("title") if identifier.get("title") else identifier.get("name", None)
        STR_TO_EMBED = f"node_id: {node_id} \n" \
        f"identifier: control_type: {identifier_control_type} | auto_id: {identifier_auto_id} | title: {identifier_title}\n"\
        f"path: {path}\n"

        list_of_str_to_embed.append(STR_TO_EMBED)
    return list_of_str_to_embed
# test destructure_dict() works! 
'''
BASE_DIR = Path(__file__).parent.parent
DATA_PATH = BASE_DIR / 'data' / 'NEW2_selector_listbox.json'
data = read_json_file(DATA_PATH)
ls_str_embed = destructure_dict(data)
pprint.pprint((ls_str_embed[:5]))
'''