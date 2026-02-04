import numpy as np
from helper.embedder import Vector
from typing import List

def convert_to_numpy_arr(arg_ls_of_vectors: List[Vector]) -> np.ndarray:
    rows = []
    for vector in arg_ls_of_vectors:
        rows.append(vector.array_of_num)
    
    matrix = np.asarray(rows, dtype= "float32")
    return matrix

def convert_query_to_numpy_arr(arg_query: Vector) -> np.ndarray:
    return np.asarray(arg_query.array_of_num, dtype= "float32").reshape(1, -1) # -1 means determine the col automatically -> follows the model's output in dimensions

def normalize_for_cosine_similarity_search(arg_matrix: np.ndarray) -> np.ndarray:
    normalization = np.linalg.norm(arg_matrix, axis= 1, keepdims= True)
    normalization[normalization == 0] = 1.0
    normalized_vector = arg_matrix / normalization
    return normalized_vector
