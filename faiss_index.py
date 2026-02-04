import faiss
import numpy as np
from helper.tranform_cosine import convert_to_numpy_arr, convert_query_to_numpy_arr, normalize_for_cosine_similarity_search

def create_faiss_index(arg_vector: np.ndarray, arg_dimenion_of_arr: int) -> faiss.Index:
    index = faiss.IndexFlatIP(arg_dimenion_of_arr)
    index_trained: bool = index.is_trained
    print(f"{index_trained}")
    index.add(arg_vector)
    print(index.ntotal)
    return index
    

# test
'''
NUM_NEAREST_NEIGBOURS = 2

datasource_arr = convert_to_numpy_arr(datasource_vectors)
query_arr = convert_query_to_numpy_arr(query_vector)

normalized_datasource_arr = normalize_for_cosine_similarity_search(datasource_arr)
normalized_query_arr = normalize_for_cosine_similarity_search(query_arr)

normalized_datasource_arr_dimension = normalized_datasource_arr.shape[1]
index = create_faiss_index(normalized_datasource_arr, normalized_datasource_arr_dimension)

score, matches = index.search(normalized_query_arr, NUM_NEAREST_NEIGBOURS)
print(score[0])
print(matches[0])
'''