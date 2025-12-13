from scipy.spatial.distance import mahalanobis
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from evaluation import evaluate_segmentation
from utils import (
    segment_with_sam2,
    generate_prompts_from_mask
)

def initial_retrieval(query_image, dinov2_model, faiss_index, device, top_n=40):
    """Performs the initial retrieval step using FAISS."""
    dinov2_model.eval()
    query_tensor = query_image.unsqueeze(0).to(device)
    # FIX: Detach tensor from computation graph before converting to numpy
    query_feature = dinov2_model(query_tensor).detach().cpu().numpy().flatten().astype('float32').reshape(1, -1)
    
    distances, indices = faiss_index.search(query_feature, top_n)
    
    return query_feature, indices[0]

def hybrid_rerank(query_feature, semantic_indices, coarse_query_mask, support_dataset, all_support_features, inv_cov_matrix, final_k=5):
    """Re-ranks candidates using a hybrid of Mahalanobis distance and morphological (Dice) similarity."""
    
    # 1. Calculate Morphological Scores (Dice)
    morphological_scores = []
    for idx in semantic_indices:
        support_mask = support_dataset[idx]['mask']
        score = evaluate_segmentation(coarse_query_mask.cpu(), support_mask.cpu())
        morphological_scores.append(score)
        
    # 2. Calculate Semantic Scores (Mahalanobis)
    candidate_features = all_support_features[semantic_indices]
    mahalanobis_distances = []
    for feature in candidate_features:
        dist = mahalanobis(query_feature.flatten(), feature, inv_cov_matrix)
        mahalanobis_distances.append(dist)
    
    # Convert distances to similarities (lower distance is better)
    # We use 1 / (1 + distance) for a simple conversion
    semantic_scores = [1 / (1 + d) for d in mahalanobis_distances]

    # 3. Fuse Scores
    w = 0.5 # Weight for morphological score
    hybrid_scores = [(1 - w) * s_score + w * m_score for s_score, m_score in zip(semantic_scores, morphological_scores)]
    
    # 4. Sort and return top-k indices
    reranked_candidate_indices = [idx for _, idx in sorted(zip(hybrid_scores, semantic_indices), reverse=True)]
    
    return reranked_candidate_indices[:final_k]

def hybrid_rerank_v2(query_feature, semantic_indices, original_query_image, sam_predictor, support_dataset, all_support_features, inv_cov_matrix, final_k=5):
    """
    Re-ranks candidates using a hybrid of Mahalanobis distance and a predictive morphological score.
    """
    
    # 1. Calculate Semantic Scores (Mahalanobis)
    candidate_features = all_support_features[semantic_indices]
    mahalanobis_distances = []
    for feature in candidate_features:
        dist = mahalanobis(query_feature.flatten(), feature, inv_cov_matrix)
        mahalanobis_distances.append(dist)
    
    # Convert distances to similarities (lower distance is better)
    semantic_scores = [1 / (1 + d) for d in mahalanobis_distances]

    # 2. Calculate Predictive Morphological Scores
    morphological_scores = []
    for idx in semantic_indices:
        # Generate a prompt from the current candidate's mask
        support_sample = support_dataset[idx]
        prompts = generate_prompts_from_mask(support_sample['mask'].numpy())
        
        # Get a "what-if" prediction on the query image using this prompt
        candidate_prediction = segment_with_sam2(
            sam_predictor=sam_predictor,
            original_query_image=original_query_image,
            prompts=prompts
        )
        
        # The score is how well this prediction matches the support mask that generated it
        score = evaluate_segmentation(candidate_prediction.cpu(), support_sample['mask'].cpu())
        morphological_scores.append(score)
        
    # 3. Fuse Scores
    w = 0.5 # Weight for morphological score
    hybrid_scores = [(1 - w) * s_score + w * m_score for s_score, m_score in zip(semantic_scores, morphological_scores)]
    
    # 4. Sort and return top-k indices
    reranked_candidate_indices = [idx for _, idx in sorted(zip(hybrid_scores, semantic_indices), reverse=True)]
    
    return reranked_candidate_indices[:final_k]


def rerank_with_mahalanobis(query_feature, candidate_indices, all_support_features, inv_cov_matrix, final_k=5):
    """Re-ranks candidates using Mahalanobis distance."""
    candidate_features = all_support_features[candidate_indices]
    
    distances = []
    for feature in candidate_features:
        dist = mahalanobis(query_feature.flatten(), feature, inv_cov_matrix)
        distances.append(dist)
        
    # Sort the original candidate indices based on the new distances
    reranked_candidate_indices = [idx for _, idx in sorted(zip(distances, candidate_indices))]
    
    return reranked_candidate_indices[:final_k]