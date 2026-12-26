import argparse
import os
import torch
import numpy as np
from tqdm import tqdm
from torchvision import transforms
from sklearn.covariance import LedoitWolf
import faiss

# --- Data Loaders ---
from data_loader.data_loader_ham10000 import load_ham10000_data
from data_loader.data_loader_icsc2018 import load_isic2018_data
from data_loader.data_loader_ph2 import load_ph2_data

# --- Model Loaders ---
from model_loader import DinoV2Loader, SAMMed2DLoader

# --- Utility Functions ---
from utils import (
    generate_prompts_from_mask, 
    generate_consensus_prompt,
    get_or_create_faiss_index,
    segment_with_sam2, # Note: using segment_with_sam2 for MedSAM2D as per original script
    generate_med_sam_refinement_prompts_multiple_point
)

# --- Evaluation and Reranking Functions ---
from evaluation import calculate_all_metrics #, visualize_and_save (commented out for simplicity)
from reranker import initial_retrieval, hybrid_rerank


# --- Global Configurations ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_dataset(dataset_name):
    """Loads the specified dataset."""
    print(f"--- Loading {dataset_name} Data ---")
    if dataset_name.lower() == 'ham10000':
        return load_ham10000_data()
    elif dataset_name.lower() == 'isic2018':
        return load_isic2018_data()
    elif dataset_name.lower() == 'ph2':
        return load_ph2_data()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from 'ham10000', 'isic2018', or 'ph2'.")

def setup_paths(dataset_name, top_k, num_positive_points):
    """Sets up dynamic paths based on the dataset."""
    vector_db_dir = f"./vector_db_{dataset_name.lower()}/"
    results_dir = f"./result_sam_med2d_{dataset_name.lower()}/"
    
    # Create directories if they don't exist
    os.makedirs(vector_db_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # Note: The specific RESULT_REFINED_DIR structure from the original script is simplified here.
    # If detailed subfolders are needed, uncomment and adjust the following lines.
    results_refined_dir = os.path.join(results_dir, f"refined_predictions_k_{top_k}_pointprompt_{num_positive_points}")
    os.makedirs(results_refined_dir, exist_ok=True)
    
    faiss_index_path = os.path.join(vector_db_dir, "support_set.index")
    features_path = os.path.join(vector_db_dir, "support_features.npy")
    ids_path = os.path.join(vector_db_dir, "support_ids.pkl")
    
    return faiss_index_path, features_path, ids_path, results_refined_dir

def main(dataset_name, top_k=40, consensus_k=5, num_positive_points=1):
    # 1. Setup paths and data
    FAISS_INDEX_PATH, FEATURES_PATH, IDS_PATH, RESULTS_REFINED_DIR = setup_paths(
        dataset_name, top_k, num_positive_points
    )
    support_dataset, query_dataset = load_dataset(dataset_name)

    # 2. Setup models
    print("\n--- Initializing Models ---")
    dinov2_model = DinoV2Loader().dinov2_model
    sam_predictor = SAMMed2DLoader().sam_med2d_predictor

    # 3. Extract features and build index for the support set
    print("\n--- Building/Loading FAISS Index ---")
    support_features, faiss_index, support_ids = get_or_create_faiss_index(
        model=dinov2_model,
        dataset=support_dataset,
        device=DEVICE,
        index_path=FAISS_INDEX_PATH,
        features_path=FEATURES_PATH,
        ids_path=IDS_PATH
    )

    # 4. Compute Covariance Matrix for Mahalanobis Distance (one-time operation)
    print("\n--- Computing Covariance Matrix for Re-ranking ---")
    # Using LedoitWolf for a robust estimation of the covariance matrix
    cov_estimator = LedoitWolf()
    cov_estimator.fit(support_features)
    # Get the inverse of the covariance matrix
    inv_cov_matrix = np.linalg.inv(cov_estimator.covariance_)
    print("Covariance matrix computed.")

    # 5. Process all query images
    all_initial_metrics = []
    all_reranked_metrics = []
    all_refined_metrics = []

    print(f"\n--- Starting Evaluation on {len(query_dataset)} Query Images from {dataset_name} ---")
    for i in tqdm(range(len(query_dataset)), desc="Processing Query Set"):
        query_sample = query_dataset[i]
        # print(f"\nProcessing Query Image ID: {query_sample['id']}") # Uncomment for detailed per-image log

        query_image_tensor = query_sample['image']
        query_ground_truth_mask = query_sample['mask'].to(DEVICE)
        original_query_image = query_sample['original_image']

        # --- Initial Retrieval (Semantic) ---
        query_feature, initial_indices = initial_retrieval(
                query_image=query_image_tensor,
                dinov2_model=dinov2_model,
                faiss_index=faiss_index,
                device=DEVICE,
                top_n=top_k
        )
        # print(f"Initial candidate indices: {initial_indices}")

        # --- Coarse Segmentation (Consensus Prompt) ---
        consensus_samples = [support_dataset[idx] for idx in initial_indices[:consensus_k]]
        coarse_prompts = generate_consensus_prompt(consensus_samples)
        coarse_predicted_mask = segment_with_sam2(
            sam_predictor=sam_predictor,
            original_query_image=original_query_image,
            prompts=coarse_prompts
        )
        
        # Evaluate coarse prediction
        gt_h, gt_w = query_ground_truth_mask.shape[-2:]
        coarse_mask_resized = transforms.functional.resize(coarse_predicted_mask, [gt_h, gt_w])
        coarse_dice_score = calculate_all_metrics(coarse_mask_resized, query_ground_truth_mask)
        all_initial_metrics.append(coarse_dice_score)
        # Visualization saving logic (currently commented out) would go here.

        # --- Hybrid Re-ranking ---
        final_indices = hybrid_rerank(
            query_feature=query_feature,
            semantic_indices=initial_indices,
            support_dataset=support_dataset,
            coarse_query_mask=coarse_predicted_mask,
            all_support_features=support_features,
            inv_cov_matrix=inv_cov_matrix,
            final_k=5 # Select top 5 for final prompt selection
        )
        # print(f"Final reranked candidate indices: {final_indices}")

        # --- Proxy Segmentation (After Reranking) ---
        final_prompt_sample = support_dataset[final_indices[0]] # Top reranked image for mask
        initial_prompts = generate_prompts_from_mask(final_prompt_sample['mask'].numpy())

        proxy_predicted_mask = segment_with_sam2(
            sam_predictor=sam_predictor,
            original_query_image=original_query_image,
            prompts=initial_prompts
        )

        # Evaluate the result of re-ranking alone (before refinement)
        proxy_mask_resized = transforms.functional.resize(proxy_predicted_mask, [gt_h, gt_w])
        all_reranked_metrics.append(calculate_all_metrics(proxy_mask_resized, query_ground_truth_mask))

        # --- Refinement Prompts and Final Segmentation ---
        refinement_prompts = generate_med_sam_refinement_prompts_multiple_point(
                coarse_mask_np=proxy_predicted_mask.cpu().numpy(),
                num_positive_points=num_positive_points
        )

        final_predicted_mask = segment_with_sam2(
            sam_predictor=sam_predictor,
            original_query_image=original_query_image,
            prompts=refinement_prompts
        )
        
        # --- Evaluate Final Refined result ---
        predicted_mask_resized = transforms.functional.resize(final_predicted_mask, [gt_h, gt_w])

        dice_score = calculate_all_metrics(predicted_mask_resized, query_ground_truth_mask)
        all_refined_metrics.append(dice_score)
        
        # Visualization saving logic (currently commented out) would go here.
        # save_path = os.path.join(RESULTS_REFINED_DIR, f"{query_sample['id'].replace('.jpg', '')}_result.png")
        # visualize_and_save(...)

    # 6. Calculate and print average metrics
    if all_initial_metrics:
        print("\n--- Overall Evaluation Complete ---")
        print(f"dataset={dataset_name}, top_k={top_k}, consensus_k={consensus_k}, "
              f"num_positive_points={num_positive_points}")
        print_metrics(f"Initial Prediction (Consensus Prompt, top-{consensus_k})", all_initial_metrics)
        print_metrics("After Hybrid Re-ranking (no refinement)", all_reranked_metrics)
        print_metrics("Refined Prediction (Hybrid Re-ranking + Refinement)", all_refined_metrics)
    else:
        print("\nNo images in the query set were processed.")

def print_metrics(title, metrics_list):
    """Prints mean ± std of every metric over the query set."""
    print(f"\n--- {title} ---")
    for key in ('dsc', 'se', 'sp', 'acc'):
        values = [m[key] for m in metrics_list]
        print(f"{key.upper() + ':':<4} {np.mean(values):.4f} ± {np.std(values):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the Few-Shot Retrieval-Augmented Segmentation Pipeline.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--dataset', 
        type=str, 
        default='ham10000', 
        choices=['ham10000', 'isic2018', 'ph2'],
        help="Dataset to use for support and query sets.\n"
             "Options: ham10000 (default), isic2018, ph2"
    )
    
    parser.add_argument('--top_k', type=int, default=40,
                        help="Number of support images retrieved for re-ranking (paper: 20, 30, 40).")
    parser.add_argument('--consensus_k', type=int, default=5,
                        help="Number of top retrieved masks fused into the consensus prompt.")
    parser.add_argument('--num_positive_points', type=int, default=1,
                        help="Number of positive points in the refinement prompt (paper: 1, 3, 5).")
    
    args = parser.parse_args()
    main(args.dataset, args.top_k, args.consensus_k, args.num_positive_points)
