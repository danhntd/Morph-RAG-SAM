import torch
import numpy as np
import cv2
import faiss
import os
from tqdm import tqdm
import pickle
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@torch.no_grad()
def get_or_create_faiss_index(model, dataset, device, index_path, features_path, ids_path):
    """
    Loads a FAISS index, features, and ID mapping from local files if they exist.
    Otherwise, it extracts features, builds the index, and saves them to the specified paths.
    """
    if os.path.exists(index_path) and os.path.exists(features_path) and os.path.exists(ids_path):
        print(f"Loading existing FAISS index from {index_path}")
        index = faiss.read_index(index_path)
        
        print(f"Loading features from {features_path}")
        support_features = np.load(features_path)
        
        print(f"Loading image IDs from {ids_path}")
        with open(ids_path, 'rb') as f:
            support_ids = pickle.load(f)
            
        print("Successfully loaded local vector database.")
        return support_features, index, support_ids

    print("No local index found. Building a new one...")
    model.eval()
    all_features = []
    image_ids = []
    
    print("Extracting features from support set...")
    for i in tqdm(range(len(dataset)), desc="Extracting Support Features"):
        sample = dataset[i]
        image = sample['image'].unsqueeze(0).to(device)
        # FIX: Detach tensor from computation graph before converting to numpy
        features = model(image).detach()
        all_features.append(features.cpu().numpy().flatten())
        image_ids.append(sample['id'])
        
    support_features = np.array(all_features).astype('float32')
    support_ids = image_ids

    print("Building FAISS index...")
    dimension = support_features.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(support_features)
    
    print(f"Saving new index to {index_path}")
    faiss.write_index(index, index_path)
    
    print(f"Saving features to {features_path}")
    np.save(features_path, support_features)
    
    print(f"Saving image IDs to {ids_path}")
    with open(ids_path, 'wb') as f:
        pickle.dump(support_ids, f)
        
    print(f"FAISS index built and saved with {index.ntotal} vectors.")
    return support_features, index, support_ids

@torch.no_grad()
def retrieve_and_rerank(query_image, dinov2_model, faiss_index, support_ids, device, top_n=20):
    """Retrieves top N candidates with FAISS and re-ranks them."""
    print(f"\nPerforming retrieval for a query image...")
    dinov2_model.eval()
    
    query_tensor = query_image.unsqueeze(0).to(device)
    query_feature = dinov2_model(query_tensor).cpu().numpy().flatten().astype('float32').reshape(1, -1)
    
    distances, indices = faiss_index.search(query_feature, top_n)
    
    # FIX: FAISS returns a 2D array of indices, shape (num_queries, k).
    # We need the first (and only) row for our single query.
    initial_indices = indices[0]
    
    # Now, initial_indices is a 1D array of integers, which can be used to index the Python list.
    retrieved_ids = [support_ids[i] for i in initial_indices]
    print(f"  Initial retrieval (top {top_n}): {retrieved_ids}")
    
    # Next stage: Re-rank the retrieved indices
    reranked_indices = initial_indices
    
    final_indices = reranked_indices[:final_k]
    final_retrieved_ids = [support_ids[i] for i in final_indices]
    print(f"  Final re-ranked selection (top {final_k}): {final_retrieved_ids}")
    
    return final_indices

def generate_prompts_from_mask(mask_np):
    """Generates a dictionary of prompts (point, box) from a single mask."""
    prompts = {}
    
    if mask_np.ndim == 3:
        mask_np = np.squeeze(mask_np, axis=0)

    if mask_np.max() == 0:
        return prompts

    mask_uint8 = (mask_np * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return prompts

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    prompts['box'] = np.array([[x, y, x + w, y + h]])
    
    dist_transform = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
    _, _, _, max_loc = cv2.minMaxLoc(dist_transform)
    
    center_point = np.array([max_loc])
    prompts['point_coords'] = center_point
    prompts['point_labels'] = np.ones(len(center_point))
    
    return prompts

def generate_consensus_prompt(top_k_samples):
    """
    Generates a single "consensus" prompt dictionary from a list of top-k support samples.
    """
    all_points = []
    all_boxes = []

    for sample in top_k_samples:
        mask_np = sample['mask'].numpy()
        if mask_np.ndim == 3:
            mask_np = np.squeeze(mask_np, axis=0)

        if mask_np.max() == 0:
            continue

        mask_uint8 = (mask_np * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            continue

        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        all_boxes.append([x, y, x + w, y + h])
        
        dist_transform = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
        _, _, _, max_loc = cv2.minMaxLoc(dist_transform)
        all_points.append(max_loc)

    prompts = {}
    if all_points:
        consensus_point = np.mean(all_points, axis=0, dtype=int)
        prompts['point_coords'] = np.array([consensus_point])
        prompts['point_labels'] = np.ones(1)

    if all_boxes:
        all_boxes_np = np.array(all_boxes)
        min_coords = np.min(all_boxes_np[:, :2], axis=0)
        max_coords = np.max(all_boxes_np[:, 2:], axis=0)
        consensus_box = np.concatenate([min_coords, max_coords]).reshape(1, 4)
        prompts['box'] = consensus_box
        
    return prompts

def generate_hybrid_refinement_prompts(coarse_mask_np, initial_prompts, num_positive_points=10, num_negative_points=1):
    """
    Generates hybrid prompts to refine a coarse mask, addressing both under- and over-segmentation.
    """
    if coarse_mask_np.ndim == 3:
        coarse_mask_np = np.squeeze(coarse_mask_np, axis=0)

    # Fallback to initial prompts if the coarse mask is empty
    if coarse_mask_np.max() == 0:
        return initial_prompts

    mask_uint8 = (coarse_mask_np * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return initial_prompts

    largest_contour = max(contours, key=cv2.contourArea)
    
    # 1. Generate expansive positive points from the coarse mask's boundary
    if len(largest_contour) > num_positive_points:
        step = len(largest_contour) // num_positive_points
        positive_points = largest_contour[::step, 0, :]
    else:
        positive_points = largest_contour[:, 0, :]
    
    positive_labels = np.ones(len(positive_points))

    # 2. Generate constraining negative points just outside the initial bounding box
    initial_box = initial_prompts.get('box')
    if initial_box is None: # Should not happen, but as a safeguard
        return {'point_coords': positive_points, 'point_labels': positive_labels}

    x1, y1, x2, y2 = initial_box[0]
    h, w = coarse_mask_np.shape
    negative_points = []
    # Sample points from a border just outside the initial box
    for _ in range(num_negative_points):
        # Choose a side (top, bottom, left, right)
        side = np.random.randint(4)
        if side == 0: # Top
            negative_points.append([np.random.randint(x1, x2), y1 - 5])
        elif side == 1: # Bottom
            negative_points.append([np.random.randint(x1, x2), y2 + 5])
        elif side == 2: # Left
            negative_points.append([x1 - 5, np.random.randint(y1, y2)])
        else: # Right
            negative_points.append([x2 + 5, np.random.randint(y1, y2)])
            
    negative_points = np.array(negative_points).clip(0, [w-1, h-1]) # Ensure points are within image bounds
    negative_labels = np.zeros(len(negative_points))

    # 3. Combine all prompts
    final_points = np.concatenate([positive_points, negative_points], axis=0)
    final_labels = np.concatenate([positive_labels, negative_labels], axis=0)

    return {
        'box': initial_box,
        'point_coords': final_points,
        'point_labels': final_labels
    }

def generate_refinement_prompts(coarse_mask_np, num_negative_points=10):
    """
    Generates a precise box and both positive and negative points from a coarse mask.
    This is a more robust self-refinement strategy.
    """
    if coarse_mask_np.ndim == 3:
        coarse_mask_np = np.squeeze(coarse_mask_np, axis=0)

    if coarse_mask_np.max() == 0:
        return {}

    mask_uint8 = (coarse_mask_np * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {}

    largest_contour = max(contours, key=cv2.contourArea)
    
    # 1. Generate a new, tighter bounding box from the coarse mask itself
    x, y, w, h = cv2.boundingRect(largest_contour)
    new_box = np.array([[x, y, x + w, y + h]])
    
    # 2. Generate a high-confidence positive point from the center of the coarse mask
    dist_transform = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
    _, _, _, max_loc = cv2.minMaxLoc(dist_transform)
    positive_points = np.array([max_loc])

    # 3. Generate constraining negative points from a ring around the new box
    h_img, w_img = coarse_mask_np.shape
    negative_points = []
    border = 10 # Pixels outside the box to sample from
    for _ in range(num_negative_points):
        side = np.random.randint(4)
        if side == 0: # Top
            negative_points.append([np.random.randint(x, x + w), y - border])
        elif side == 1: # Bottom
            negative_points.append([np.random.randint(x, x + w), y + h + border])
        elif side == 2: # Left
            negative_points.append([x - border, np.random.randint(y, y + h)])
        else: # Right
            negative_points.append([x + w + border, np.random.randint(y, y + h)])

    negative_points = np.array(negative_points).clip(0, [w_img - 1, h_img - 1])
    
    # 4. Combine all prompts
    all_points = np.concatenate([positive_points, negative_points], axis=0)
    all_labels = np.array([1] * len(positive_points) + [0] * len(negative_points))

    return {
        'box': new_box,
        'point_coords': all_points,
        'point_labels': all_labels
    }


def generate_med_sam_refinement_prompts_v1(coarse_mask_np, num_negative_points=10):
    """
    Generates a precise box and both positive and negative points from a coarse mask.
    This is a more robust self-refinement strategy.
    """
    if coarse_mask_np.ndim == 3:
        coarse_mask_np = np.squeeze(coarse_mask_np, axis=0)

    if coarse_mask_np.max() == 0:
        return {}

    mask_uint8 = (coarse_mask_np * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {}

    largest_contour = max(contours, key=cv2.contourArea)
    
    # 1. Generate a new, tighter bounding box from the coarse mask itself
    x, y, w, h = cv2.boundingRect(largest_contour)
    new_box = np.array([[x, y, x + w, y + h]])
    
    # 2. Generate a high-confidence positive point from the center of the coarse mask
    dist_transform = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
    _, _, _, max_loc = cv2.minMaxLoc(dist_transform)
    positive_points = np.array([max_loc])

    # 3. Generate constraining negative points from a ring around the new box
    h_img, w_img = coarse_mask_np.shape
    negative_points = []
    border = 10 # Pixels outside the box to sample from
    for _ in range(num_negative_points):
        side = np.random.randint(4)
        if side == 0: # Top
            negative_points.append([np.random.randint(x, x + w), y - border])
        elif side == 1: # Bottom
            negative_points.append([np.random.randint(x, x + w), y + h + border])
        elif side == 2: # Left
            negative_points.append([x - border, np.random.randint(y, y + h)])
        else: # Right
            negative_points.append([x + w + border, np.random.randint(y, y + h)])

    negative_points = np.array(negative_points).clip(0, [w_img - 1, h_img - 1])
    
    # 4. Combine all prompts
    all_points = np.concatenate([positive_points, negative_points], axis=0)
    all_labels = np.array([1] * len(positive_points) + [0] * len(negative_points))

    return {
        'box': new_box,
        'point_coords': all_points,
        'point_labels': all_labels
    }

def generate_med_sam_refinement_prompts(coarse_mask_np, num_negative_points=10):
    """
    Generates a precise box, positive, and negative points for refinement.
    Negative points are sampled from the eroded boundary region (inside mask).
    """
    if coarse_mask_np.ndim == 3:
        coarse_mask_np = np.squeeze(coarse_mask_np, axis=0)

    if coarse_mask_np.max() == 0:
        return {}

    mask_uint8 = (coarse_mask_np * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {}

    largest_contour = max(contours, key=cv2.contourArea)

    # 1. New, tighter bounding box
    x, y, w, h = cv2.boundingRect(largest_contour)
    new_box = np.array([[x, y, x + w, y + h]])

    # 2. Positive point = max distance inside mask
    dist_transform = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
    _, _, _, max_loc = cv2.minMaxLoc(dist_transform)
    positive_points = np.array([max_loc])

    # 3. Negative points = eroded boundary (inside mask, discourages expansion)
    eroded = cv2.erode(mask_uint8, np.ones((5, 5), np.uint8), iterations=1)
    neg_candidates = np.argwhere((mask_uint8 > 0) & (eroded == 0))  # border pixels inside mask

    negative_points = []
    if len(neg_candidates) > 0:
        chosen = neg_candidates[np.random.choice(len(neg_candidates),
                                                 min(num_negative_points, len(neg_candidates)),
                                                 replace=False)]
        # convert to (x,y)
        negative_points = chosen[:, [1, 0]]
    negative_points = np.array(negative_points)

    # 4. Combine prompts
    all_points = np.concatenate([positive_points, negative_points], axis=0)
    all_labels = np.array([1] * len(positive_points) + [0] * len(negative_points))

    return {
        'box': new_box,
        'point_coords': all_points,
        'point_labels': all_labels
    }

@torch.no_grad()
def segment_with_sam2(sam_predictor, original_query_image, prompts):
    """Performs segmentation using the SAM2ImagePredictor."""
    image_rgb_np = np.array(original_query_image)
    image_bgr_np = cv2.cvtColor(image_rgb_np, cv2.COLOR_RGB2BGR)
    
    sam_predictor.set_image(image_bgr_np)
    
    masks, iou_predictions, _ = sam_predictor.predict(
        **prompts,
        multimask_output=True,
    )
    
    best_mask_idx = np.argmax(iou_predictions)
    predicted_mask = torch.from_numpy(masks[best_mask_idx]).unsqueeze(0)
    
    return predicted_mask

# ========= MULTIPLE PROMPT ==========

def generate_prompts_from_mask_multiple_point(mask_np, num_points=1):
    """Generates multi-point prompts (positive) + box from a mask."""
    prompts = {}

    if mask_np.ndim == 3:
        mask_np = np.squeeze(mask_np, axis=0)
    if mask_np.max() == 0:
        return prompts

    mask_uint8 = (mask_np * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return prompts

    # 1. Tight bounding box
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    prompts['box'] = np.array([[x, y, x + w, y + h]])

    # 2. Multiple positive points from distance transform
    dist_transform = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
    coords = np.argwhere(dist_transform > 0)

    # Sort by distance value (deepest first)
    sorted_coords = coords[np.argsort(dist_transform[coords[:, 0], coords[:, 1]])[::-1]]

    # Pick top N points
    chosen = sorted_coords[:num_points]
    positive_points = chosen[:, [1, 0]]  # swap to (x, y)

    prompts['point_coords'] = positive_points
    prompts['point_labels'] = np.ones(len(positive_points), dtype=np.int32)

    return prompts

def generate_med_sam_refinement_prompts_multiple_point(coarse_mask_np, num_positive_points=1, num_negative_points=10):
    """
    Generates multiple positive and negative points for refinement.
    """
    if coarse_mask_np.ndim == 3:
        coarse_mask_np = np.squeeze(coarse_mask_np, axis=0)
    if coarse_mask_np.max() == 0:
        return {}

    mask_uint8 = (coarse_mask_np * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {}

    largest_contour = max(contours, key=cv2.contourArea)

    # 1. Bounding box
    x, y, w, h = cv2.boundingRect(largest_contour)
    new_box = np.array([[x, y, x + w, y + h]])

    # 2. Multiple positives from distance transform
    dist_transform = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
    coords = np.argwhere(dist_transform > 0)

    if len(coords) > 0:
        sorted_coords = coords[np.argsort(dist_transform[coords[:, 0], coords[:, 1]])[::-1]]
        chosen = sorted_coords[:num_positive_points]
        positive_points = chosen[:, [1, 0]]  # swap to (x, y)
    else:
        positive_points = np.array([[x + w//2, y + h//2]])  # fallback center

    # 3. Negatives from eroded boundary
    eroded = cv2.erode(mask_uint8, np.ones((5, 5), np.uint8), iterations=1)
    neg_candidates = np.argwhere((mask_uint8 > 0) & (eroded == 0))
    negative_points = []
    if len(neg_candidates) > 0:
        chosen = neg_candidates[np.random.choice(len(neg_candidates),
                                                 min(num_negative_points, len(neg_candidates)),
                                                 replace=False)]
        negative_points = chosen[:, [1, 0]]

    # 4. Combine prompts
    all_points = np.concatenate([positive_points, negative_points], axis=0)
    all_labels = np.array([1] * len(positive_points) + [0] * len(negative_points))

    return {
        'box': new_box,
        'point_coords': all_points,
        'point_labels': all_labels
    }