import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import cv2

def evaluate_segmentation(predicted_mask, ground_truth_mask):
    """
    Calculates the Dice Similarity Coefficient (DSC) between two masks.
    """
    # Move masks to CPU for evaluation
    pred_mask_cpu = predicted_mask.squeeze().cpu()
    gt_mask_cpu = ground_truth_mask.squeeze().cpu()

    pred_flat = pred_mask_cpu.view(-1).bool()
    gt_flat = gt_mask_cpu.view(-1).bool()
    
    intersection = (pred_flat & gt_flat).sum().item()
    total_area = pred_flat.sum().item() + gt_flat.sum().item()
    
    if total_area == 0:
        return 1.0
        
    dice_score = 2.0 * intersection / total_area
    return dice_score

# def visualize_intersection(original_image, gt_mask, pred_mask, dice_score, image_id):
#     """
#     Displays the original image with ground truth and predicted masks overlaid.
#     - Ground Truth: Blue
#     - Prediction: Yellow
#     - Intersection: Green
#     """
#     img_display = np.array(original_image) / 255.0 # Normalize for display
#     gt_mask_np = gt_mask.squeeze().cpu().numpy().astype(bool)
#     pred_mask_np = pred_mask.squeeze().cpu().numpy().astype(bool)
    
#     # Create an RGBA image for displaying overlays
#     display_image_rgba = np.zeros((*img_display.shape[:2], 4))
#     display_image_rgba[..., :3] = img_display
#     display_image_rgba[..., 3] = 1.0 # Full opacity for the base image

#     # Create colored overlays
#     overlay = np.zeros_like(display_image_rgba)
    
#     # Blue for Ground Truth
#     overlay[gt_mask_np, :] = [0, 0, 1, 0.6] # RGBA
#     # Yellow for Prediction
#     overlay[pred_mask_np, :] = [1, 1, 0, 0.6] # RGBA
#     # Green for Intersection
#     overlay[gt_mask_np & pred_mask_np, :] = [0, 1, 0, 0.6] # RGBA

#     # Blend the overlay with the original image
#     final_display = Image.alpha_composite(Image.fromarray((display_image_rgba * 255).astype(np.uint8)), Image.fromarray((overlay * 255).astype(np.uint8)))

#     # Plot the result
#     plt.figure(figsize=(10, 10))
#     plt.imshow(final_display)
#     plt.axis('off')
#     plt.title(f"ID: {image_id}\nDice Score: {dice_score:.4f}\n(GT: Blue, Pred: Yellow, Intersection: Green)", fontsize=14)
#     plt.savefig(f"data/data_visualization/_{image_id}.png", bbox_inches='tight', pad_inches=0.1)
    

def calculate_all_metrics(predicted_mask, ground_truth_mask):
    """
    Calculates Dice, Sensitivity, Specificity, and Accuracy.
    """
    pred_mask_cpu = predicted_mask.squeeze().cpu()
    gt_mask_cpu = ground_truth_mask.squeeze().cpu()

    pred_flat = pred_mask_cpu.view(-1).bool()
    gt_flat = gt_mask_cpu.view(-1).bool()
    
    tp = (pred_flat & gt_flat).sum().item()
    fp = (pred_flat & ~gt_flat).sum().item()
    fn = (~pred_flat & gt_flat).sum().item()
    tn = (~pred_flat & ~gt_flat).sum().item()
    
    # Handle edge cases to avoid division by zero
    dsc = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0 if tp + fp + fn == 0 else 0.0
    se = tp / (tp + fn) if (tp + fn) > 0 else 1.0 if tp + fn == 0 else 0.0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 1.0 if tn + fp == 0 else 0.0
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 1.0

    return {'dsc': dsc, 'se': se, 'sp': sp, 'acc': acc}
    
def visualize_intersection(original_image, gt_mask, pred_mask, dice_score, image_id, prompts=None):
    """
    Displays the original image with ground truth and predicted masks overlaid.
    - Ground Truth: Blue
    - Prediction: Yellow
    - Intersection: Green
    - Positive Points: Red dots
    - Negative Points: White dots
    """
    img_display = np.array(original_image) / 255.0  # Normalize for display
    gt_mask_np = gt_mask.squeeze().cpu().numpy().astype(bool)
    pred_mask_np = pred_mask.squeeze().cpu().numpy().astype(bool)

    # Create RGBA base image
    display_image_rgba = np.zeros((*img_display.shape[:2], 4))
    display_image_rgba[..., :3] = img_display
    display_image_rgba[..., 3] = 1.0

    # Create overlay
    overlay = np.zeros_like(display_image_rgba)

    overlay[gt_mask_np, :] = [0, 0, 1, 0.6]        # Blue = GT
    overlay[pred_mask_np, :] = [1, 1, 0, 0.6]      # Yellow = Prediction
    overlay[gt_mask_np & pred_mask_np, :] = [0, 1, 0, 0.6]  # Green = Intersection

    # Blend overlays
    final_display = Image.alpha_composite(
        Image.fromarray((display_image_rgba * 255).astype(np.uint8)),
        Image.fromarray((overlay * 255).astype(np.uint8))
    )

    # Plot result
    plt.figure(figsize=(10, 10))
    plt.imshow(final_display)
    
    # Overlay point prompts if provided
    if prompts and "point_coords" in prompts and "point_labels" in prompts:
        coords = prompts["point_coords"]
        labels = prompts["point_labels"]
        for (x, y), label in zip(coords, labels):
            if label == 1:   # Positive
                plt.scatter(x, y, c="red", s=50, marker="o", edgecolors="black", linewidths=0.5)
            else:            # Negative
                plt.scatter(x, y, c="white", s=50, marker="x", edgecolors="black", linewidths=0.5)

    plt.axis('off')
    plt.title(f"ID: {image_id}\nDice Score: {dice_score:.4f}\n(GT: Blue, Pred: Yellow, Intersection: Green)", fontsize=14)
    plt.savefig(f"data/data_visualization/_{image_id}.png", bbox_inches='tight', pad_inches=0.1)
    plt.close()

# def visualize_and_save(original_image, gt_mask, pred_mask, dice_score, image_id, save_path):
#     """
#     Displays and saves the original image with masks overlaid.
#     """
#     img_display = np.array(original_image)
#     gt_mask_np = gt_mask.squeeze().cpu().numpy().astype(bool)
#     pred_mask_np = pred_mask.squeeze().cpu().numpy().astype(bool)
    
#     overlay = np.zeros_like(img_display, dtype=np.uint8)
#     overlay[gt_mask_np] = [0, 0, 255]      # Blue for GT
#     overlay[pred_mask_np] = [255, 255, 0]  # Yellow for Prediction
#     overlay[gt_mask_np & pred_mask_np] = [0, 255, 0] # Green for Intersection

#     alpha = 0.4
#     final_display = cv2.addWeighted(overlay, alpha, img_display, 1 - alpha, 0)

#     plt.figure(figsize=(10, 10))
#     plt.imshow(final_display)
#     plt.axis('off')
#     plt.title(f"ID: {image_id}\nDice Score: {dice_score:.4f}\n(GT: Blue, Pred: Yellow, Intersection: Green)", fontsize=14)
    
#     plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
#     plt.close()

def visualize_and_save(original_image, gt_mask, pred_mask, dice_score, image_id, save_path, prompts=None):
    """
    Displays and saves the original image with masks and optional point prompts.
    - Positive: Red dots
    - Negative: White crosses
    """
    img_display = np.array(original_image)
    gt_mask_np = gt_mask.squeeze().cpu().numpy().astype(bool)
    pred_mask_np = pred_mask.squeeze().cpu().numpy().astype(bool)

    overlay = np.zeros_like(img_display, dtype=np.uint8)
    overlay[gt_mask_np] = [0, 0, 255]         # Blue = GT
    overlay[pred_mask_np] = [255, 255, 0]     # Yellow = Pred
    overlay[gt_mask_np & pred_mask_np] = [0, 255, 0]  # Green = Intersection

    alpha = 0.4
    final_display = cv2.addWeighted(overlay, alpha, img_display, 1 - alpha, 0)

    plt.figure(figsize=(10, 10))
    plt.imshow(final_display)

    # Overlay point prompts if provided
    if prompts and "point_coords" in prompts and "point_labels" in prompts:
        coords = prompts["point_coords"]
        labels = prompts["point_labels"]
        for (x, y), label in zip(coords, labels):
            if label == 1:
                plt.scatter(x, y, c="red", s=50, marker="o", edgecolors="black", linewidths=0.5)
            else:
                plt.scatter(x, y, c="white", s=50, marker="x", edgecolors="black", linewidths=0.5)

    plt.axis('off')
    plt.title(f"ID: {image_id}\nDice Score: {dice_score:.4f}\n(GT: Blue, Pred: Yellow, Intersection: Green)", fontsize=14)

    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()