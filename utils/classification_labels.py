import numpy as np
import cv2


def lesion_skin_contrast_score(image_rgb, mask, k=11):
    """Color contrast between the lesion interior and a peri-lesional skin ring.

    The ring is `dilate(mask, k) AND NOT mask` (a band of skin ~k/2 px around the
    lesion). Score = L2 distance in CIELab between the lesion mean color and the
    ring mean color. Higher = lesion stands out more (easier to segment).
    Uses image + GT mask, so it carries appearance info the mask alone does not.
    """
    mask_bool = np.asarray(mask) > 0
    image_rgb = np.asarray(image_rgb)
    if not mask_bool.any():
        return 0.0
    if mask_bool.shape[:2] != image_rgb.shape[:2]:
        mask_bool = cv2.resize(
            mask_bool.astype(np.uint8),
            (image_rgb.shape[1], image_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        if not mask_bool.any():
            return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    skin_ring = (cv2.dilate(mask_bool.astype(np.uint8), kernel) > 0) & (~mask_bool)
    if not skin_ring.any():
        return 0.0
    lab = cv2.cvtColor(image_rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lesion_mean = lab[mask_bool].mean(axis=0)
    skin_mean = lab[skin_ring].mean(axis=0)
    return float(np.linalg.norm(lesion_mean - skin_mean))


def boundary_sharpness_score(image_rgb, mask, band=5):
    """Mean image-gradient magnitude along the lesion boundary band.

    Band = `dilate(mask) AND NOT erode(mask)` (a ~band-px strip straddling the
    contour). Score = mean Sobel gradient magnitude there. High = crisp/sharp
    border; low = fuzzy border (harder to segment). Uses image + GT mask.
    """
    mask_bool = np.asarray(mask) > 0
    image_rgb = np.asarray(image_rgb)
    if not mask_bool.any():
        return 0.0
    if mask_bool.shape[:2] != image_rgb.shape[:2]:
        mask_bool = cv2.resize(
            mask_bool.astype(np.uint8),
            (image_rgb.shape[1], image_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        if not mask_bool.any():
            return 0.0
    gray = cv2.cvtColor(image_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    k = max(3, int(band))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = mask_bool.astype(np.uint8)
    band_mask = (cv2.dilate(m, kernel) > 0) & ~(cv2.erode(m, kernel) > 0)
    if not band_mask.any():
        return 0.0
    return float(grad[band_mask].mean())


# Image+mask heuristics: name -> score_fn(image_rgb, mask) -> float (higher = easier).
# Labels are split at a quantile (median) downstream so the binary split is balanced.
IMAGE_MASK_SCORERS = {
    "lesion_skin_contrast": lesion_skin_contrast_score,
    "boundary_sharpness": boundary_sharpness_score,
}


def foreground_ratio_label(mask, threshold=0.5):
    mask = np.asarray(mask) > 0
    ratio = float(mask.mean())
    return int(ratio >= threshold), ratio


def bbox_area_ratio_label(mask, threshold=0.1):
    mask = np.asarray(mask) > 0
    coords = np.argwhere(mask)
    if coords.size == 0:
        return 0, 0.0

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    bbox_area = float((y_max - y_min + 1) * (x_max - x_min + 1))
    ratio = bbox_area / float(mask.shape[0] * mask.shape[1])
    return int(ratio >= threshold), ratio


def no_cls_label(mask, threshold=0.1):
    return 0, 0.0


HEURISTIC_REGISTRY = {
    "fg_ratio": foreground_ratio_label,
    "bbox_ratio": bbox_area_ratio_label,
    "none": no_cls_label,
}


def build_cls_label(mask, method="fg_ratio", threshold=0.1):
    if method not in HEURISTIC_REGISTRY:
        raise ValueError(f"Unknown classification heuristic: {method}")
    return HEURISTIC_REGISTRY[method](mask, threshold=threshold)
