import cv2
import warnings

import numpy as np

_STAR_FALLBACK_WARNED = False

class TilingData:
    def __init__(self, feature_width: int, feature_height: int, tile_size: int) -> None:
        self.feature_width = feature_width
        self.feature_height = feature_height
        self.tile_size = tile_size
    

def non_linear_func(val: float, factor: float = 0.75, start: float=0.1, end: float=0.9)->float:
    """A non linear function from the paper

    Args:
        val (float): the input value (tile value) value in [0,1]
        factor (float, optional): beta zero or factor, this describe the grafik of the value. Defaults to 0.25.
        start (float, optional): beta one, this is start value. Defaults to 0.1.
        end (float, optional): beta two, this is the end value. Defaults to 0.9.

    Returns:
        float: value in range of [start, end] or [end, start] if start > end
    """
    if (factor>=0.5):
        return start+(end-start)*(pow(val, 2*factor-1))
    else:
        return start+(end-start)*(pow(val, 1/(1-2*factor)))
    
def tiling_and_weight(tileData: TilingData, keypoints: list[cv2.KeyPoint], weight: float):
    """_summary_

    Args:
        tileData (TilingData): _description_
        keypoints (list[cv2.KeyPoint]): _description_
        weight (float): _description_

    Returns:
        _type_: _description_
    """
    feature_width = tileData.feature_width
    feature_height = tileData.feature_height
    tile_size = tileData.tile_size
    feature_map = [[0.0] * feature_width for _ in range(feature_height)]
    total = 0
    # Accumulate
    for point in keypoints:
        x, y = point.pt
        x//=tile_size;y//=tile_size
        feature_map[int(y)][int(x)]+=1
        total+=1
    # Normalize
    if (total>0):
        for i in range(feature_height):
            for j in range(feature_width):
                feature_map[i][j]*=(weight/total)
    return feature_map
    
def _star_detector():
    """Return a STAR detector, fallback to SIFT when contrib is missing."""
    global _STAR_FALLBACK_WARNED
    xfeatures = getattr(cv2, "xfeatures2d", None)
    if xfeatures is not None and hasattr(xfeatures, "StarDetector_create"):
        return xfeatures.StarDetector_create()
    if hasattr(cv2, "SIFT_create"):
        if not _STAR_FALLBACK_WARNED:
            warnings.warn(
                "cv2.xfeatures2d.STAR is unavailable; using SIFT as a fallback.",
                RuntimeWarning,
                stacklevel=2,
            )
            _STAR_FALLBACK_WARNED = True
        return cv2.SIFT_create()
    if not _STAR_FALLBACK_WARNED:
        warnings.warn(
            "No STAR/SIFT detector is available; STAR features will be zero.",
            RuntimeWarning,
            stacklevel=2,
        )
        _STAR_FALLBACK_WARNED = True
    return None

def extract_feature(img: cv2.typing.MatLike, tile_size: int, weights: list[float])->list[list[float]] | None:
    height, width = img.shape[:2]
    if (width%tile_size!=0 or height%tile_size!=0):
        print(
            f"Error: Size of the image cannot be divided evenly with image width: {width} "
            f"and height: {height} on tile size of {tile_size}"
        )
        return 
    feature_width, feature_height = width//tile_size, height//tile_size
    tilingData = TilingData(
        feature_width=feature_width,
        feature_height=feature_height,
        tile_size=tile_size
    )
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    # Get features
    fast = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True)
    kp_fast: list[cv2.KeyPoint] = fast.detect(gray, None)
    fm_fast = tiling_and_weight(tileData=tilingData, keypoints=kp_fast, weight=weights[0])
    # 2. Deteksi dengan STAR (membutuhkan opencv-contrib-python)
    star = _star_detector()
    kp_star: list[cv2.KeyPoint] = star.detect(gray, None) if star is not None else []
    fm_star = tiling_and_weight(tileData=tilingData, keypoints=kp_star, weight=weights[1])
    # 3. Deteksi dengan ORB (sebagai pembanding)
    orb = cv2.ORB_create(nfeatures=500)
    kp_orb: list[cv2.KeyPoint] = orb.detect(gray, None)
    fm_orb = tiling_and_weight(tileData=tilingData, keypoints=kp_orb, weight=weights[2])
    # Merge
    comp_qual: list[list[float]] = [
        [
            non_linear_func(val=x+y+z)
            for x,y,z in zip(fm_fast[i], fm_star[i], fm_orb[i])
        ]
        for i in range(feature_height)
    ]
    
    return comp_qual

# Bridge dipakai oleh JPEG lewat compress_jpeg_from_cico.
def extract_quality_grid(
    img: cv2.typing.MatLike,
    tile_size: int,
    weights: tuple[float, float, float] = (1/3, 1/3, 1/3),
    *,
    pad: bool = True,
):
    """Return per-tile CICO quality grid. Non-divisible images are padded."""
    if tile_size < 1:
        raise ValueError("tile_size harus lebih dari 0")
    height, width = img.shape[:2]
    source = img
    if pad:
        pad_h = (-height) % tile_size
        pad_w = (-width) % tile_size
        if pad_h or pad_w:
            source = cv2.copyMakeBorder(
                img, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE
            )
    quality = extract_feature(source, tile_size, list(weights))
    if quality is None:
        return None
    rows = (height + tile_size - 1) // tile_size
    columns = (width + tile_size - 1) // tile_size
    grid = np.asarray(quality, dtype=np.float32)
    return grid[:rows, :columns]

def normalize_quality_grid(grid: np.ndarray) -> np.ndarray:
    """Min-max normalize a quality grid to [0, 1]."""
    array = np.asarray(grid, dtype=np.float32)
    if array.size == 0:
        return array
    if not np.isfinite(array).all():
        raise ValueError("quality grid must contain only finite values")
    low = float(array.min())
    high = float(array.max())
    if high - low < 1e-8:
        return np.full_like(array, 0.5)
    return (array - low) / (high - low)

if __name__ == "__main__":
    img = cv2.imread("sample4.png", cv2.IMREAD_GRAYSCALE)
    WEIGHTS = [1/3,1/3,1/3] # Sum must equal 1 and not exceed 1
    assert(sum(WEIGHTS)<=1)
    assert(not (img is None))
    print(f"Shape: {img.shape}, tiles: ({img.shape[0]/64},{img.shape[1]/64})")
    print(extract_feature(img=img, tile_size=64, weights=WEIGHTS))