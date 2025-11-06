import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
from collections import deque
import csv

INPUT_IMAGE_FILE = "harambe.jpg"     
USE_ADAPTIVE = False                  
ADAPTIVE_RADIUS = 9                   
ADAPTIVE_K = 0.98                     
SE_TYPE = "cross"                     
SE_SIZE = 5                           
SHOW_FIGURES = False

OUTPUT_FOLDER = "output_results"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def load_image_to_numpy(filename):
    img_pil = Image.open(filename).convert('L') 
    return np.array(img_pil), img_pil

def save_image(arr, filename):
    arr_to_save = arr if arr.dtype == np.uint8 else arr.astype(np.uint8)
    Image.fromarray(arr_to_save).save(filename)
    print(f"[saved] {filename}")

def show_gray(arr, title):
    plt.figure()
    plt.imshow(arr, cmap='gray')
    plt.title(title)
    plt.axis('off')

def histogram256(img):
    hist, _ = np.histogram(img, bins=256, range=(0, 256))
    return hist

def otsu_threshold(img):
    hist = histogram256(img)
    total = img.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b, w_b, var_max, thr = 0.0, 0.0, -1.0, 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0: 
            continue
        w_f = total - w_b
        if w_f == 0: 
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > var_max:
            var_max, thr = var_between, t
    return thr

def segment_threshold_gt(img, thr):
    out = np.zeros_like(img, dtype=np.uint8)
    rows, cols = img.shape
    for r in range(rows):
        for c in range(cols):
            if img[r, c] > thr:
                out[r, c] = 1
    return out

def choose_polarity(img, thr):
    seg_bright = segment_threshold_gt(img, thr)       
    seg_dark = 1 - segment_threshold_gt(img, thr - 1) 

    def fg_ratio(b): return b.mean() * 100.0
    r1 = fg_ratio(seg_bright)
    r2 = fg_ratio(seg_dark)

    def score(r):
        if 1.0 <= r <= 60.0: return 0.0
        return abs(r - 20.0)

    chosen = seg_bright if score(r1) <= score(r2) else seg_dark
    polarity = "bright>thr" if chosen is seg_bright else "dark<thr"
    return chosen, polarity, r1, r2

def box_mean(img, r=7):
    h, w = img.shape
    out = np.zeros_like(img, dtype=np.float32)
    for y in range(h):
        y0, y1 = max(0, y-r), min(h, y+r+1)
        for x in range(w):
            x0, x1 = max(0, x-r), min(w, x+r+1)
            out[y, x] = img[y0:y1, x0:x1].mean()
    return out

def adaptive_segment(img, r=7, k=0.95):
    m = box_mean(img, r)
    return (img > (k * m)).astype(np.uint8)

def make_se_square(k):
    return np.ones((k, k), dtype=np.uint8)

def make_se_cross(k):
    se = np.zeros((k, k), dtype=np.uint8)
    c = k // 2
    se[:, c] = 1
    se[c, :] = 1
    return se

def build_se(kind="square", k=5):
    if kind == "square":
        return make_se_square(k)
    elif kind == "cross":
        return make_se_cross(k)
    else:
        raise ValueError("SE_TYPE must be 'square' or 'cross'")

def erosion_se(bin_img, se):
    rows, cols = bin_img.shape
    sh, sw = se.shape
    oy, ox = sh // 2, sw // 2
    out = np.zeros_like(bin_img, dtype=np.uint8)

    for r in range(oy, rows - oy):
        for c in range(ox, cols - ox):
            ok = True
            for j in range(sh):
                for i in range(sw):
                    if se[j, i] == 1 and bin_img[r + j - oy, c + i - ox] == 0:
                        ok = False; break
                if not ok: break
            out[r, c] = 1 if ok else 0
    return out

def dilation_se(bin_img, se):
    rows, cols = bin_img.shape
    sh, sw = se.shape
    oy, ox = sh // 2, sw // 2
    out = np.zeros_like(bin_img, dtype=np.uint8)

    for r in range(oy, rows - oy):
        for c in range(ox, cols - ox):
            hit = False
            for j in range(sh):
                for i in range(sw):
                    if se[j, i] == 1 and bin_img[r + j - oy, c + i - ox] == 1:
                        hit = True; break
                if hit: break
            out[r, c] = 1 if hit else 0
    return out

def opening_se(b, se):
    return dilation_se(erosion_se(b, se), se)

def closing_se(b, se):
    return erosion_se(dilation_se(b, se), se)

def xor(a, b):
    return (a ^ b).astype(np.uint8)

def ensure_uint8_mask(b):
    return (b * 255).astype(np.uint8)

def pixel_stats(mask):
    s = int(mask.sum())
    fg = mask.mean() * 100.0
    return s, fg

def count_components_4(mask):
    """Count 4-connected components on binary mask {0,1}."""
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=np.uint8)
    def neighbors(y, x):
        for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            yy, xx = y+dy, x+dx
            if 0 <= yy < h and 0 <= xx < w:
                yield yy, xx

    comp = 0
    for y in range(h):
        for x in range(w):
            if mask[y,x] == 1 and visited[y,x] == 0:
                comp += 1
                q = deque([(y,x)])
                visited[y,x] = 1
                while q:
                    cy, cx = q.popleft()
                    for yy, xx in neighbors(cy, cx):
                        if mask[yy,xx] == 1 and visited[yy,xx] == 0:
                            visited[yy,xx] = 1
                            q.append((yy,xx))
    return comp

def boundary_length_4(mask):
    """Approx perimeter: count foreground pixels that touch any background (4-neigh)."""
    h, w = mask.shape
    cnt = 0
    for y in range(h):
        for x in range(w):
            if mask[y,x] == 1:
                for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                    yy, xx = y+dy, x+dx
                    if not (0 <= yy < h and 0 <= xx < w) or mask[yy,xx] == 0:
                        cnt += 1
                        break
    return cnt

def print_and_collect_metrics(name, mask, store):
    s, fg = pixel_stats(mask)
    comps = count_components_4(mask)
    perim = boundary_length_4(mask)
    print(f"{name:26s} sum={s:10d}  fg%={fg:6.2f}  comps={comps:6d}  perim={perim:7d}")
    store.append({
        "name": name, "sum": s, "fg_percent": round(fg, 3),
        "components": comps, "perimeter_4": perim
    })

if __name__ == "__main__":
    gray, _ = load_image_to_numpy(INPUT_IMAGE_FILE)
    save_image(gray, f"{OUTPUT_FOLDER}/0_original.png")

    if USE_ADAPTIVE:
        seg = adaptive_segment(gray, ADAPTIVE_RADIUS, ADAPTIVE_K)
        thr = None
        polarity = "adaptive"
        r1 = r2 = None
        print(f"Adaptive threshold used: r={ADAPTIVE_RADIUS}, k={ADAPTIVE_K}")
    else:
        thr = otsu_threshold(gray)
        seg, polarity, r1, r2 = choose_polarity(gray, thr)
        print(f"Otsu threshold: {thr}")
        print(f"Foreground ratios  bright>thr={r1:.1f}%   dark<thr={r2:.1f}%")
        print(f"Chosen polarity: {polarity}")

    save_image(ensure_uint8_mask(seg), f"{OUTPUT_FOLDER}/1_segmented.png")

    se = build_se(SE_TYPE, SE_SIZE)
    print(f"Structuring element: {SE_TYPE} {SE_SIZE}x{SE_SIZE}")

    opened = opening_se(seg, se)
    cleaned = closing_se(opened, se)

    save_image(ensure_uint8_mask(opened), f"{OUTPUT_FOLDER}/2_opening.png")
    save_image(ensure_uint8_mask(cleaned), f"{OUTPUT_FOLDER}/3_closing.png")

    diff_open = xor(seg, opened)
    diff_close = xor(opened, cleaned)
    save_image(ensure_uint8_mask(diff_open),  f"{OUTPUT_FOLDER}/4_diff_seg_vs_open.png")
    save_image(ensure_uint8_mask(diff_close), f"{OUTPUT_FOLDER}/5_diff_open_vs_close.png")

    metrics = []
    print("\n== Metrics ==")
    if thr is not None:
        print(f"Used Otsu threshold = {thr}, polarity = {polarity}")
    print_and_collect_metrics("Segmented (raw)", seg, metrics)
    print_and_collect_metrics("After Opening", opened, metrics)
    print_and_collect_metrics("After Closing", cleaned, metrics)
    print_and_collect_metrics("XOR Seg vs Open", diff_open, metrics)
    print_and_collect_metrics("XOR Open vs Close", diff_close, metrics)

    txt_path = os.path.join(OUTPUT_FOLDER, "metrics.txt")
    with open(txt_path, "w") as f:
        if thr is not None:
            f.write(f"Otsu threshold: {thr}\nChosen polarity: {polarity}\n")
            f.write(f"Foreground ratios  bright>thr={r1:.1f}%   dark<thr={r2:.1f}%\n\n")
        f.write(f"{'name':26s} {'sum':>10s}  {'fg%':>8s}  {'comps':>8s}  {'perim':>8s}\n")
        for m in metrics:
            f.write(f"{m['name']:26s} {m['sum']:10d}  {m['fg_percent']:8.3f}  {m['components']:8d}  {m['perimeter_4']:8d}\n")

    csv_path = os.path.join(OUTPUT_FOLDER, "metrics.csv")
    with open(csv_path, "w", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=["name","sum","fg_percent","components","perimeter_4"])
        writer.writeheader()
        writer.writerows(metrics)

    print(f"\nAll images saved in folder: {OUTPUT_FOLDER}")
    print(f"Metrics saved to: {txt_path} and {csv_path}")

    if SHOW_FIGURES:
        show_gray(gray, "Original Grayscale")
        show_gray(ensure_uint8_mask(seg), "Segmented")
        show_gray(ensure_uint8_mask(opened), "After Opening")
        show_gray(ensure_uint8_mask(cleaned), "After Closing")
        show_gray(ensure_uint8_mask(diff_open), "XOR: Seg vs Open")
        show_gray(ensure_uint8_mask(diff_close), "XOR: Open vs Close")
        plt.show()