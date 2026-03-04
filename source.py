"""
YOLOv8 + EasyOCR License Plate Recognition Pipeline (Strict VN Format)
Features:
- Config file support & Fallback mechanism
- IMPROVED: Upscaling images for better OCR accuracy
- IMPROVED: Optimized OCR parameters (beamsearch, mag_ratio)
- ADDED: Strict validation for format: 2 digits - 1 letter - 6 digits
"""

import os
import argparse
import cv2
import numpy as np
import easyocr
from ultralytics import YOLO
import math
from imutils.perspective import order_points
import json
import re  # Thư viện Regular Expression để xử lý chuỗi

# ==================== CONFIG HELPER ====================
def load_config(config_path):
    if not os.path.exists(config_path):
        print(f"[WARNING] Config file not found at: {config_path}. Using internal defaults.")
        return {}
    with open(config_path, 'r', encoding='utf-8') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}

# ==================== VALIDATION & CORRECTION (UPDATED) ====================
def validate_vn_plate_format(text):
    """
    Kiểm tra và sửa lỗi format biển số Việt Nam (Xe máy & Ô tô).
    Hỗ trợ xử lý nhiễu: 
    - 594V183357 (10 chars) -> Xóa số '4' thừa -> 59V183357 (9 chars chuẩn)
    """
    # 1. Xóa ký tự lạ, giữ lại Chữ và Số, chuyển thành in hoa
    clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
    
    # LOGIC MỚI: XỬ LÝ ĐỘ DÀI 8, 9, HOẶC 10 KÝ TỰ
    
    # Trường hợp 1: Độ dài 10 (Thường do dư 1 số ở giữa vì ốc vít/gạch ngang)
    # Ví dụ: 594V183357 (Dư số 4)
    if len(clean_text) == 10:
        # Thử bỏ ký tự thứ 3 (index 2) xem có ra chuẩn 9 ký tự không
        # (Thường nhiễu nằm giữa mã tỉnh và series)
        temp_text = clean_text[:2] + clean_text[3:]
        if check_pattern_9_chars(temp_text):
            return temp_text
            
        # Nếu không, thử bỏ ký tự thứ 4 (index 3)
        temp_text = clean_text[:3] + clean_text[4:]
        if check_pattern_9_chars(temp_text):
            return temp_text

    # Trường hợp 2: Độ dài 9 (Chuẩn xe máy mới hoặc oto)
    if len(clean_text) == 9:
        # Sửa các lỗi ký tự phổ biến trước khi check regex
        clean_text = fix_common_ocr_errors(clean_text)
        if check_pattern_9_chars(clean_text):
            return clean_text

    # Trường hợp 3: Độ dài 8 (Biển cũ 4 số)
    # Ví dụ: 29H1-1234 -> 29H11234
    if len(clean_text) == 8:
         # Logic check đơn giản hơn cho biển 4 số
         if clean_text[:2].isdigit() and clean_text[-4:].isdigit():
             return clean_text

    return None

def fix_common_ocr_errors(text):
    """Hàm phụ: Sửa các lỗi nhầm lẫn O/0, B/8, I/1... dựa trên vị trí"""
    chars = list(text)
    # Vị trí 0,1 (Mã tỉnh): Phải là SỐ
    for i in [0, 1]:
        if chars[i] in 'ODQ': chars[i] = '0'
        elif chars[i] == 'Z': chars[i] = '2'
        elif chars[i] == 'B': chars[i] = '8'
        elif chars[i] == 'A': chars[i] = '4'
        elif chars[i] == 'G': chars[i] = '6'
        elif chars[i] == 'S': chars[i] = '5'

    # Vị trí 2 (Series): Thường là CHỮ (Xe máy), nhưng xe con có thể là Chữ
    # Ta ưu tiên sửa số 0 -> D, 8 -> B nếu nó nằm ở vị trí series
    if chars[2] == '0': chars[2] = 'D'
    elif chars[2] == '8': chars[2] = 'B'
    elif chars[2] == '5': chars[2] = 'S'
    
    # 6 ký tự cuối: Phải là SỐ
    for i in range(3, 9):
        if chars[i] in 'ODQ': chars[i] = '0'
        elif chars[i] == 'Z': chars[i] = '2'
        elif chars[i] == 'B': chars[i] = '8'
        elif chars[i] == 'A': chars[i] = '4'
        elif chars[i] == 'G': chars[i] = '6'
        elif chars[i] == 'S': chars[i] = '5'
        elif chars[i] == 'I': chars[i] = '1'

    return "".join(chars)

def check_pattern_9_chars(text):
    """
    Kiểm tra biển 9 ký tự theo chuẩn phổ biến VN:

    Dạng phổ biến:
    2 số – 1 chữ – 1 số – 5 số
    Ví dụ:
    59F113860
    30A123456
    43H212345
    """

    pattern = r'^\d{2}[A-Z]\d\d{5}$'
    return re.match(pattern, text) is not None
    
# ==================== MODEL & DETECTION ====================
def load_model(weights_path: str, device: str = 'cpu'):
    print(f"[INFO] Loading YOLO model from: {weights_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")
    model = YOLO(weights_path)
    print("[INFO] YOLO model loaded successfully")
    return model

def detect_plates_yolo(img, model, conf=0.25, iou=0.45):
    """Run YOLOv8 inference."""
    results = model.predict(source=img, conf=conf, iou=iou, agnostic_nms=True, verbose=False)
    dets = []
    if len(results) == 0:
        return dets
    res = results[0]
    if hasattr(res, 'boxes') and res.boxes is not None:
        for box in res.boxes:
            xyxy = box.xyxy.cpu().numpy().astype(int)[0]
            score = box.conf.item()
            x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
            dets.append((x1, y1, x2, y2, score))
    return dets

def expand_bbox(x1, y1, x2, y2, img_shape, scale=0.05):
    h, w = img_shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    pad_w = int(bw * scale)
    pad_h = int(bh * scale)
    nx1 = max(0, x1 - pad_w)
    ny1 = max(0, y1 - pad_h)
    nx2 = min(w - 1, x2 + pad_w)
    ny2 = min(h - 1, y2 + pad_h)
    return nx1, ny1, nx2, ny2

# ==================== IMAGE PROCESSING ====================
def deskew_plate(crop):
    """Perspective transform to flatten the plate."""
    orig = crop.copy()
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return orig

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    best = contours[0]
    peri = cv2.arcLength(best, True)
    approx = cv2.approxPolyDP(best, 0.02 * peri, True)
    
    if len(approx) == 4:
        box = approx.reshape(4, 2)
    else:
        rect = cv2.minAreaRect(best)
        box = cv2.boxPoints(rect).astype(int)

    try:
        box = order_points(box.astype('float32'))
    except:
        return orig

    (tl, tr, br, bl) = box
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))
    
    if maxHeight < 20 or maxWidth < 20:
        return orig

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype='float32')

    M = cv2.getPerspectiveTransform(box, dst)
    warp = cv2.warpPerspective(orig, M, (maxWidth, maxHeight))
    
    if warp.shape[1] < warp.shape[0]:
        warp = cv2.rotate(warp, cv2.ROTATE_90_CLOCKWISE)
    return warp

def enhance_plate_image(plate_bgr):
    """Cải thiện ảnh: Upscale, tăng tương phản, sharpen."""
    h, w = plate_bgr.shape[:2]
    if h < 300:
        scale = 300 / h
        scale = min(scale, 3.0) 
        if scale > 1.0:
            plate_bgr = cv2.resize(plate_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    kernel = np.array([[0, -1, 0], 
                       [-1, 5,-1], 
                       [0, -1, 0]])
    enhanced = cv2.filter2D(enhanced, -1, kernel)
    final = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    return final

def split_lines_by_projection(img_bgr):
    """Tách biển 2 dòng bằng biểu đồ histogram ngang."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    row_sum = np.sum(th, axis=1)
    h = th.shape[0]
    
    kernel_size = max(3, h // 20)
    kernel = np.ones(kernel_size) / kernel_size
    convolved = np.convolve(row_sum, kernel, mode='same')
    
    val_min, val_max = convolved.min(), convolved.max()
    if val_max - val_min == 0: return [img_bgr]
    
    norm = (convolved - val_min) / (val_max - val_min)
    
    mid_start, mid_end = int(h * 0.3), int(h * 0.7)
    mid_region = norm[mid_start:mid_end]
    
    if len(mid_region) == 0: return [img_bgr]

    min_idx_local = np.argmin(mid_region)
    min_idx_global = mid_start + min_idx_local
    
    if norm[min_idx_global] < 0.3:
        split_y = min_idx_global
        margin = 2
        top = img_bgr[0 : split_y + margin, :]
        bottom = img_bgr[split_y - margin : h, :]
        
        if top.shape[0] > h*0.2 and bottom.shape[0] > h*0.2:
            return [top, bottom]
            
    return [img_bgr]

def ocr_plate(plate_bgr, reader, allowlist=None):
    """Run OCR."""
    plate_rgb = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)
    
    args = {
        'detail': 0, 
        'decoder': 'beamsearch', 
        'beamWidth': 5,
        'mag_ratio': 2.0, 
        'paragraph': False
    }
    if allowlist:
        args['allowlist'] = allowlist

    try:
        text_results = reader.readtext(plate_rgb, **args)
        final_text = "".join(text_results)
        final_text = final_text.replace(" ", "").replace("-", "").replace(".", "")
        return final_text, 1.0
    except Exception as e:
        print(f"[ERROR] OCR Failed: {e}")
        return "", 0.0

# ==================== MAIN PIPELINE ====================
def process_image(img_input, model, reader, out_dir=None, debug=False):
    if isinstance(img_input, str):
        img = cv2.imread(img_input)
        if img is None:
            print(f"[ERROR] Could not read image: {img_input}")
            return []
    else:
        # Nếu đã là mảng OpenCV từ API truyền vào
        img = img_input
        if img is None or img.size == 0:
            print("[ERROR] Empty image data received.")
            return []
        
    detections = detect_plates_yolo(img, model)
    
    if len(detections) == 0:
        print("[WARNING] No plate detected. Fallback to full image.")
        h, w = img.shape[:2]
        detections = [(0, 0, w, h, 1.0)] 
    
    results = []
    vis = img.copy()
    
    for i, (x1, y1, x2, y2, score) in enumerate(detections):
        is_fallback = (score == 1.0 and x1 == 0)
        
        if is_fallback:
            crop = img
            warp = crop 
        else:
            ex1, ey1, ex2, ey2 = expand_bbox(x1, y1, x2, y2, img.shape, scale=0.08)
            crop = img[ey1:ey2, ex1:ex2]
            warp = deskew_plate(crop)
            
        enhanced = enhance_plate_image(warp)
        lines = split_lines_by_projection(enhanced)
        
        ocr_texts = []
        
        for j, line_img in enumerate(lines):
            # Allowlist: Chỉ nhận chữ in hoa và số
            allowlist = 'ABCDEFGHKLMNPSTUVXYZ0123456789' 
            text, _ = ocr_plate(line_img, reader, allowlist=allowlist)
            
            if len(text) > 0:
                ocr_texts.append(text)
            
            if out_dir:
                fname = f"plate_{i}_line_{j}.jpg"
                cv2.imwrite(os.path.join(out_dir, fname), line_img)

        # === PHẦN XỬ LÝ KẾT QUẢ VỚI ĐIỀU KIỆN MỚI ===
        raw_text = "".join(ocr_texts)
        
        # Kiểm tra và sửa lỗi theo format 9 ký tự
        valid_text = validate_vn_plate_format(raw_text)
        
        if valid_text:
            print(f"   >>> {valid_text} ")
            results.append(valid_text)
            
            # Vẽ màu XANH LÁ nếu đúng format
            if debug:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Vẽ text nền đen chữ trắng cho dễ nhìn
                label_size = cv2.getTextSize(valid_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                cv2.rectangle(vis, (x1, y1 - 30), (x1 + label_size[0], y1), (0, 255, 0), -1)
                cv2.putText(vis, valid_text, (x1, y1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        else:
            print(f"   >>> [IGNORED] Invalid format: {raw_text}")
            # Vẽ màu ĐỎ nếu sai format (để debug)
            if debug:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)

    if out_dir:
        cv2.imwrite(os.path.join(out_dir, "result_debug.jpg"), vis)
        
    return results

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--source', default=None)
    parser.add_argument('--model', default=None)
    parser.add_argument('--out', default=None)
    parser.add_argument('--device', default=None)
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args()

def main():
    args = parse_args()
    config = load_config(args.config)
    
    model_path = args.model if args.model else config.get('model_path', 'models\plate_yolo.pt')
    source = args.source if args.source else config.get('source_path')
    out_dir = args.out if args.out else config.get('output_dir', './out')
    device = args.device if args.device else config.get('device', 'cpu')
    debug = args.debug or config.get('debug', False)
    
    os.makedirs(out_dir, exist_ok=True)
    
    if not source:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        source = filedialog.askopenfilename()
    
    print(f"--- Processing: {source} ---")
    
    try:
        model = load_model(model_path, device)
        print("[INFO] Loading EasyOCR (English)...")
        reader = easyocr.Reader(['en'], gpu=(device != 'cpu'))
        
        process_image(source, model, reader, out_dir, debug)
        print("[INFO] Completed.")
        
    except Exception as e:
        print(f"[CRITICAL ERROR] {e}")

if __name__ == "__main__":
    main()