from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import cv2
import numpy as np
import easyocr
from contextlib import asynccontextmanager

# Import các hàm từ source.py của bạn
from source import load_model, process_image, load_config

# Biến toàn cục lưu trữ model trên bộ nhớ
yolo_model = None
ocr_reader = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Hàm này chạy một lần duy nhất khi khởi động Server.
    Dùng để load Model AI vào RAM/VRAM, giúp các request sau chạy cực nhanh.
    """
    global yolo_model, ocr_reader
    print("[API INFO] Đang khởi tạo models...")
    
    # Đọc cấu hình từ file config.json
    config = load_config('config.json')
    model_path = config.get('model_path', 'models/plate_yolo.pt')
    device = config.get('device', 'cpu')
    
    # Load YOLO model
    try:
        yolo_model = load_model(model_path, device)
    except Exception as e:
        print(f"[API ERROR] Không thể load YOLO model: {e}")
        
    # Load EasyOCR
    print("[API INFO] Đang load EasyOCR (English)...")
    ocr_reader = easyocr.Reader(['en'], gpu=(device != 'cpu'))
    
    print("[API INFO] Models đã sẵn sàng nhận request!")
    yield
    
    # Chạy khi tắt server
    print("[API INFO] Tắt server, dọn dẹp tài nguyên...")

# Khởi tạo FastAPI app
app = FastAPI(
    title="License Plate Recognition API", 
    description="API nhận diện biển số xe sử dụng YOLOv8 và EasyOCR (Tối ưu hóa In-memory cho ESP32)",
    lifespan=lifespan
)

@app.get("/")
def read_root():
    return {"message": "LPR API đang hoạt động bình thường!"}

@app.post("/api/recognize")
async def recognize_plate(file: UploadFile = File(...)):
    """
    Endpoint tối ưu cho ESP32: Nhận byte ảnh và xử lý 100% trên RAM
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Vui lòng gửi file hình ảnh hợp lệ.")

    try:
        # 1. Đọc luồng byte (binary) của ảnh trực tiếp vào RAM
        image_bytes = await file.read()
        
        # 2. Chuyển đổi dãy byte thành mảng 1 chiều của Numpy (kiểu uint8)
        nparr = np.frombuffer(image_bytes, np.uint8)
        
        # 3. Giải mã mảng này thành ảnh BGR của OpenCV (tương đương cv2.imread)
        img_cv2 = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img_cv2 is None:
            raise ValueError("Không thể giải mã dữ liệu hình ảnh từ ESP32.")

        # 4. Đưa thẳng ảnh OpenCV vào AI xử lý
        # Lưu ý: file source.py cần được cập nhật để hàm process_image nhận được biến img_cv2
        results = process_image(img_cv2, yolo_model, ocr_reader, out_dir=None, debug=False)

        return {
            "filename": file.filename,
            "status": "success",
            "detected_plates": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi hệ thống AI: {str(e)}")

if __name__ == "__main__":
    # Lệnh chạy server (chạy trực tiếp file này)
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)