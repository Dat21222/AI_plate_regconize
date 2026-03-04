# Sử dụng Python 3.10 bản nhẹ gọn
FROM python:3.10-slim

# Thiết lập thư mục làm việc trong container
WORKDIR /app

# Copy file requirements và cài đặt thư viện
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy toàn bộ code, model YOLO và thư mục hiện tại vào container
COPY . .

# Khai báo port sẽ chạy
EXPOSE 8000

# Lệnh khởi động server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]