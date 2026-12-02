import cv2
import os

# 1. 照片存到 repo 的 dataset/images 資料夾
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo 根目錄
save_path = os.path.join(REPO_ROOT, "dataset", "images")

# 如果資料夾不存在，就自動幫你建立
os.makedirs(save_path, exist_ok=True)

# 2. 自動檢查資料夾裡已經有幾張 jpg，接著這個數字繼續存，避免覆蓋舊檔案
existing_files = [f for f in os.listdir(save_path) if f.endswith('.jpg')]
img_count = len(existing_files)

# 3. 啟動 USB 鏡頭 (如果還是讀不到，可以把 0 改成 1 試試)
cap = cv2.VideoCapture(0)

print(f"📂 存檔路徑: {save_path}")
print(f"📊 目前資料夾已有 {img_count} 張照片")
print("=========================================")
print("👉 操作說明：按【空白鍵】截圖，按【q】退出程式")
print("=========================================")

while True:
    ret, frame = cap.read()
    if not ret:
        print("讀取不到攝影機畫面，請檢查 USB 連接！")
        break

    # 顯示鏡頭畫面
    cv2.imshow('C270 Camera - Press Space to capture', frame)

    # 等待按鍵輸入 (1毫秒)
    key = cv2.waitKey(1) & 0xFF

    # 如果按下【空白鍵】(ASCII 碼為 32)
    if key == 32:
        # 設定檔名，例如：img_0001.jpg (如果你之前拍的移過來，它會自動接續編號)
        img_name = os.path.join(save_path, f"img_{img_count:04d}.jpg")
        
        # 存檔
        cv2.imwrite(img_name, frame)
        img_count += 1
        print(f"✅ 成功截圖！目前累積張數: {img_count} 張")

    # 如果按下【q】或【Esc】(ASCII 27) 則跳出迴圈
    elif key == ord('q') or key == 27:
        print("結束程式。")
        break

# 釋放資源並關閉視窗
cap.release()
cv2.destroyAllWindows()