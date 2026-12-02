import cv2
import os

# 1. 設定存檔的資料夾名稱
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo 根目錄
save_folder = os.path.join(REPO_ROOT, 'calib', 'calibration_images')
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

# 2. 開啟攝影機 (0 通常是筆電內建鏡頭，如果是外接的 C270 可以改成 1 或 2 試試)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ 無法開啟攝影機，請檢查 USB 連接或鏡頭編號！")
    exit()

img_count = 0
print("📷 攝影機已開啟！")
print("👉 準備好平板棋盤格了嗎？")
print("👉 覺得角度 OK 時，請按【空白鍵 (Space)】拍照")
print("👉 拍完 20 張後，請按【Q】或【Esc】鍵退出")

while True:
    # 讀取當前畫面 
    ret, frame = cap.read()
    
    if not ret:
        print("❌ 無法獲取畫面")
        break

    # 顯示即時預覽畫面
    cv2.imshow('Camera Preview (Press SPACE to Capture, Q to Quit)', frame)

    # 等待按鍵輸入 (1毫秒延遲)
    key = cv2.waitKey(1) & 0xFF

    # 如果按下「空白鍵」(ASCII 碼為 32)
    if key == 32:
        # 設定檔名，例如 img_00.jpg, img_01.jpg
        img_name = f"{save_folder}/img_{img_count:02d}.jpg"
        cv2.imwrite(img_name, frame)
        print(f"✅ 喀嚓！已儲存: {img_name} (目前共 {img_count + 1} 張)")
        img_count += 1

    # 如果按下「q」(ASCII 113) 或「Esc」(ASCII 27) 則退出迴圈
    elif key == ord('q') or key == 27:
        print(f"🚪 關閉相機。共儲存了 {img_count} 張校正照片！")
        break

# 3. 釋放相機資源並關閉所有視窗
cap.release()
cv2.destroyAllWindows()