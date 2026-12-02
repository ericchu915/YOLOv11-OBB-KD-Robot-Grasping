import numpy as np
import cv2
import glob
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo 根目錄
CALIB_DIR = os.path.join(REPO_ROOT, 'calib')

# ================= 參數設定區 =================
# 1. 棋盤格的「內角點」數量 (橫向交點數, 縱向交點數)
CHESSBOARD_SIZE = (8, 6) 

# 2. 螢幕上測量到的一個方格邊長 (單位: mm)
SQUARE_SIZE_MM = 20 

# 3. 你存放照片的資料夾路徑 (支援 jpg 或 png)
image_files = glob.glob(os.path.join(CALIB_DIR, 'calibration_images', '*.jpg')) 
# ============================================

# 準備真實世界的 3D 座標點 (Z恆為0)
# 格式如: (0,0,0), (24.5,0,0), (49,0,0) ...
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp = objp * SQUARE_SIZE_MM

# 建立兩個陣列，用來儲存所有圖片的 3D 點和 2D 點
objpoints = [] # 真實世界中的 3D 點
imgpoints = [] # 圖片上的 2D 像素點

print(f"📷 找到 {len(image_files)} 張照片，開始尋找棋盤格角點...")

for fname in image_files:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 尋找棋盤格角點
    ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)

    # 如果找到了，就加入陣列
    if ret == True:
        objpoints.append(objp)
        
        # 亞像素級精確化 (讓角點定位精準到小數點後的像素)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
        
        # (選用) 在畫面上畫出角點並顯示，確認抓取是否正確
        cv2.drawChessboardCorners(img, CHESSBOARD_SIZE, corners2, ret)
        cv2.imshow('img', img)
        cv2.waitKey(100) # 顯示 0.1 秒

cv2.destroyAllWindows()

# ============== 核心：執行張氏標定法 ==============
print("\n⚙️ 正在進行張氏標定矩陣運算...")
ret, camera_matrix, distortion_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None)

print("\n✅ 標定完成！")
print("====================================")
print("1. 相機內參矩陣 (Camera Matrix K):")
print(np.round(camera_matrix, 2))
print("\n2. 鏡頭畸變係數 (Distortion Coefficients):")
print(np.round(distortion_coeffs, 4))
print("====================================")

# 將算出的矩陣存檔，以後寫專題主程式時直接載入即可
np.savez(os.path.join(CALIB_DIR, 'camera_calib_data.npz'), K=camera_matrix, D=distortion_coeffs)
print("💾 校正數據已存檔為 'calib/camera_calib_data.npz'")