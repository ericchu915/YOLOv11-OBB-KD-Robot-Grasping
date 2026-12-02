import cv2
import numpy as np
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo 根目錄

# ==========================================
# ✍️ 請在這裡填寫你的 9 組數據
# ==========================================

# 1. 填入你點出來的 9 個【像素點】(u, v)
# 建議點位分佈：外圈 4 個角落、四邊中點 4 個、正中央 1 個

pts_pixel = np.array([
    [526.44, 358.56],  # 點位 1
    [524.79, 237.45],  # 點位 2
    [525.26, 122.79],  # 點位 3
    [381.52, 357.76],  # 點位 4
    [380.24, 236.03],  # 點位 5
    [381.57, 122.90],  # 點位 6
    [194.02, 349.96],  # 點位 7
    [196.15, 234.35],  # 點位 8
    [199.12, 120.64]   # 點位 9
], dtype=np.float32)

# 2. 填入對應的 9 個【實體座標】(X, Y) 單位:mm
# 順序必須跟上面完全對應！
pts_robot = np.array([
    [233.1, -64.7], # 點位 1 (對應左上)
    [183.0, -63.6],  # 點位 2 (對應右上)
    [131.9, -63.0],   # 點位 3 (對應左下)
    [233.8, -9.9],   # 點位 4 (對應右下)
    [183.0, -9.5], # 點位 5 (對應新增)
    [130.0, -5.9],   # 點位 6 (對應新增)
    [233.5, 66.0],  # 點位 7 (對應新增)
    [183.8, 63.9],  # 點位 8 (對應新增)
    [131.9, 63.2]   # 點位 9 (對應新增)
], dtype=float)

# ==========================================
# ⚙️ 自動計算並存檔 (最小平方法 + RANSAC 抗雜訊)
# ==========================================

# 計算單應性矩陣 H
# 只要點數 > 4，底層就會自動使用最小平方法尋找整體最佳解
# 加入 cv2.RANSAC 與 容許誤差值(5.0像素)，可避免單一壞點拖累整體精準度
H, status = cv2.findHomography(pts_pixel, pts_robot, cv2.RANSAC, 5.0)  

if H is not None:
    print("✅ 成功生成 9 點【終極精準版】動作解碼矩陣 (H)：")
    print(H)

    # 把 H 矩陣存成檔案，供 YOLO 主程式讀取
    np.save(os.path.join(REPO_ROOT, 'calib', 'homography_matrix.npy'), H)
    print("💾 矩陣已存檔為 'calib/homography_matrix.npy'")
else:
    print("❌ 矩陣計算失敗，請檢查點位輸入格式是否正確。")

# --- 測試解碼功能 ---
def pixel_to_robot(u, v, H_matrix):
    point = np.array([u, v, 1.0]).reshape(3, 1)
    transformed = np.dot(H_matrix, point)
    x = transformed[0, 0] / transformed[2, 0]
    y = transformed[1, 0] / transformed[2, 0]
    return round(x, 1), round(y, 1)

if H is not None:
    print("\n💡 測試解碼功能：")
    print(f"如果 YOLO 看到積木在 {pts_pixel[0]}，計算出的手臂座標為: {pixel_to_robot(pts_pixel[0][0], pts_pixel[0][1], H)} mm")
    print(f"實際手臂量測的座標為: [{pts_robot[0][0]}, {pts_robot[0][1]}] mm")