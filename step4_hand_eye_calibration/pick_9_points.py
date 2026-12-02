import cv2
import numpy as np
import os
import sys
from ultralytics import YOLO

# ==========================================================
# 9 點像素座標擷取工具 (YOLO 偵測方塊中心 + 手動點選)
# 畫面呈現方式與 樹莓派展示程式相同：
#   - 先水平翻轉 (cv2.flip) 再去畸變 (cv2.undistort)
#   - 左側 640x480 相機畫面 + 右側 Control Panel
# 完成後，複製終端機輸出的 pts_pixel 貼到 compute_homography.py
# ==========================================================

# ==========================================
# 1. 載入相機參數與 YOLO 模型
# ==========================================
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo 根目錄
calib_file = os.path.join(REPO_ROOT, 'calib', 'camera_calib_data.npz')
model_path = os.path.join(REPO_ROOT, 'models', 'KD_s_dis2.0_seed0.pt')
output_txt = os.path.join(REPO_ROOT, 'calib', 'pts_pixel_new.txt')

if not os.path.exists(calib_file):
    print("❌ 錯誤：找不到相機校正檔 (.npz)！")
    sys.exit()
if not os.path.exists(model_path):
    print(f"❌ 錯誤：找不到 YOLO 模型 ({model_path})！")
    sys.exit()

calib_data = np.load(calib_file)
cam_K = calib_data['K']
cam_D = calib_data['D']
print("✅ 成功載入相機內參！")

print("🧠 載入 YOLO 模型中...")
model = YOLO(model_path, task='obb')
labels = model.names

COLOR_MAP = {'red': (0, 0, 255), 'green': (0, 255, 0), 'blue': (255, 0, 0)}

# compute_homography.py 中保留的機械手臂座標 (用來提示點選順序)
pts_robot = np.array([
    [233.1, -64.7],  # 點位 1
    [183.0, -63.6],  # 點位 2
    [131.9, -63.0],  # 點位 3
    [233.8, -9.9],   # 點位 4
    [183.0, -9.5],   # 點位 5
    [130.0, -5.9],   # 點位 6
    [233.5, 66.0],   # 點位 7
    [183.8, 63.9],   # 點位 8
    [131.9, 63.2]    # 點位 9
], dtype=float)
N_POINTS = len(pts_robot)

AVG_FRAMES = 15   # 點選後連續取幾幀的 YOLO 中心做平均，降低抖動
MATCH_DIST = 25   # 連續幀之間同一方塊允許的最大位移 (像素)

# ==========================================
# 2. 狀態與 UI 變數定義
# ==========================================
current_yolo_boxes = []
picked_points = []      # 已確認的像素中心 [(u, v), ...]
pending = None          # 正在平均中的點
action_triggered = None

CAM_WIDTH, CAM_HEIGHT = 640, 480
UI_WIDTH = 260
WINDOW_WIDTH = CAM_WIDTH + UI_WIDTH

BTN_UNDO  = (660, 40, 880, 90)
BTN_RESET = (660, 110, 880, 160)
BTN_SAVE  = (660, 180, 880, 230)
BTN_EXIT  = (660, 410, 880, 460)


def print_result():
    """輸出可直接貼到 compute_homography.py 的格式，並另存成 txt"""
    lines = ["pts_pixel = np.array(["]
    for i, (u, v) in enumerate(picked_points):
        comma = "," if i < len(picked_points) - 1 else " "
        lines.append(f"    [{u:.2f}, {v:.2f}]{comma}  # 點位 {i + 1}")
    lines.append("], dtype=np.float32)")
    text = "\n".join(lines)
    print("\n" + "=" * 50)
    print("📋 複製以下內容，貼到 compute_homography.py 取代原本的 pts_pixel：\n")
    print(text)
    print("=" * 50)
    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(f"💾 已另存為 {output_txt}")


def mouse_click_callback(event, x, y, flags, param):
    global pending, action_triggered

    if event == cv2.EVENT_LBUTTONDOWN:
        if x < CAM_WIDTH:
            if pending is not None:
                print("⏳ 上一個點還在平均中，請稍候...")
                return
            if len(picked_points) >= N_POINTS:
                print("✅ 9 個點已完成，請按 Save 輸出，或按 Undo 復原上一點。")
                return

            hit_target = False
            for box in current_yolo_boxes:
                if box['xmin'] <= x <= box['xmax'] and box['ymin'] <= y <= box['ymax']:
                    pending = {'samples': [(box['cx'], box['cy'])],
                               'last': (box['cx'], box['cy']),
                               'class': box['class']}
                    print(f"\n🖱️ 點位 {len(picked_points) + 1}：選取【{box['class']}】"
                          f" Pixel({box['cx']:.2f}, {box['cy']:.2f})，取 {AVG_FRAMES} 幀平均中...")
                    hit_target = True
                    break
            if not hit_target:
                print("⚠️ 請點擊畫面中有被 YOLO 框起來的積木！")

        else:
            if BTN_UNDO[0] <= x <= BTN_UNDO[2] and BTN_UNDO[1] <= y <= BTN_UNDO[3]:
                action_triggered = "UNDO"
            elif BTN_RESET[0] <= x <= BTN_RESET[2] and BTN_RESET[1] <= y <= BTN_RESET[3]:
                action_triggered = "RESET"
            elif BTN_SAVE[0] <= x <= BTN_SAVE[2] and BTN_SAVE[1] <= y <= BTN_SAVE[3]:
                action_triggered = "SAVE"
            elif BTN_EXIT[0] <= x <= BTN_EXIT[2] and BTN_EXIT[1] <= y <= BTN_EXIT[3]:
                action_triggered = "EXIT"


def draw_button(img, text, rect, is_active, base_color=(150, 150, 150)):
    x1, y1, x2, y2 = rect
    color = base_color if is_active else (80, 80, 80)
    text_color = (255, 255, 255) if is_active else (150, 150, 150)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), 2)
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    tx = x1 + (x2 - x1 - text_size[0]) // 2
    ty = y1 + (y2 - y1 + text_size[1]) // 2
    cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)


# ==========================================
# 3. 開啟相機主迴圈
# ==========================================
cap = cv2.VideoCapture(0)
cv2.namedWindow("9-Point Pixel Picker", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("9-Point Pixel Picker", mouse_click_callback)

print("\n📷 操作說明：")
print("  左鍵點方塊：取 YOLO 中心 | Undo(u)：復原 | Reset(r)：重來 | Save(s)：輸出 | Exit(q)：離開")
print("⚠️ 請依照 compute_homography.py 中 pts_robot 的順序點選 (點位 1 → 9)\n")

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)

    dashboard = np.zeros((CAM_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
    undistorted_frame = cv2.undistort(frame, cam_K, cam_D, None, cam_K)

    results = model(undistorted_frame, verbose=False)
    r = results[0]
    current_yolo_boxes.clear()

    if r.obb is not None:
        for box in r.obb:
            conf = float(box.conf[0])
            if conf < 0.6: continue

            classidx = int(box.cls[0].item())
            classname = labels[classidx]

            cx, cy, w, h, rot = box.xywhr[0].tolist()
            angle_deg = np.degrees(rot)

            pts = cv2.boxPoints(((cx, cy), (w, h), angle_deg)).astype(int)
            xmin, ymin = np.min(pts, axis=0)
            xmax, ymax = np.max(pts, axis=0)

            current_yolo_boxes.append({
                'class': classname.lower(), 'conf': conf,
                'xmin': int(xmin), 'ymin': int(ymin), 'xmax': int(xmax), 'ymax': int(ymax),
                'cx': cx, 'cy': cy
            })

            color = COLOR_MAP.get(classname.lower(), (255, 255, 255))
            cv2.polylines(undistorted_frame, [pts], True, color, 2)
            cv2.putText(undistorted_frame, f'{classname} {int(conf*100)}%', (int(xmin), int(ymin) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # --- 點選後連續幀平均 ---
    if pending is not None:
        lx, ly = pending['last']
        near = [b for b in current_yolo_boxes
                if (b['cx'] - lx) ** 2 + (b['cy'] - ly) ** 2 <= MATCH_DIST ** 2]
        if near:
            nb = min(near, key=lambda b: (b['cx'] - lx) ** 2 + (b['cy'] - ly) ** 2)
            pending['samples'].append((nb['cx'], nb['cy']))
            pending['last'] = (nb['cx'], nb['cy'])
        if len(pending['samples']) >= AVG_FRAMES:
            arr = np.array(pending['samples'])
            u, v = arr.mean(axis=0)
            su, sv = arr.std(axis=0)
            picked_points.append((round(float(u), 2), round(float(v), 2)))
            k = len(picked_points)
            print(f"✅ 點位 {k}: [{u:.2f}, {v:.2f}]  (抖動 std: {su:.2f}, {sv:.2f} px)"
                  f"  ➔ 對應 Robot(X={pts_robot[k-1][0]}, Y={pts_robot[k-1][1]})")
            pending = None
            if k == N_POINTS:
                print_result()

    # --- 已選取的點位標記 ---
    for i, (u, v) in enumerate(picked_points):
        px, py = int(round(u)), int(round(v))
        cv2.drawMarker(undistorted_frame, (px, py), (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=20, thickness=3)
        cv2.circle(undistorted_frame, (px, py), 5, (0, 255, 255), -1)
        cv2.putText(undistorted_frame, str(i + 1), (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    if pending is not None:
        lx, ly = pending['last']
        cv2.drawMarker(undistorted_frame, (int(lx), int(ly)), (0, 165, 255), markerType=cv2.MARKER_CROSS, markerSize=20, thickness=3)

    if undistorted_frame.shape[:2] != (CAM_HEIGHT, CAM_WIDTH):
        undistorted_frame = cv2.resize(undistorted_frame, (CAM_WIDTH, CAM_HEIGHT))

    dashboard[0:CAM_HEIGHT, 0:CAM_WIDTH] = undistorted_frame
    cv2.rectangle(dashboard, (CAM_WIDTH, 0), (WINDOW_WIDTH, CAM_HEIGHT), (40, 40, 40), -1)
    cv2.line(dashboard, (CAM_WIDTH, 0), (CAM_WIDTH, CAM_HEIGHT), (255, 255, 255), 2)
    cv2.putText(dashboard, "Control Panel", (680, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # --- 左上狀態列 ---
    if pending is not None:
        cv2.putText(dashboard, f"Averaging {pending['class'].upper()}... {len(pending['samples'])}/{AVG_FRAMES}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    elif len(picked_points) < N_POINTS:
        k = len(picked_points)
        cv2.putText(dashboard, f"Click Point {k + 1}/{N_POINTS} | Robot X:{pts_robot[k][0]}, Y:{pts_robot[k][1]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    else:
        cv2.putText(dashboard, "Status: 9 POINTS DONE (Press Save)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # --- 右側按鈕 ---
    can_undo = (pending is not None) or len(picked_points) > 0
    can_save = len(picked_points) > 0
    draw_button(dashboard, "Undo", BTN_UNDO, can_undo, (0, 100, 200))
    draw_button(dashboard, "Reset All", BTN_RESET, can_undo, (180, 100, 0))
    draw_button(dashboard, "Save / Print", BTN_SAVE, can_save, (0, 180, 0))
    draw_button(dashboard, "Exit Program", BTN_EXIT, True, (0, 0, 180))

    # --- 右側已選點位列表 ---
    for i in range(N_POINTS):
        ty = 255 + i * 16
        if i < len(picked_points):
            u, v = picked_points[i]
            txt, col = f"P{i + 1}: [{u:.2f}, {v:.2f}]", (0, 255, 255)
        else:
            txt, col = f"P{i + 1}: ---", (120, 120, 120)
        cv2.putText(dashboard, txt, (665, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

    cv2.imshow("9-Point Pixel Picker", dashboard)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27: action_triggered = "EXIT"
    elif key == ord('u') and can_undo: action_triggered = "UNDO"
    elif key == ord('r') and can_undo: action_triggered = "RESET"
    elif key == ord('s') and can_save: action_triggered = "SAVE"

    # ==========================================
    # 執行 UI 觸發的動作
    # ==========================================
    if action_triggered == "EXIT":
        print("\n🚪 收到退出指令...")
        break

    elif action_triggered == "UNDO":
        if pending is not None:
            pending = None
            print("↩️ 已取消正在平均的點")
        elif picked_points:
            picked_points.pop()
            print(f"↩️ 已刪除點位 {len(picked_points) + 1}")
        action_triggered = None

    elif action_triggered == "RESET":
        picked_points.clear()
        pending = None
        print("🔄 已清除全部點位")
        action_triggered = None

    elif action_triggered == "SAVE":
        if picked_points:
            print_result()
        action_triggered = None

# ==========================================
# 4. 程式結束
# ==========================================
if picked_points and len(picked_points) < N_POINTS:
    print(f"\n⚠️ 只選了 {len(picked_points)} 個點 (需要 {N_POINTS} 個)")
    print_result()

cap.release()
cv2.destroyAllWindows()
print("✅ 程式已關閉！")
