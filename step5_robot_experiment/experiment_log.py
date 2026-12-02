import cv2
import numpy as np
import os
import sys
import time
import copy
import csv
from datetime import datetime
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
from wlkata_mirobot import WlkataMirobot

# ==========================================================
# 實機夾取實驗紀錄程式 (無介面版)
# 在對話框按 Enter 開始一輪：
#   ① 夾取前：取 30 幀 YOLO 平均，印出各方塊 X / Y / 角度
#   ② 依 紅 → 藍 → 綠 夾取、轉正、放置，印出手臂座標與耗時
#   ③ 夾取後：再取 30 幀平均，印出放置後的 X / Y / 角度與誤差
#   ④ 總結：推論時間與 FPS、整輪耗時、參數量、GFLOPs，並存成 CSV
# ==========================================================

# ==========================================
# 1. 參數設定
# ==========================================
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo 根目錄
calib_file = os.path.join(REPO_ROOT, 'calib', 'camera_calib_data.npz')
homo_file = os.path.join(REPO_ROOT, 'calib', 'homography_matrix.npy')
model_path = os.path.join(REPO_ROOT, 'models', 'KD_s_dis2.0_seed0.pt')
COM_PORT = 'COM3'           # 手臂序列埠，依電腦修改
DEVICE = 'cuda:0'           # 只用 NVIDIA GPU 推論
LOG_DIR = 'experiment_logs' # CSV 與標註圖存放資料夾

# 放料點 (手臂座標 mm)，排列順序即夾取順序
SLOTS = {
    'red':   (233.1, -64.7),   # 點位 1
    'blue':  (183.0, -63.6),   # 點位 2
    'green': (131.9, -63.0),   # 點位 3
}
ORDER = list(SLOTS.keys())

SORT_ZONE_Y = -45.0     # 手臂 Y < 此值視為放料區
SAFE_Z = 60.0           # 門型軌跡安全高度
CONF_TH = 0.6           # YOLO 信心門檻
N_FRAMES = 30           # 每次量測取幾幀平均
WARMUP = 10             # 暖機推論次數 (不列入統計)

# 角度轉正設定 (已實測)
ENABLE_ROTATE = True
ANGLE_SIGN = -1
ANGLE_OFFSET = 0.0

# 動作等待時間 (秒)
T_TRAVEL = 2.5
T_UPDOWN = 0.8
T_PUMP = 0.3
T_ZERO = 2.5

COLOR_MAP = {'red': (0, 0, 255), 'green': (0, 255, 0), 'blue': (255, 0, 0)}

# ==========================================
# 2. 檢查 GPU、載入相機參數與模型
# ==========================================
if not torch.cuda.is_available():
    print("❌ 找不到可用的 NVIDIA GPU (torch.cuda.is_available() = False)")
    print("   請確認已安裝 CUDA 版的 PyTorch，程式結束。")
    sys.exit()
GPU_NAME = torch.cuda.get_device_name(0)
print(f"✅ 使用 GPU：{GPU_NAME}")

if not os.path.exists(calib_file) or not os.path.exists(homo_file):
    print("❌ 錯誤：找不到相機校正檔 (.npz) 或 單應性矩陣檔 (.npy)！")
    sys.exit()
if not os.path.exists(model_path):
    print(f"❌ 錯誤：找不到 YOLO 模型 ({model_path})！")
    sys.exit()

calib_data = np.load(calib_file)
cam_K, cam_D = calib_data['K'], calib_data['D']
H_matrix = np.load(homo_file)

print("🧠 載入 YOLO 模型中...")
model = YOLO(model_path, task='obb')
labels = model.names
MODEL_NAME = os.path.splitext(os.path.basename(model_path))[0]
_fused = copy.deepcopy(model.model).fuse()
MODEL_PARAMS = sum(p.numel() for p in _fused.parameters()) / 1e6
MODEL_GFLOPS = get_flops(_fused, 640)
del _fused
print(f"✅ 模型 {MODEL_NAME}：參數量 {MODEL_PARAMS:.2f} M，運算量 {MODEL_GFLOPS:.1f} GFLOPs")
os.makedirs(LOG_DIR, exist_ok=True)

# ==========================================
# 3. 工具函式
# ==========================================
def pixel_to_robot(u, v):
    p = np.dot(H_matrix, np.array([u, v, 1.0]))
    return p[0] / p[2], p[1] / p[2]

def dynamic_z(x):
    """依 X 座標補償手臂下垂，限制在 24~45 mm"""
    return float(np.clip(round(-0.116 * x + 52.85, 2), 24.0, 45.0))

def normalize_angle(deg):
    """正方形每 90° 對稱，換算到 -45° ~ +45°"""
    return (deg + 45.0) % 90.0 - 45.0

def angle_mean_std(angles):
    """方塊角度以 90° 為週期，用 4θ 的圓形平均，避免 ±45° 附近跳號"""
    a = np.radians(np.array(angles) * 4)
    mean = np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) / 4
    diff = [normalize_angle(x - mean) for x in angles]
    return mean, float(np.std(diff, ddof=1)) if len(angles) > 1 else 0.0

def grab_view():
    ret, frame = cap.read()
    if not ret:
        return None
    return cv2.undistort(cv2.flip(frame, 1), cam_K, cam_D, None, cam_K)

def detect(img):
    """回傳 {顏色: 最高信心的偵測}，以及這一幀的耗時 (ms)：前處理 / 推論 / 後處理"""
    r = model(img, device=DEVICE, verbose=False)[0]
    found = {}
    if r.obb is not None:
        for box in r.obb:
            conf = float(box.conf[0])
            if conf < CONF_TH:
                continue
            cls = labels[int(box.cls[0].item())].lower()
            if cls in found and found[cls]['conf'] >= conf:
                continue
            cx, cy, w, h, rot = box.xywhr[0].tolist()
            found[cls] = {'conf': conf, 'cx': cx, 'cy': cy, 'w': w, 'h': h,
                          'ang': normalize_angle(np.degrees(rot))}
    return found, r.speed

def measure(tag):
    """連續 N 幀偵測，回傳各顏色的平均值與標準差，並存一張標註圖"""
    for _ in range(5):
        cap.grab()                      # 丟掉緩衝區的舊畫面
    samples = {c: [] for c in ORDER}
    timing, last_img = [], None
    t_loop = time.perf_counter()
    for _ in range(N_FRAMES):
        t0 = time.perf_counter()
        img = grab_view()
        if img is None:
            continue
        found, sp = detect(img)
        timing.append({'pre': sp['preprocess'], 'inf': sp['inference'], 'post': sp['postprocess'],
                       'e2e': (time.perf_counter() - t0) * 1000})
        last_img = img
        for c, d in found.items():
            if c in samples:
                samples[c].append(d)

    stats = {}
    for c, lst in samples.items():
        if not lst:
            continue
        u = np.array([d['cx'] for d in lst]); v = np.array([d['cy'] for d in lst])
        xy = np.array([pixel_to_robot(a, b) for a, b in zip(u, v)])
        ang_m, ang_s = angle_mean_std([d['ang'] for d in lst])
        sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        stats[c] = {'u': u.mean(), 'v': v.mean(),
                    'x': xy[:, 0].mean(), 'y': xy[:, 1].mean(),
                    'x_sd': sd(xy[:, 0]), 'y_sd': sd(xy[:, 1]),
                    'ang': ang_m, 'ang_sd': ang_s,
                    'conf': float(np.mean([d['conf'] for d in lst])),
                    'rate': len(lst) / N_FRAMES,
                    'w': float(np.mean([d['w'] for d in lst])),
                    'h': float(np.mean([d['h'] for d in lst]))}

    if last_img is not None:            # 標註圖：畫出平均後的框與數值
        for c, s in stats.items():
            pts = cv2.boxPoints(((s['u'], s['v']), (s['w'], s['h']), s['ang'])).astype(int)
            cv2.polylines(last_img, [pts], True, COLOR_MAP.get(c, (255, 255, 255)), 2)
            cv2.putText(last_img, f"{c} ({s['x']:.1f},{s['y']:.1f}) {s['ang']:+.1f}deg",
                        (int(s['u']) - 60, int(s['v']) - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        COLOR_MAP.get(c, (255, 255, 255)), 1)
        cv2.imwrite(os.path.join(LOG_DIR, f"{run_id}_{tag}.jpg"), last_img)
    loop_s = time.perf_counter() - t_loop
    return stats, {'frames': timing, 'loop_s': loop_s}

def print_stats(title, stats):
    print(f"\n📏 {title}（{N_FRAMES} 幀平均 ± 標準差）")
    print(f"{'顏色':<6}{'像素 (u, v)':<20}{'手臂 X (mm)':<18}{'手臂 Y (mm)':<18}{'角度 (°)':<16}{'信心':<7}{'偵測率'}")
    for c in ORDER:
        if c not in stats:
            print(f"{c:<6}未偵測到")
            continue
        s = stats[c]
        print(f"{c:<6}({s['u']:6.1f}, {s['v']:6.1f})    "
              f"{s['x']:7.2f} ± {s['x_sd']:4.2f}    {s['y']:7.2f} ± {s['y_sd']:4.2f}    "
              f"{s['ang']:+6.2f} ± {s['ang_sd']:4.2f}  {s['conf']:.2f}   {s['rate']*100:.0f}%")

# ==========================================
# 4. 手臂動作
# ==========================================
def move(x, y, z, c=0.0, wait=T_UPDOWN):
    arm.p2p_interpolation(x, y, z, 0, 0, c, speed=2000)
    time.sleep(wait)

def pick_and_place(color, s):
    """依夾取前量測的平均值夾取，回傳下達的座標與耗時"""
    x, y = round(s['x'], 1), round(s['y'], 1)
    sx, sy = SLOTS[color]
    rot = round(ANGLE_SIGN * s['ang'] + ANGLE_OFFSET, 1) if ENABLE_ROTATE else 0.0
    pick_z, place_z = dynamic_z(x), round(dynamic_z(sx) + 1.0, 2)
    t0 = time.time()

    print(f"\n🚀 夾取【{color}】")
    print(f"   夾取點  X={x:7.1f}  Y={y:7.1f}  Z={pick_z:5.1f}  (安全高度 Z={SAFE_Z})")
    move(x, y, SAFE_Z, wait=T_TRAVEL)
    move(x, y, pick_z)
    arm.pump_on(is_suction=True)
    time.sleep(T_PUMP)
    move(x, y, SAFE_Z)

    print(f"   放置點  X={sx:7.1f}  Y={sy:7.1f}  Z={place_z:5.1f}  轉角 c={rot:+.1f}°")
    move(sx, sy, SAFE_Z, rot, wait=T_TRAVEL)
    move(sx, sy, place_z, rot)
    arm.pump_off()
    time.sleep(T_PUMP)
    move(sx, sy, SAFE_Z, rot)

    arm.go_to_zero()
    time.sleep(T_ZERO)
    dt = time.time() - t0
    print(f"   ⏱️ 單顆耗時 {dt:.1f} s")
    return {'pick_x': x, 'pick_y': y, 'pick_z': pick_z, 'rot_cmd': rot,
            'place_x': sx, 'place_y': sy, 'place_z': place_z, 'cycle_s': round(dt, 2)}

# ==========================================
# 5. 初始化：手臂、相機、暖機
# ==========================================
print(f"\n🔌 嘗試連線手臂 ({COM_PORT})...")
arm = WlkataMirobot(portname=COM_PORT)
print("🔄 開始初始歸零 (home_6axis)...")
arm.home_6axis()
arm.set_speed(2000)
time.sleep(2)   # 原 5 秒
arm.go_to_zero()
time.sleep(2)   # 原 3 秒

cap = cv2.VideoCapture(1)   # 外接 USB 鏡頭 (0 = 筆電內建鏡頭)
print(f"🔥 GPU 暖機推論 {WARMUP} 次 (不列入統計)...")
for _ in range(WARMUP):
    img = grab_view()
    if img is not None:
        detect(img)
print("🤖 準備就緒！")

# ==========================================
# 6. 主流程：按 Enter 跑一輪
# ==========================================
SUMMARY_CSV = os.path.join(LOG_DIR, 'summary.csv')
BLOCK_CSV = os.path.join(LOG_DIR, 'blocks.csv')

while True:
    cmd = input("\n⏎ 按 Enter 開始一輪 (輸入 q 離開)：").strip().lower()
    if cmd == 'q':
        break

    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{MODEL_NAME}"
    print(f"\n========== 第 {run_id} 輪 ==========")
    round_start = time.time()

    # ① 夾取前量測
    pre, tm_pre = measure('before')
    print_stats("夾取前辨識結果", pre)
    targets = [c for c in ORDER if c in pre and pre[c]['y'] > SORT_ZONE_Y]
    if not targets:
        print("⚠️ 夾取區沒有偵測到方塊，請擺好後再按 Enter。")
        continue

    # ② 夾取與放置
    cmds = {}
    for c in targets:
        cmds[c] = pick_and_place(c, pre[c])
    pick_time = sum(m['cycle_s'] for m in cmds.values())

    # ③ 夾取後量測
    post, tm_post = measure('after')
    print_stats("夾取後辨識結果", post)
    round_time = time.time() - round_start

    print(f"\n🎯 放置誤差（量測位置 − 放料點座標）")
    print(f"{'顏色':<6}{'ΔX (mm)':<10}{'ΔY (mm)':<10}{'距離 (mm)':<11}{'擺正殘差 (°)':<14}{'結果'}")
    rows = []
    for c in targets:
        sx, sy = SLOTS[c]
        q = post.get(c)
        ok = q is not None and q['y'] <= SORT_ZONE_Y
        ex = ey = dist = res = None
        if ok:
            ex, ey = q['x'] - sx, q['y'] - sy
            dist, res = float(np.hypot(ex, ey)), q['ang']
            print(f"{c:<6}{ex:+8.2f}  {ey:+8.2f}  {dist:8.2f}   {res:+8.2f}       成功")
        else:
            print(f"{c:<6}{'-':<10}{'-':<10}{'-':<11}{'-':<14}失敗 (放料區未偵測到)")
        p = pre[c]
        rows.append({'run_id': run_id, 'model': MODEL_NAME, 'color': c,
                     'pre_u': round(p['u'], 2), 'pre_v': round(p['v'], 2),
                     'pre_x': round(p['x'], 2), 'pre_x_sd': round(p['x_sd'], 3),
                     'pre_y': round(p['y'], 2), 'pre_y_sd': round(p['y_sd'], 3),
                     'pre_ang': round(p['ang'], 2), 'pre_ang_sd': round(p['ang_sd'], 3),
                     'pre_conf': round(p['conf'], 3), 'pre_rate': round(p['rate'], 2),
                     **cmds[c],
                     'post_x': round(q['x'], 2) if ok else '', 'post_y': round(q['y'], 2) if ok else '',
                     'post_ang': round(q['ang'], 2) if ok else '',
                     'post_ang_sd': round(q['ang_sd'], 3) if ok else '',
                     'err_x': round(ex, 2) if ok else '', 'err_y': round(ey, 2) if ok else '',
                     'err_dist': round(dist, 2) if ok else '', 'ang_residual': round(res, 2) if ok else '',
                     'success': int(ok)})

    # ④ 總結
    frames = tm_pre['frames'] + tm_post['frames']
    ms_sd = lambda k: (float(np.mean([f[k] for f in frames])), float(np.std([f[k] for f in frames], ddof=1)))
    infer_m, infer_s = ms_sd('inf')                       # 僅模型推論
    full = [f['pre'] + f['inf'] + f['post'] for f in frames]
    full_m, full_s = float(np.mean(full)), float(np.std(full, ddof=1))   # 前處理 + 推論 + 後處理
    pre_m, _ = ms_sd('pre'); post_m, _ = ms_sd('post')
    e2e_m, e2e_s = ms_sd('e2e')                           # 讀取影像 → 去畸變 → YOLO 結果
    real_fps = len(frames) / (tm_pre['loop_s'] + tm_post['loop_s'])
    n_ok = sum(r['success'] for r in rows)
    print(f"\n📊 本輪總結")
    print(f"   模型        ：{MODEL_NAME}")
    print(f"   參數量      ：{MODEL_PARAMS:.2f} M")
    print(f"   運算量      ：{MODEL_GFLOPS:.1f} GFLOPs")
    print(f"   推論裝置    ：{GPU_NAME}")
    print(f"   ── 速度（{len(frames)} 幀，平均 ± 標準差）──")
    print(f"   推論時間 (僅模型)        ：{infer_m:6.2f} ± {infer_s:5.2f} ms/幀 → 推論 FPS {1000/infer_m:6.1f}")
    print(f"   完整處理 (前+推論+後處理)：{full_m:6.2f} ± {full_s:5.2f} ms/幀 → 處理 FPS {1000/full_m:6.1f}")
    print(f"      └ 前處理 {pre_m:.2f} ms ｜ 推論 {infer_m:.2f} ms ｜ 後處理 {post_m:.2f} ms")
    print(f"   端到端 (讀圖→去畸變→結果)：{e2e_m:6.2f} ± {e2e_s:5.2f} ms/幀 → 實際 FPS {real_fps:6.1f}（受攝影機上限約 30 FPS 影響）")
    print(f"   夾取動作時間：{pick_time:.1f} s（{len(targets)} 顆，平均 {pick_time/len(targets):.1f} s/顆）")
    print(f"   整輪時間    ：{round_time:.1f} s（含前後量測）")
    print(f"   成功數      ：{n_ok}/{len(targets)}")

    new_file = not os.path.exists(BLOCK_CSV)
    with open(BLOCK_CSV, 'a', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new_file: w.writeheader()
        w.writerows(rows)

    summary = {'run_id': run_id, 'model': MODEL_NAME, 'gpu': GPU_NAME,
               'params_M': round(MODEL_PARAMS, 2), 'gflops': round(MODEL_GFLOPS, 1),
               'infer_ms_mean': round(infer_m, 2), 'infer_ms_sd': round(infer_s, 2),
               'infer_fps': round(1000 / infer_m, 1),
               'pre_ms': round(pre_m, 2), 'post_ms': round(post_m, 2),
               'full_ms_mean': round(full_m, 2), 'full_ms_sd': round(full_s, 2),
               'full_fps': round(1000 / full_m, 1),
               'e2e_ms_mean': round(e2e_m, 2), 'e2e_ms_sd': round(e2e_s, 2),
               'real_fps': round(real_fps, 1), 'n_frames': len(frames),
               'pick_time_s': round(pick_time, 1), 'round_time_s': round(round_time, 1),
               'n_blocks': len(targets), 'n_success': n_ok}
    new_file = not os.path.exists(SUMMARY_CSV)
    with open(SUMMARY_CSV, 'a', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        if new_file: w.writeheader()
        w.writerow(summary)
    print(f"💾 已存檔：{BLOCK_CSV}、{SUMMARY_CSV}、{run_id}_before/after.jpg")

# ==========================================
# 7. 程式結束：強制歸零與釋放資源
# ==========================================
cap.release()
print("\n⚠️ 程式結束程序啟動...")
arm.pump_off()
time.sleep(1)
print("🔄 執行最後一次 home_6axis()...")
arm.home_6axis()
time.sleep(8)
arm.disconnect()
print("✅ 程式已完美關閉！")
