import os
import time
import threading
import cv2
import numpy as np
from ultralytics import YOLO
from wlkata_mirobot import WlkataMirobot

# ==========================================================
# 樹莓派 專題展示程式：包裹 (方塊) 自動分類
#   執行後自動歸零 → 持續看夾取區
#   方塊在夾取區「靜止」STILL_TIME 秒後 → 夾取、轉正、放回對應放料點 → 回 zero point 待命
#   按 Ctrl + C 結束 → 手臂復位 (home_6axis) 後關閉
#   【記錄版】每 STATUS_EVERY 秒印出辨識速度、CPU 使用率、溫度；每顆方塊印出辨識等待與夾取耗時；結束時印總結
# ==========================================================

# ==========================================
# 1. 參數設定
# ==========================================
DESKTOP = os.path.expanduser('~/Desktop')
calib_file = os.path.join(DESKTOP, 'camera_calib_data.npz')
homo_file = os.path.join(DESKTOP, 'homography_matrix.npy')
model_pt = os.path.join(DESKTOP, 'dataset2', 'models', 'KD_s_dis2.0_seed0.pt')
model_ncnn = model_pt.replace('.pt', '_ncnn_model')   # 若有轉成 NCNN 格式，會優先使用 (樹莓派上快很多)
PORT = '/dev/ttyUSB0'       # 手臂序列埠 (Windows 的 COM3)
CAM_INDEX = 0               # USB 鏡頭編號
DEVICE = 'cpu'              # 樹莓派沒有 NVIDIA GPU

# 放料點 (手臂座標 mm)
SLOTS = {
    'red':   (233.1, -64.7),   # 點位 1
    'blue':  (183.0, -63.6),   # 點位 2
    'green': (131.9, -63.0),   # 點位 3
}
ORDER = list(SLOTS.keys())

SORT_ZONE_Y = -45.0     # 手臂 Y < 此值視為放料區 (不夾取)
SAFE_Z = 60.0           # 門型軌跡安全高度
CONF_TH = 0.6           # YOLO 信心門檻

# 靜止判斷：方塊在夾取區連續 STILL_TIME 秒內移動不超過以下範圍，才開始夾取
STILL_TIME = 2.5        # 秒
POS_TOL = 3.0           # mm
ANG_TOL = 4.0           # 度

# 角度轉正設定 (已實測)
ENABLE_ROTATE = True
ANGLE_SIGN = -1
ANGLE_OFFSET = 0.0

# 動作等待時間 (秒)
T_TRAVEL = 2.5
T_UPDOWN = 0.8
T_PUMP = 0.3
T_ZERO = 2.5

IMGSZ = 640             # 推論影像大小 (訓練時用 640；改小會變快，但準確度可能下降)
STATUS_EVERY = 5.0      # 每幾秒印一次狀態

# ==========================================
# 2. 載入相機參數與模型
# ==========================================
for f in (calib_file, homo_file):
    if not os.path.exists(f):
        raise SystemExit(f"找不到檔案：{f}")

calib_data = np.load(calib_file)
cam_K, cam_D = calib_data['K'], calib_data['D']
H_matrix = np.load(homo_file)

model_path = model_ncnn if os.path.isdir(model_ncnn) else model_pt
if not os.path.exists(model_path):
    raise SystemExit(f"找不到模型：{model_path}")
print(f"載入模型：{model_path}")
model = YOLO(model_path, task='obb')
labels = model.names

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

def angle_mean(angles):
    """方塊角度以 90° 為週期，用 4θ 的圓形平均"""
    a = np.radians(np.array(angles) * 4)
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) / 4)

class Camera:
    """背景執行緒持續讀取鏡頭，永遠只保留最新一張畫面 (避免樹莓派推論慢時讀到舊畫面)"""
    def __init__(self, index):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            raise SystemExit(f"無法開啟鏡頭 {index}")
        self.frame, self.stamp, self.running = None, 0.0, True
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame, self.stamp = frame, time.time()

    def read(self):
        """回傳 (去畸變後的畫面, 拍攝時間)"""
        with self.lock:
            frame, stamp = self.frame, self.stamp
        if frame is None:
            return None, 0.0
        return cv2.undistort(cv2.flip(frame, 1), cam_K, cam_D, None, cam_K), stamp

    def release(self):
        self.running = False
        time.sleep(0.2)
        self.cap.release()

# ---------- 效能量測 ----------
def cpu_times():
    with open('/proc/stat') as f:
        v = [float(x) for x in f.readline().split()[1:]]
    return sum(v), v[3] + v[4]                  # 總時間, 閒置時間 (idle + iowait)

def cpu_temp():
    try:
        with open('/sys/class/thermal/thermal_zone0/temp') as f:
            return int(f.read()) / 1000
    except OSError:
        return float('nan')

class Stats:
    def __init__(self):
        self.frames = []                        # 每幀 (前處理, 推論, 後處理, 整幀) ms
        self.all_frames = []
        self.t_status = time.time()
        self.cpu_prev = cpu_times()
        self.proc_prev = (time.process_time(), time.time())
        self.cpu_log, self.picks = [], []

    def add(self, sp, loop_ms):
        f = (sp['preprocess'], sp['inference'], sp['postprocess'], loop_ms)
        self.frames.append(f); self.all_frames.append(f)

    def report(self, force=False):
        now = time.time()
        if not force and now - self.t_status < STATUS_EVERY:
            return
        tot, idle = cpu_times()
        dt_tot, dt_idle = tot - self.cpu_prev[0], idle - self.cpu_prev[1]
        sys_cpu = 100 * (1 - dt_idle / dt_tot) if dt_tot > 0 else 0
        pt, wt = time.process_time(), now
        proc_cpu = 100 * (pt - self.proc_prev[0]) / max(wt - self.proc_prev[1], 1e-6)
        self.cpu_prev, self.proc_prev, self.t_status = (tot, idle), (pt, wt), now
        self.cpu_log.append(sys_cpu)
        if self.frames:
            a = np.array(self.frames)
            print(f"推論 {a[:,1].mean():6.0f} ms (前處理 {a[:,0].mean():.0f} / 後處理 {a[:,2].mean():.0f})"
                  f" | 每幀 {a[:,3].mean():6.0f} ms → {1000/a[:,3].mean():4.2f} FPS"
                  f" | CPU 全部 {sys_cpu:4.0f}% (本程式 {proc_cpu:4.0f}% / 400%) | 溫度 {cpu_temp():.0f}°C")
        self.frames = []

    def summary(self):
        print("\n========== 本次執行總結 ==========")
        if self.all_frames:
            a = np.array(self.all_frames)
            print(f"   共 {len(a)} 幀 | 推論 {a[:,1].mean():.0f} ± {a[:,1].std():.0f} ms"
                  f" | 每幀 {a[:,3].mean():.0f} ms ({1000/a[:,3].mean():.2f} FPS)")
        if self.cpu_log:
            print(f"   CPU 平均 {np.mean(self.cpu_log):.0f}% | 溫度 {cpu_temp():.0f}°C")
        if self.picks:
            print(f"   {'#':<3}{'顏色':<7}{'出現→開始夾 (s)':<17}{'靜止確認 (s)':<14}{'用了幾幀':<10}{'夾放動作 (s)'}")
            for i, p in enumerate(self.picks, 1):
                print(f"   {i:<3}{p['color']:<7}{p['wait']:<17.1f}{p['still']:<14.1f}{p['n']:<10}{p['cycle']:.1f}")
            print(f"   平均：出現→開始夾 {np.mean([p['wait'] for p in self.picks]):.1f} s，"
                  f"夾放動作 {np.mean([p['cycle'] for p in self.picks]):.1f} s")

stats = Stats()

def detect(img):
    """回傳 {顏色: (X, Y, 角度)}，每個顏色只取信心最高的一個"""
    r = model(img, device=DEVICE, imgsz=IMGSZ, verbose=False)[0]
    detect.speed = r.speed
    found, best = {}, {}
    if r.obb is not None:
        for box in r.obb:
            conf = float(box.conf[0])
            if conf < CONF_TH:
                continue
            cls = labels[int(box.cls[0].item())].lower()
            if cls not in SLOTS or best.get(cls, 0) >= conf:
                continue
            cx, cy, _, _, rot = box.xywhr[0].tolist()
            x, y = pixel_to_robot(cx, cy)
            best[cls] = conf
            found[cls] = (x, y, normalize_angle(np.degrees(rot)))
    return found

# ==========================================
# 4. 手臂動作 (與實驗程式相同)
# ==========================================
def move(x, y, z, c=0.0, wait=T_UPDOWN):
    arm.p2p_interpolation(x, y, z, 0, 0, c, speed=2000)
    time.sleep(wait)

def pick_and_place(color, x, y, ang):
    x, y = round(x, 1), round(y, 1)
    sx, sy = SLOTS[color]
    rot = round(ANGLE_SIGN * ang + ANGLE_OFFSET, 1) if ENABLE_ROTATE else 0.0
    pick_z, place_z = dynamic_z(x), round(dynamic_z(sx) + 1.0, 2)

    print(f"夾取 {color}  ({x:.1f}, {y:.1f})  角度 {ang:+.1f}°")
    move(x, y, SAFE_Z, wait=T_TRAVEL)
    move(x, y, pick_z)
    arm.pump_on(is_suction=True)
    time.sleep(T_PUMP)
    move(x, y, SAFE_Z)

    move(sx, sy, SAFE_Z, rot, wait=T_TRAVEL)
    move(sx, sy, place_z, rot)
    arm.pump_off()
    time.sleep(T_PUMP)
    move(sx, sy, SAFE_Z, rot)

    arm.go_to_zero()
    time.sleep(T_ZERO)

# ==========================================
# 5. 主程式
# ==========================================
cam = Camera(CAM_INDEX)
arm = None
try:
    print(f"連線手臂 ({PORT})...")
    arm = WlkataMirobot(portname=PORT)
    print("開機復位 (home_6axis)...")
    arm.home_6axis()
    arm.set_speed(2000)
    time.sleep(2)
    arm.go_to_zero()
    time.sleep(2)

    for _ in range(3):                          # 暖機推論
        img, _ = cam.read()
        if img is not None:
            detect(img)
    print("待命中：把方塊放到夾取區即可 (按 Ctrl + C 結束)")

    track = {}      # 顏色 -> {'t0': 開始靜止時間, 'ref': 基準位置, 'samples': [...]}
    first_seen = {} # 顏色 -> 第一次在夾取區看到的時間 (方塊移動不重設)
    last_stamp = 0.0
    stats.report(force=True)
    while True:
        img, stamp = cam.read()
        if img is None or stamp == last_stamp:
            time.sleep(0.01)
            continue
        last_stamp = stamp
        t_frame = time.perf_counter()
        found = detect(img)
        stats.add(detect.speed, (time.perf_counter() - t_frame) * 1000 + 0.0)
        stats.report()

        # 更新每個顏色的靜止狀態
        for c in ORDER:
            d = found.get(c)
            if d is None or d[1] <= SORT_ZONE_Y:            # 不在夾取區 (或已在放料區)
                track.pop(c, None)
                first_seen.pop(c, None)
                continue
            first_seen.setdefault(c, stamp)
            t = track.get(c)
            if (t is None or np.hypot(d[0] - t['ref'][0], d[1] - t['ref'][1]) > POS_TOL
                    or abs(normalize_angle(d[2] - t['ref'][2])) > ANG_TOL):
                track[c] = {'t0': stamp, 'ref': d, 'samples': [d]}   # 剛放下或還在動 → 重新計時
            else:
                t['samples'].append(d)

        # 找出已靜止足夠久的方塊，依 紅 → 藍 → 綠 夾取一顆
        ready = [c for c in ORDER if c in track
                 and stamp - track[c]['t0'] >= STILL_TIME and len(track[c]['samples']) >= 2]
        if ready:
            c = ready[0]
            s = np.array(track[c]['samples'])
            t_pick = time.time()
            wait, still = t_pick - first_seen[c], t_pick - track[c]['t0']
            print(f"{c}：出現到開始夾 {wait:.1f} s（靜止確認 {still:.1f} s，用了 {len(s)} 幀）")
            pick_and_place(c, s[:, 0].mean(), s[:, 1].mean(), angle_mean(s[:, 2]))
            cycle = time.time() - t_pick
            print(f"   夾放完成 {cycle:.1f} s")
            stats.picks.append({'color': c, 'wait': wait, 'still': still, 'n': len(s), 'cycle': cycle})
            track.clear()                              # 手臂動過，其他方塊重新確認靜止
            first_seen.clear()
            stats.frames = []

except KeyboardInterrupt:
    print("\n收到結束指令")
finally:
    cam.release()
    stats.summary()
    if arm is not None:
        print("手臂復位中...")
        for step in (arm.pump_off, arm.home_6axis):
            try:
                step()
            except BaseException:
                pass
        time.sleep(8)
        try:
            arm.disconnect()
        except BaseException:
            pass
    print("程式結束")
