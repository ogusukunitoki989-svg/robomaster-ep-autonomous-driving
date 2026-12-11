# RoboMaster EP 智能驾驶与自动打靶系统

基于 **DJI RoboMaster EP** 与 **Python 3.8 + OpenCV + YOLOv8** 的自主循迹、直角/T 字路口决策、五站黑线停车识别、高分标靶优先红外射击（5 选 3）及自动终点库泊车系统。

---

## 核心功能

- **多场景视觉循迹（`task04/`）**
  - 双黄线三控制行贝塞尔中心线拟合 + 自适应图像空间 PID（`curve_tracking.py`）
  - 大弯 / 单边可见回退：13 层逐行边界配对 + 切向前馈 + 断口修补（`lane_follow_vision.py`, `track_mask_processing.py`）
  - 连通道路拓扑分析、90° 死胡同直角停转、T 字路口直行/左转策略及回程自动识别并纯差速对齐停入终点库（`road_region.py`, `continuous_follow.py`）
- **五站黑线停车与 5 选 3 高分红外打靶（`task04/target_engage.py`）**
  - 去程自动识别 5 处横向黑线并刹停抬云台；回程自动关闭黑线检测避免误停
  - 独立后台/子进程 YOLOv8 推理（支持 CUDA GPU 加速或 CPU，权重位于 `task04/models/best.pt`），识别 5 类标靶并按权重动态决策（坦克 W=5 > 装甲车 W=4 > 桥梁 W=3 > 地堡 W=2 > 帐篷 W=1），最多 3 发红外精准锁靶射击
- **基础联调与离线验证工具（`task05/`、`云台回正/`）**
  - `task05/`：SDK 通信校验、视频键盘手动控制、数据集采集、离线大弯回放验证与单元测试
  - `云台回正/`：独立的云台快速回正工具及标靶云台跟踪+单次红外触发演示脚本

---

## 目录结构

```text
.
├── task04/                    # 核心自动循迹、路口决策、黑线停站与 5 选 3 红外打靶
│   ├── track_drive.py         # 实车主入口（视觉、控制、发送、录像多线程编排）
│   ├── continuous_follow.py   # 连续循迹、弯道、直角、黑线与终点泊车状态机
│   ├── lane_follow_vision.py  # 黄线/黑线/路口尖角/终点双车库视觉感知
│   ├── curve_tracking.py      # 滚动图像曲线 PID 及可选米制 Pure Pursuit
│   ├── target_engage.py       # YOLOv8 标靶识别、5 选 3 策略、闭环瞄准与红外发射
│   ├── yolo_worker.py         # 独立 GPU/CPU 推理工作进程
│   ├── models/best.pt         # 训练好的 5 类标靶 YOLOv8 权重
│   ├── test_*.py              # 离线回归与单元测试
│   ├── README.md              # task04 模块详细说明
│   └── RUN_TRACK.md           # 实车循迹路线策略与运行参数说明
├── task05/                    # 联调验证、键盘控制、采集与离线大弯验证脚本
├── 云台回正/                   # 独立云台回正与单靶红外触发脚本（复用 task04/models/best.pt）
├── patches/                   # 官方 RoboMaster-SDK 本地修复补丁与联合控制示例
│   ├── robomaster-sdk.patch   # 对 dji-sdk/RoboMaster-SDK 的 2 处断连/初始化修复
│   └── 06_video_chassis_gimbal.py
├── 照片/                       # 5 类赛道标靶参考图片
├── ep小车指导.pptx             # 项目指导课件
└── 实践项目一：智能驾驶与识别.pdf # 项目任务书
```

---

## 环境准备

1. **Python 环境**（Windows 64 位，推荐 Conda `Python 3.8` 以兼容 EP 视频解码库 `libmedia_codec`）：
   ```powershell
   conda create -n robomaster python=3.8 -y
   conda activate robomaster
   pip install numpy opencv-python netifaces netaddr ultralytics
   ```
2. **拉取官方 RoboMaster-SDK 并应用本地补丁**：
   ```powershell
   git clone https://github.com/dji-sdk/RoboMaster-SDK.git
   git -C RoboMaster-SDK apply ..\patches\robomaster-sdk.patch
   Copy-Item .\patches\06_video_chassis_gimbal.py .\RoboMaster-SDK\examples\04_camera\
   ```
   > 如需使用 `云台回正/` 目录下的独立打靶演示脚本，可将 `task04/models/best.pt` 复制至 `云台回正/best.pt`。

---

## 快速运行

### 1. 实车自动循迹 + 5 选 3 红外打靶（主入口）

确保电脑与 EP 小车接入同一 Wi-Fi / 热点（替换 IP 为实际地址）：

```powershell
python -X utf8 .\task04\track_drive.py --drive --robot-ip 192.168.43.14 --local-ip 192.168.43.87 --speed 0.6
```

- **窗口快捷键**：先点击视频窗口获取焦点，按 `R` 启动，`F` 预设下一分岔右转，`空格` 紧急急停，`Q` / `Esc` 安全退出。
- **仅预览不驱动**：去掉 `--drive` 参数。
- **模拟打靶（不发射真实红外）**：追加 `--dry-fire`。

### 2. 离线单元测试

```powershell
# task04 核心状态机、路口与异步跟踪测试
Push-Location .\task04
python -m unittest test_junction_approach test_junction_left_tip test_async_tracking test_live_lane_preview
Pop-Location

# task05 联调与验证模块测试
Push-Location .\task05
python -m unittest discover -p "test_*.py"
Pop-Location
```

---

## 安全提示

- 实车测试前请先不加 `--drive` 验证图传与识别正常，首次上赛道建议从低速（`--speed 0.25 ~ 0.40`）逐步提升至 `0.50 ~ 0.60`。
- 程序内置窗口失焦保护、反馈超时急停与空格一键停机；但无线断链或强行终止进程时无法保证瞬时制动，测试时请保持人工看护。
