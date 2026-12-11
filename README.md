# RoboMaster EP 智能驾驶与识别系统

> **实践项目一：智能驾驶与识别**（基于 **DJI RoboMaster EP** + **Python 3.8** + **OpenCV** + **YOLOv8**）  
> 实现自主视觉循迹、大弯/直角与 T 字路口决策、五站黑线停车识别、**5 选 3 高分标靶红外瞄准射击**及回程自动入库泊车。

---

## 一、项目背景与任务说明

本项目围绕智能驾驶与机器视觉技术，基于 **RoboMaster EP 装甲射击车**（麦克纳姆轮底盘 + 2 轴云台 + 红外发射器 + 720p 图传摄像头），通过 PC 端 Python SDK 二次开发完成全自主赛道运行：

1. **视觉循迹出发**：从**起点**出发，沿黄色边界赛道自主巡线，通过大弯、S 弯、90° 直角弯与 T 字分岔路口。
2. **五站停站识别与 5 选 3 红外打靶**：赛道沿线固定设有 **5 个打靶识别区**（横向黑线标记），考核前由助教将 5 类 A4 靶标随机张贴于固定靶架上。机器人到达每个识别区后需**停止移动**、识别靶标类别并实时打印在 PC 终端；全程自主择优选择 **3 个最高权重靶标**进行云台闭环瞄准与红外线照射射击。
3. **自动返程泊车**：完成全部识别与射击任务后继续循迹返程，自动识别双车库并精准停入**终点**区域（不压终点线）。

---

## 二、赛道场地示意图

赛道平铺于地面，总长度约 **20 m ~ 40 m**，赛道宽度约 **25 cm ~ 35 cm**，包含起点/终点双车库、连续弯道、直角转角、回程 T 字路口及 5 个固定打靶识别区。

| 图 1：考核一任务二维平面图 | 图 2：考核一任务三维立体图 |
| :---: | :---: |
| ![考核一任务二维图](docs/images/track_2d.png) | ![考核一任务三维图](docs/images/track_3d.png) |

---

## 三、五类标靶示例与考核评分标准

### 1. 五类靶标与权重（5 选 3 择优射击）

每张靶标由 5 环蓝色同心圆与中心图案组成，按最内环 **5 分**逐环向外递减 1 分（压最外环计 **1 分**），单项射击得分为 **`环数得分 × 靶标权重`**。系统依据剩余站点数与剩余弹药量动态择优，优先锁定高权重目标（理想组合为坦克 + 装甲车 + 桥梁，满环可得 `(5+4+3) × 5 = 60` 分）：

| 坦克 (`tank`)<br>**权重 5** | 装甲车 (`armored vehicle`)<br>**权重 4** | 桥梁 (`bridge`)<br>**权重 3** | 地堡 (`castle / bunker`)<br>**权重 2** | 帐篷 (`tent`)<br>**权重 1** |
| :---: | :---: | :---: | :---: | :---: |
| ![坦克靶标](照片/tank.png) | ![装甲车靶标](docs/images/target_sample.png) | ![桥梁靶标](照片/bridge.png) | ![地堡靶标](照片/bunk.png) | ![帐篷靶标](照片/tent.png) |

> 例：红外照射在「桥梁（权重 3）」的第 3 环（从中心算起环数得分 `5 - 3 = 2` 分），该靶得分为 `2 × 3 = 6` 分；3 次射击得分累加，上限 60 分。

### 2. 考核得分与扣分标准（满分 100 分，两轮取最高）

| 评分项目 | 评分细则 | 分值 |
| --- | --- | :---: |
| **正常启动并循迹** | 30 秒内成功启动并沿赛道自主循迹（超时未启动本轮 0 分） | **10 分** |
| **靶子内容识别** | 正确识别靶标内容并在 PC 终端打印（5 分/个，上限 15 分） | **15 分** |
| **红外线照射得分** | 从 5 个识别区中自主选择 3 个靶标射击，按 `环数分 × 权重` 累加 | **60 分** |
| **正确回到终点** | 准确回到终点区域并完全停止，不压终点线 | **15 分** |
| **脱离赛道扣分** | 跑出赛道或压线后能自主返回：`-2 分/次`（最多扣 10 分）；无法自主返回则本轮终止 | **-10 分** |

---

## 四、系统核心能力与实现架构

- **自适应视觉循迹（`task04/`）**
  - **常规双边拟合**：三条控制扫描行配对左右黄边 + 贝塞尔中心线拟合 + 角度误差 PID（`curve_tracking.py`）。
  - **大弯与单边回退**：13 层逐行边界配对 + 切向前馈 + 断口修补（`lane_follow_vision.py`, `track_mask_processing.py`）。
  - **拓扑与路口状态机**：连通道路拓扑分析（`road_region.py`），支持 90° 死胡同直角停转、T 字路口直行/左转策略及回程自动识别并纯差速对齐停入终点库（`continuous_follow.py`）。
- **五站黑线停车与 5 选 3 高分红外打靶（`task04/target_engage.py`）**
  - 去程自动检测横向黑线并刹停抬云台；回程自动关闭黑线扫描防止误停。
  - 独立后台/子进程 YOLOv8 推理（支持 CUDA GPU 加速或 CPU，权重位于 `task04/models/best.pt`），结合多帧投票与空间锚点防背景靶串扰，完成闭环瞄准与单发红外脉冲触发。
- **联调、采集与离线验证工具（`task05/`、`云台回正/`）**
  - `task05/`：SDK 通信校验、视频键盘手动控制、数据集采集、离线大弯验证脚本与单元测试。
  - `云台回正/`：独立的云台快速回正工具及标靶跟踪 + 单次红外触发演示脚本。

---

## 五、目录结构

```text
.
├── docs/images/               # 项目场地二维图、三维图与靶标示意图（提取自任务书 PDF）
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
└── 实践项目一：智能驾驶与识别.pdf # 原始考核任务书与评分表
```

---

## 六、环境准备与快速运行

### 1. 环境准备（Windows 64 位，推荐 Python 3.8）

```powershell
conda create -n robomaster python=3.8 -y
conda activate robomaster
pip install numpy opencv-python netifaces netaddr ultralytics
```

拉取官方 `RoboMaster-SDK` 并应用本仓库补丁：

```powershell
git clone https://github.com/dji-sdk/RoboMaster-SDK.git
git -C RoboMaster-SDK apply ..\patches\robomaster-sdk.patch
Copy-Item .\patches\06_video_chassis_gimbal.py .\RoboMaster-SDK\examples\04_camera\
```

> 参考文档：RoboMaster EP Python SDK 官方 API 文档 https://robomaster-dev.readthedocs.io/zh-cn/latest/python/apis.html  
> 若需单独运行 `云台回正/` 下的打靶演示脚本，请将 `task04/models/best.pt` 复制至 `云台回正/best.pt`。

### 2. 实车运行主程序（自动循迹 + 5 选 3 红外打靶）

确保 PC 与 EP 小车处于同一 Wi-Fi / 热点下（按实际地址替换 IP）：

```powershell
python -X utf8 .\task04\track_drive.py --drive --robot-ip 192.168.43.14 --local-ip 192.168.43.87 --speed 0.6
```

- **窗口快捷键**：点击视频窗口获取焦点后，按 `R` 启动，`F` 预设下一分岔右转，`空格` 紧急急停，`Q` / `Esc` 安全退出。
- **仅预览不驱动**：去掉 `--drive` 参数。
- **模拟打靶（不发实弹红外）**：追加 `--dry-fire`。

### 3. 离线单元测试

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

## 七、安全提示

- 实车测试前请先不加 `--drive` 确认图传与识别正常，首次上赛道建议从低速（`--speed 0.25 ~ 0.40`）逐步提升至 `0.50 ~ 0.60`。
- 程序内置窗口失焦保护、反馈超时急停与空格一键停机；但无线断链或强行终止进程时无法保证瞬时制动，测试时请保持人工看护。
