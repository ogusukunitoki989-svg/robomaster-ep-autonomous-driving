# 任务 02：基础功能实现

对应《EP小车指导》第 4 页。任务 01 已完成组网后，逐项验证电脑环境、SDK 通信、视频、底盘和云台。每次只运行一个测试；脚本默认只检查环境。

## 现有环境

本机已有 `D:\users\anaconda3\envs\robomaster` 环境，Python 3.8.8。已验证 RoboMaster SDK 0.1.1.68、OpenCV、NumPy、netifaces、netaddr、libmedia_codec 能导入。直接使用该环境的解释器，无需重新创建或更改默认 Python。

在 PowerShell 中执行：

```powershell
Set-Location -LiteralPath 'Z:\智能车\EP小车'
$epPython = 'D:\users\anaconda3\envs\robomaster\python.exe'
& $epPython .\task02\verify.py --test check
```

`check` 还会验证 BGR 转 HSV、解码器初始化并显示本机 IPv4，不连接机器人。

2026-11-25 本机实测：电脑 WLAN 为 `192.168.43.87`，EP 为 `192.168.43.14`，固件版本 `01.01.1056`。通过实际网络已连续解码 20 帧 `640×360×3`、`uint8` 图像，并完成 BGR 转 HSV。地址由热点分配，重连后可能变化，优先使用自动搜索。

## 先确认通信，再看视频

电脑与 EP 连接同一个热点或路由器，关闭其他正在占用 EP 的 SDK 程序。当前组网使用 `sta`；脚本已将其作为默认值。

```powershell
& $epPython .\task02\verify.py --test connect
& $epPython .\task02\verify.py --test camera
```

通信项应打印小车 IP 和固件版本。视频项应显示连续画面、打印首帧尺寸；默认运行 20 秒，按 Q、Esc 或关闭窗口可退出。视频通过 `read_cv2_image(strategy="newest")` 读取，后续任务 03 可沿用该入口处理图像。

本机同时存在 VPN 和 VMware 虚拟网卡，如默认连接失败，可在命令末尾加 `--local-ip 192.168.43.87`，地址应以当时 WLAN 的 IPv4 为准。一次握手超时后，使用自动搜索重试已成功；没有修改防火墙或网卡配置。

若自动搜索失败，可指定已知的小车 IP。多网卡时可同时指定电脑连接热点的 IPv4。以下地址仅为示例，必须换成实际值：

```powershell
& $epPython .\task02\verify.py --test connect --robot-ip 192.168.1.120 --local-ip 192.168.1.100
```

直接连接 EP 自身热点时使用 `--conn ap`，USB 连接使用 `--conn rndis`。多台 EP 同时在网时，用 `--sn` 选择目标，勿与 `--robot-ip` 同用。

## 摄像头、底盘、云台统一启动

新入口位于 SDK 原示例目录：`RoboMaster-SDK/examples/04_camera/06_video_chassis_gimbal.py`。组合原有 `02_chassis/03_speed.py`、`03_gimbal/02_speed.py`、`04_camera/02_video_strategy.py` 的接口，共用一个 `Robot` 对象。原 7 个示例文件全部保留。

在 VS Code 的 PowerShell 终端中，先结束其他正在运行的 SDK 程序，再执行：

```powershell
Set-Location -LiteralPath 'Z:\智能车\EP小车\RoboMaster-SDK'
python .\examples\04_camera\06_video_chassis_gimbal.py --local-ip 192.168.43.87
```

上面命令用于已激活的 `robomaster` 环境。如果新终端未激活，直接使用完整路径也可启动：

```powershell
& 'D:\users\anaconda3\envs\robomaster\python.exe' 'Z:\智能车\EP小车\RoboMaster-SDK\examples\04_camera\06_video_chassis_gimbal.py' --local-ip 192.168.43.87
```

脚本会自动加载同一 SDK 目录下的 `src` 源码，不需要额外设置 `PYTHONPATH`，并会打印实际使用的 SDK 文件路径。

点击视频窗口后，按住按键进行低速控制：

- W / S：底盘前进 / 后退。
- A / D：底盘向左 / 向右横移。
- J / L：底盘向左 / 向右旋转。
- 方向键 ↑ / ↓：云台上抬 / 下俯。
- 方向键 ← / →：云台向左 / 向右转。
- 松开运动键：对应模块停止。底盘键和云台键可以同时按。
- 空格：停止底盘和云台，松开全部运动键后才能再次操作。
- Q / Esc、关闭视频窗口或终端中 Ctrl+C：停止并退出。

启动后不自动移动，也不自动转动或回中云台。平移速度 0.1 m/s，底盘转速 15°/s，云台转速 10°/s。默认持续运行到主动退出；需要定时结束时可加 `--seconds 120`。

只有视频窗口获得焦点且有最新画面时响应运动输入。失去焦点或画面超过 0.3 秒没有更新时停止，恢复后要先松开运动键；连续 5 秒没有画面则退出。底盘和云台各有发送线程，共享同一个机器人连接，GUI 输入超过 0.3 秒未更新时目标速度归零。SDK 云台速度接口是异步发送，成功时可以返回 `None`，程序按这一源码行为处理。

停止机制依赖电脑程序和网络能正常发送指令，不能保证在断网、进程被强制结束或 SDK 网络调用阻塞时立即停机；初次测试请在空旷平地低速短按观察。该示例不调用发射器。

离线测试 `test_unified_sdk.py` 验证联合按键、松键停止、焦点变化、视频输入过期、云台异步返回值和统一退出清理；测试不连接实车、不创建 GUI。

## 视频画面和键盘控制同时运行（早期 task02 入口）

基于 SDK 的 `examples/02_chassis/03_speed.py` 和 `examples/04_camera/02_video_strategy.py`，将 `drive_speed()` 与 `read_cv2_image()` 放在同一个机器人会话中。原来的 7 个 SDK 示例保持原样。

先在当前视频窗口按 Q 退出旧预览，再运行下面这一整行。使用完整路径，因此在新 PowerShell 终端中也能运行，不要求先激活环境或切换目录：

```powershell
& 'D:\users\anaconda3\envs\robomaster\python.exe' 'Z:\智能车\EP小车\task02\verify.py' --test drive-camera --local-ip 192.168.43.87
```

在空旷平地上操作；先点击 `EP Camera + Drive` 视频窗口，让它获得键盘焦点，再按住对应按键：

- W / S：前进 / 后退，0.1 m/s。
- A / D：向左 / 向右横移，0.1 m/s。
- J / L：向左 / 向右转，15°/s。
- 松开运动键：停止；空格：停止（优先于运动键）。
- Q / Esc 或关闭视频窗口：结束，停止底盘并关闭视频和 SDK。

默认运行 120 秒，时间到后结束。只需观看、不想运动时保持所有运动键松开。窗口失去焦点时会发送零速度，画面超过 0.25 秒没有更新时也会停止；首次图像到达前不允许运动。超过 5 秒没有有效图像则报错退出。

驾驶指令约每 0.1 秒更新，使用 SDK 的 0.3 秒自动停止参数。SDK 自动停止依赖电脑进程继续运行并能向小车发送指令，不能替代断网或强制结束进程时的现场处置。当前速度与操作提示会叠加在画面上。

键盘状态使用 Windows 的 [GetAsyncKeyState](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getasynckeystate) 高位判断，窗口焦点通过 [GetForegroundWindow](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getforegroundwindow) 检查，不依赖系统键盘重复延迟。目前这一模式只支持 Windows。

## 底盘：距离、速度、差速

将小车放在平整空地，周围留出运动空间。下面三条命令分别手动执行，不会自动串联。

```powershell
# 先用较低速度，前后左右移动和正反旋转，每段 0.6 秒。
& $epPython .\task02\verify.py --test chassis-speed

# 每次平移 0.20 米，正反旋转 15 度。
& $epPython .\task02\verify.py --test chassis-distance

# 建议稳固架起底盘，观察逐轮转动、四轮同速和左右差速。
& $epPython .\task02\verify.py --test chassis-wheels
```

速度模式平移速度为 0.1 m/s、旋转速度为 15°/s。麦轮速度最高为 30 rpm。两项均设置 1 秒 SDK 自动停止，并在每段结束和程序退出时发送停止指令。

距离模式使用 SDK 允许的最低平移速度 0.5 m/s，不能靠传入 0.1 将其降为 0.1 m/s；旋转速度为 15°/s。每项任务最多等待 8 秒，并检查动作是否成功。Ctrl+C 会触发停止和 SDK 关闭；网络故障或进程被强制结束时，退出清理不能保证送达小车。

原生示例位置：`RoboMaster-SDK/examples/02_chassis/01_move.py`、`02_wheel.py`、`03_speed.py`。

## 云台：角度、速度、休眠恢复

确认这台 EP 已安装可用云台后，逐项执行：

```powershell
# 绝对角度、相对角度测试，俯仰 ±10°、偏航 ±20°。
& $epPython .\task02\verify.py --test gimbal-angle

# 俯仰和偏航分别以 ±10°/s 转动，每段 0.6 秒。
& $epPython .\task02\verify.py --test gimbal-speed

# 休眠 2 秒后恢复。
& $epPython .\task02\verify.py --test gimbal-power
```

脚本使用自由模式分别控制底盘与云台。云台速度测试从当前姿态开始，先做角度测试可使云台处于中间位置。休眠和恢复接口为异步发送，仍需现场观察是否实际休眠和恢复。

原生示例位置：`RoboMaster-SDK/examples/03_gimbal/01_move.py`、`02_speed.py`、`03_control.py`。视频示例为 `RoboMaster-SDK/examples/04_camera/02_video_strategy.py`。

## 完成标准

- [x] 环境检查通过。
- [x] SDK 能查询小车固件版本。
- [x] 连续取得 20 帧并读为 OpenCV 数组；预览窗口的显示效果仍需现场确认。
- [ ] 底盘速度、距离和麦轮差速测试符合预期，结束后停止。
- [ ] 云台角度、速度和休眠恢复测试符合预期。

环境检查、SDK 返回值通过不等于实物验收通过。运动和视频需现场核对后再勾选。脚本不包含发射器操作。

## 离线检查

下面的测试使用替身验证异常、停止和关闭逻辑，不会连接实车：

```powershell
& $epPython -X utf8 -B -m unittest discover -s .\task02 -p 'test_*.py' -v
```

参考：[DJI SDK 安装文档](https://robomaster-dev.readthedocs.io/zh-cn/latest/python_sdk/installs.html)、[DJI EP 入门指南](https://robomaster-dev.readthedocs.io/zh-cn/latest/python_sdk/beginner_ep.html)。

## task04 大弯识别离线检查

`verify_large_bend.py` 可对单张图像或循迹录像调用 task04 的识别器，输出识别画面及逐帧 CSV 摘要。CSV 会记录单边界曲线估计是否触发、路径中心及搜索方向，便于离线分析。它只做离线分析，不连接小车。需要 task04 与 task05 保持同级目录，并使用安装了 OpenCV、NumPy 的 Python 环境。

```powershell
& $epPython .\task05\verify_large_bend.py --input 'C:\path\to\bend.jpg'
& $epPython .\task05\verify_large_bend.py --input 'C:\path\to\track.avi' --output 'C:\path\to\bend_check.mp4'
```

输出图像/视频保留逐层扫描线、识别定位点和中心轨迹；单边界模式区分实测黄边采样与估算中心路径，不绘制虚构的另一侧实测边界。单边界曲线增加 13 层采样与黄色连通分量跨层关联，远近切线变化用于急角助转；路线策略能消歧时才允许从急折/岔口恢复，无法消歧时保持停车。CSV 记录双边界弯向/强度、自适应最远扫描、单边界曲线触发及有效采样层数、已消歧岔口恢复、直边恢复置信度/侧别、急弯标记和岔路标记。直行恢复候选只代表图像几何证据，需再由实时状态机确认相机前向和里程计。请用小车实际视角录制的弯道视频复核识别结果，再进行实车验证。
