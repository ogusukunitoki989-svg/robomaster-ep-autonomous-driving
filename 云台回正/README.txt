EP 摄像头识别、云台跟踪与单次红外触发分享包

适用系统为 Windows 64 位，必须使用 Python 3.8。SDK 自带的 .pyd 文件对应此版本。
先完整解压压缩包，再运行。请保留 sdk 文件夹及其他文件的相对位置。

一、首次安装
接收电脑若已有 Anaconda 或 Miniconda，在其终端进入本文件夹后执行
conda create -n ep_target python=3.8 -y
conda activate ep_target
python -m pip install -r requirements.txt

这些命令需要联网下载依赖。包内已带模型、RoboMaster SDK、视频解码库和网络依赖。
包内未包含完整 Python 环境及 PyTorch 安装文件。上面安装使用 CPU 也能推理。

二、离线自检
在同一个已激活 ep_target 的终端执行
.un_fruit_gimbal_ir.cmd --check
看到 Offline checks passed 后即可测试小车。

三、运行
电脑与 EP 小车连同一个 Wi-Fi 或热点，关闭其他占用小车连接的程序。
在同一个终端执行
.un_fruit_gimbal_ir.cmd --robot-ip 192.168.43.14
将上面的地址替换成当前小车 IP。
启动时云台自动回正。视频出现后点击视频窗口，按 T 开始跟踪和单次红外触发。
空格暂停，Q 或 Esc 退出。每次运行最多触发一次，重复测试需退出重开。
本程序控制云台与红外发射器，底盘没有自动循迹功能。
当前 best.pt 的类别为 tent、castle、bridge、armored vehicle、tank。

四、已有其他 Python 3.8 环境
PowerShell 中先设置解释器路径，再启动
$env:EP_PYTHON = 'D:\your_env\python.exe'
.un_fruit_gimbal_ir.cmd --check
.un_fruit_gimbal_ir.cmd --robot-ip 192.168.43.14
请将示例解释器路径换成真实路径。
启动器依次选择 EP_PYTHON、当前激活的 Conda 环境、C:\yolo\python.exe、PATH 中的 python。

五、分享版调整
SDK 改用包内 sdk 目录，启动器支持接收电脑的 Python 环境。
新增 --robot-ip 参数指定小车地址。模型及云台控制、瞄准和红外触发条件沿用原程序。
