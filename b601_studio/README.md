# Seeed Studio reBot Arm B601-RS · 底层控制工作台

从 CAN 2.0B 29 位扩展帧协议、RobStride 关节伺服控制、官方 URDF 运动学与解析重力补偿，到 React + Three.js 极简 3D 操控台的完整开源工程。支持 **物理仿真虚拟总线** 与 **真实 USB-CAN 硬件总线** 一键无缝切换。

## 快速启动

首次检出后，在仓库根目录准备官方模型和前端静态资源。已有官方模型的工作区可跳过前两条命令。

```powershell
git clone https://github.com/Seeed-Projects/reBot-DevArm.git official_ref/reBot-DevArm
git -C official_ref/reBot-DevArm checkout --detach 2ee1ab7526ef9ca1efc143666f9bc5298108d0e0
npm --prefix b601_studio/frontend ci
npm --prefix b601_studio/frontend run build
```

```powershell
# 1. 启动后端 + 内置 React 静态页面 (默认 http://127.0.0.1:8601)
python b601_studio/run.py

# 2. 若需前端热更新开发模式 (另开终端)
cd b601_studio/frontend
npm run dev
```

## Studio 对话和工具

右侧「对话」与「手动控制」共用当前机械臂。顶栏「仿真 / 实机」通过工作台已有的 CAN 接口切换，实机默认使用 T-2CAN 的 COM10，可在底部「总线」设置。物理连接进入 IDLE，保持 SAFE_DEBUG。一个串口只能由一个工作台进程占用。

默认模型为 JACK 上的 `TaichuAI/ZDTaichu5.1-4B`。启动前可用 `B601_TAICHU_URL` 覆盖 `http://192.168.5.213:18051/v1`。Python 需要 `httpx`，有密钥的自定义服务另需 `keyring`。建议从本机打开工作台。开发时如需另开仿真实例，运行 `python b601_studio/run.py --port 8603`。

| 对话命令 | 功能 |
| --- | --- |
| `/tools` | 查看两个工具、各技能的开放范围，选用后再发送问题或动作 |
| `/mcp` | 从本实例的 `/mcp` 读取 `tools/list`，展开参数定义 |
| `/model` | 选择模型，切换后清空旧会话 |
| `/login` | 注册 OpenAI Chat Completions 兼容服务，实际测试一次后保存，API Key 存入系统凭据库 |

- 默认「器灵」模式同时开放视觉和控臂。Harness 将本轮画面、关节角度、末端坐标和仿真抓持反馈提供给选定的模型，由模型用第一人称概述观察和动作意图。未就绪时只读。仿真中说「找到方块并夹取它」会请求夹取后保持，明确要求搬运时才继续放置。
- 输入区的脑形按钮可填写本轮引导。生成中输入补充要求并按 Enter，会在同一帧和同一目标上重新生成。已下发的动作无法通过引导撤回。工具卡按实时反馈展示阶段。普通仿真使用距离判定，接触仿真使用接触反馈。
- `tool:camera` 在发送时读取一帧。仿真使用 3D 画布，实机使用 D415 RGB。「视觉问答」另支持图片与 MP4 上传，直接调用 JACK。
- `tool:control_arm` 使用现有 EmbodiedLLMHarness，每次解析一个动作，支持待机、前探、竖直、收纳、夹爪开度、笛卡尔目标和急停。仿真还支持当前场景抓放。仅在已使能的 MIT 模式下接收动作。紧急停止请直接使用顶栏急停按钮。工具卡片的「已下发」表示控制器已接受请求，姿态、夹爪和末端移动由前端根据反馈判断是否到位。
- JACK 通过 `/api/harness/stream` 向对话区逐段返回公开的思考摘要和正文。控臂只在完整指令通过 Harness 检查后下发。停止生成无法撤销已下发的动作。自定义模型目前整条返回。
- 「仅对话」不会下发动作。对话只保留在当前页面，提交时携带最近四轮的文字摘要，最多 1500 字符。控臂时，选定的模型会收到任务和机械臂状态。切换连接后重新开始对话。

### 定时动作块

在已使能的 MIT 模式下输入 `/chunk`，或点工具目录的 `tool:action_chunk` 填入 JSON。直接发送下列 JSON 可预览计划。将 `preview` 改成 `false` 即播放一次，省略该字段也会播放。直接输入跳过模型，工具卡的调用详情会显示结构化输入和输出。

```json
{
  "preview": true,
  "start_s": 1,
  "frames": [
    {"at_s": 3, "preset": "ready"},
    {"at_s": 4, "gripper": 0.4},
    {"at_s": 5, "hold": true},
    {"at_s": 7, "preset": "home"}
  ]
}
```

时间从控制器启动本块算起，单位为秒。上例先等待 1 秒，再用 2 秒前探。每帧的 `at_s` 是相对本块起点的累计目标时间，必须递增。每块 1 至 32 帧。预设支持 `home`、`ready`、`upright`、`fold`，可覆盖夹爪开度。独立的 `joints` 数组依次给出六个弧度角和一个 0 到 1 的夹爪开度。输出 `segments` 列出每段起止时间、名称与七轴目标。播放结束只代表轨迹时间走完，到位以关节反馈为准。

本机接口 `POST /api/harness/action-chunk` 请求体包含 `backend`、`virtual` 和 `input`。前两项取自 `/api/state` 的 `bus`，最后一项为上面的 JSON 对象。返回 `args`、`output` 和 `executed`。动作块使用临时轨迹，保留手动录制的路点。

注册信息保存在当前用户的 `%LOCALAPPDATA%\B601Studio\models.json`。可选的 Pi AI 流式适配使用 Node.js 和 `@earendil-works/pi-ai`，本机验证版本为 1.9.1。默认从 npm 全局 Pi 安装查找，其他布局请设置 `B601_PI_AI_DIR` 指向 pi-ai 包目录。内置 HTTP MCP 跟随当前服务端口，独立 stdio MCP 通过 `B601_STUDIO_URL` 指定目标，默认连接 8601。

## 虚拟抓取策略的 PyO3 加速

从项目根目录运行以下命令。Windows 上先停止正在使用 DLL 的工作台服务。使用同一个 Python 3.11+ 环境构建并运行服务。

```powershell
$env:PYO3_PYTHON = (Get-Command python).Source
cargo build --release --features python --manifest-path b601_studio/rust_core/Cargo.toml --target-dir b601_studio/rust_core/target
python -m pytest b601_studio/tests -v
python b601_studio/run.py
```

打开「前沿」，点击「训练并抓取 · RFF」。通过 `GET /api/policy/status` 查看 `binding`。带 Python 特性的原生库使用 `pyo3`，普通原生库使用 `ctypes`。如需回退，停服后去掉构建命令中的 `--features python` 并重建。

虚拟抓取按每两轮完整反馈执行一次策略，目标 100 Hz。PyO3 在安全检查完成后同周期执行（`schedule=inline`），耗时计入 200 Hz 控制环。其他后端保留独立线程（`schedule=worker`）。两种方式都保留 50 ms 反馈超时保护。

| 状态字段 | 计时范围 |
|---|---|
| `inference_p50_us` | 策略调用 |
| `wake_p50_us` | 从反馈发布到策略开始处理，同周期模式下为直接调用开销 |
| `feedback_to_command_p50_us`、`feedback_to_command_p99_us` | 从反馈发布至完成七轴目标写入，含推理和限幅 |
| `feedback_to_batch_p50_us`、`feedback_to_batch_p99_us` | 从同一反馈发布至下一次调用虚拟 CAN 批量交换，含等待控制周期的时间 |

每项保留最近 500 个有效样本，重启或切换策略后清零。下批发送计时不含 CAN 传输和电机响应。发生限速时，下一批发送的是限幅后的指令。

## 控制周期剖析

在底部实验室打开「前沿 → 周期剖析」。统计窗口最多保留 1,000 个完整执行的控制步骤，切换总线后清空。打开视图后每 500 ms 请求一次 `GET /api/perf/stages`，冻结统计只暂停视图刷新，机械臂继续运行。

时间从进入 `_step_once` 到策略调度结束，包括等待控制锁，排除周期休眠、入队及外层调度。独立线程模式的策略计算另见 `/api/policy/status`。图中每根柱是分组峰值，红色表示该组至少一帧达到 1.5 ms。P99 使用最近秩，整帧分位数独立统计。选择「最慢一帧」可查看同一个步骤的 12 段耗时，各阶段各自的最大值不能相加。5 ms 计数仅统计执行耗时，调度抖动另见 `/api/state`。

## 架构分层（从底层玩通 B601-RS）

| 层级 | 核心文件 | 你能学到 / 玩到什么 |
|---|---|---|
| **L1 · CAN 2.0B 协议层** | `backend/protocol/robstride.py` | 29 位扩展帧位域 `[comm_type:5 \| extra:16 \| id:8]`、MIT 运控帧（Type 1）、状态反馈帧（Type 2）、使能/失能/设零（Type 3/4/6）、寄存器读写（Type 17/18）、故障帧（Type 21） |
| **L2 · 总线与物理仿真层** | `backend/bus/virtual_bus.py`<br>`backend/bus/hardware_bus.py` | 7 台虚拟 RobStride 电机（J1–J3 `RS-06`，J4–J7 `RS-00`），真实响应 29 位 CAN 帧、MIT 阻抗公式 $\tau = K_p(q_d-q)+K_d(\dot{q}_d-\dot{q})+\tau_{ff}$、URDF 重力负载、温升与故障注入 |
| **L3 · 运动学与动力学层** | `backend/kinematics/urdf_model.py`<br>`backend/kinematics/solver.py` | 直接解析官方 `ReBot_Arm_RS.urdf`（实测总质量 6.5503 kg）、正运动学 FK、6×6 几何雅可比与可操作度、阻尼最小二乘逆运动学 IK、解析重力补偿 $\tau_g(q)=\partial U/\partial q$、五次多项式最小加加速度轨迹 |
| **L4 · 100 Hz 实时控制环** | `backend/controller.py`<br>`backend/server.py` | MIT 关节模式 / 末端 IK 模式 / 零重力自由示教模式 / 轨迹回放模式、急停保护（Space 快捷键）、30 Hz WebSocket 遥测流 |
| **L5 · React 3D 操控台** | `frontend/src/App.jsx`<br>`frontend/src/scene.js` | 加载官方多材质 STL（阳极银 CNC + 哑光黑电机 + Seeed 绿饰件）、3D 末端靶球拖拽 IK、可折叠 CAN 底层协议实验室 |

## 切换真实 B601-RS 硬件步骤

1. 安装 `python-can`（若使用 Windows `gs_usb` 适配卡再装 `pyusb`）：
   ```powershell
   pip install python-can -i https://pypi.tuna.tsinghua.edu.cn/simple
   ```
2. 接好 48V 电源与 1 Mbps USB-CAN 适配器（确保终端电阻 120Ω 正常）。
3. 在界面底部展开 **CAN 2.0B 底层实验室 → 总线与真机切换**：
   - Linux SocketCAN：选择 `socketcan`，通道 `can0`
   - Windows PEAK PCAN：选择 `pcan`，通道 `PCAN_USBBUS1`
   - CandleLight / gs_usb：选择 `gs_usb`，通道 `0`
   - 串口转 CAN：选择 `slcan`，通道 `COM3`
   - LILYGO T-2CAN BRIDGE1：选择 `t2can`，通道 `COM10`
4. 点击 **连接所选总线**（安全机制：切换至真机后默认处于 **失能 IDLE** 状态），先点 **扫描总线 (Type 0)** 确认 ID 1–7 全部在线，确认周围清空后再点击右上角 **使能电机**。

## 单元测试

```powershell
pytest b601_studio/tests -v
```

## 可选的 MuJoCo 接触加速（Windows x64）

在 b601_studio 目录用当前 Python 环境的 MuJoCo 头文件和 DLL 构建。已验证 MuJoCo 3.15.0 与 MinGW-w64 GCC。先关闭已加载该接触 DLL 的仿真进程，再在 PowerShell 执行。

```powershell
$mj = python -c "import mujoco,pathlib;print(pathlib.Path(mujoco.__file__).parent)"
$inc = (Get-ChildItem "$mj/include" -Recurse -Filter mujoco.h | Select-Object -First 1).Directory.Parent.FullName
gcc -std=c11 -O3 -shared -I "$inc" backend/contact_kernel.c "$mj/mujoco.dll" -o backend/contact_kernel.dll
```

重启服务并开启虚拟接触场景，在 GET /api/state 查看 pbvs.contact.kernel。native 表示已启用，缺少 DLL 或版本不匹配时回退到 python。更新 MuJoCo 后重新编译。回到项目根目录执行 `python -m pytest b601_studio/tests/test_contact_scene.py -v`，确认原生对照用例通过且未跳过。
