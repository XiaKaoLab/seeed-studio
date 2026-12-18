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
