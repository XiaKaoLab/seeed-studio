# LILYGO T-2CAN-FD 双路静默监听

面向 14 脚外置 CAN 控制器版本，不适用于经典 MCP2515。A 路采用 MCP2518FD 兼容寄存器和 40 MHz 晶振假设，DEVID 实测为零，未确认具体型号，B 路采用 ESP32-S3 TWAI。
固定 1 Mbps，只监听，不发 ACK、UUID 查询或控制指令。USB Serial/JTAG 每秒输出两路初始化状态、累计收帧数、A 路 FIFO1STA 与 B 路软件队列丢包计数。每路仅输出启动后最先收到的 16 帧。
A 路轮询可能漏帧，适用于低流量诊断。零帧无法证明电机离线。

在 ESP-IDF 6.0.2 环境下将本目录复制至新的纯英文路径，避免已有 sdkconfig 覆盖默认值，运行
`idf.py set-target esp32s3` 和 `idf.py build`。使用 16 MB Flash，DIO。
确认板型、芯片、容量、安全设置并备份原 Flash 后使用 build/flash_args 分段烧录。
不要将 48 V 接到开发板。部署按[项目规范第 3.3 节](../../../AGENTS.md)执行。电脑端工具构建和只读采样不需要断电。板卡烧录、复位前要确认机械臂有支撑，驱动能量已隔离。当前只有人工断电的接线须断开机械臂 48 V，保留 USB。已有独立硬件隔离方案时按经验证的设备维护规程执行。既有授权在原范围内有效。

[官方示例](https://github.com/Xinyuan-LilyGO/T-2Can/tree/b0ded818efa67fb55cdfb7ff12df5d52d895ebce/examples/can)


## 轮询性能

SPI2 由接收任务独占，时钟 8 MHz。每个经典 CAN 接收对象连续读取 16 字节。
定时器每 50 µs 通知接收任务，通知会合并。USB 日志通过独立任务输出。
poll_hz 是每秒接收循环次数，max_gap_us 是该窗口最大循环间隔，log_drops 是累计日志入队失败次数。
queue_drop 仅统计 B 路 ISR 入队失败。上述指标无法证明总线无丢帧。
当前只解析经典 CAN 的前 8 字节载荷，不适用于完整 CAN FD 数据采集。

## 240 MHz 与 USB 往返测量

CPU0 轮询 CAN，CPU1 的 USB Serial/JTAG 中断只响应带 CRC 的 HELLO。
保持一个未完成传输，收到回包后再发下一帧。首个请求前读完一条完整的 B601 T2CAN-FD LISTEN 状态行。
握手期间及最后一次握手后 2 秒暂停文本输出，这期间的文本样本会跳过。usb_drops 统计 USB 发送端忙或文本输出超时。
不得与其他直接写 USB FIFO 的控制台程序共用端点。此实现针对 ESP-IDF 6.0.2 的 ESP32-S3 HAL。

在 b601_studio 目录运行。Windows 需要 Python、NumPy、pySerial 和项目的 Rust HELLO 动态库。

    rustc --edition=2021 --crate-type cdylib -O firmware/dji_board_c/hello.rs -o logs/cboard/hello.dll
    python -m firmware.dji_board_c.compare_usb --t2can --port COM10 --block 1500 --output logs/t2can/compare.json

端口按实际枚举选择。每种方式交错运行 4 组，每组先排除 20 次预热。输出为单次 USB 往返纳秒序列，包含 Windows 调度与主机协议开销。该测试不会查询电机。当前 CAN 接收仅有空闲轮询验证，带载性能待测。


## USB 短帧与合包

从 b601_studio 目录运行上面的 Rust 构建命令后，执行

    python -m firmware.dji_board_c.compare_usb --t2can --batches --port COM10 --block 1500 --output logs/t2can/five.json

五种模式各交错执行 10 组，均使用顺序读写，输出每次整包 RTT。每组前 20 次预热不计入结果。
标准帧沿用 20 字节 HELLO，每次可一次写入 1、2 或 3 帧，回复长度与请求相同。
短帧每次只能完整发送一个 USB 数据包，不支持分片。8 字节请求前缀为 42 43 02 01，5 字节请求前缀为 31。
前缀后接小端 16 位序号和小端 CRC16-CCITT（初值 0xffff，覆盖前缀和序号）。
回复将前缀最后一个字节的最高位置 1，保留序号并重算 CRC。两种短帧只做链路测量，不能传输电机指令。
收到有效握手后两秒内的文本日志会被跳过。仅在上一包完全读回后发送下一包。
USB 吞吐以整包内验证通过的握手数量计算，不代表 CAN 帧率。
A_kHz 是启动时通过约 200 ms 窗口估计的 A 路控制器时钟。接收 FIFO1 深度为 16，启动时检查 FSIZE 和时钟范围。A=OK 只说明初始化检查通过，不代表外部节点有应答。

## 选配七轴只读映射

默认构建仍为 monitor.c。镜像固件使用 ESP-IDF 6.0.2，在独立构建目录使用 `idf.py -B build-mirror -DB601_MIRROR=ON build`。本地 src/mirror_ids.inc 必须包含按轴号排列的 7×8 字节 C 初始化数组，按 Type 0 回包原始字节序填写，禁止提交。换臂须重新绑定。实验板为 ESP32-S3，CPU 240 MHz，CAN A 1 Mbps。

从 b601_studio 目录执行以下命令，先确保 logs/t2can 存在，且已安装 pyserial、FastAPI 和支持 WebSocket 的 uvicorn。

```powershell
rustc --edition 2021 -O --crate-type cdylib rust_core/src/mirror.rs -o logs/t2can/mirror.dll
npm.cmd --prefix frontend run build
python -m uvicorn backend.mirror:app --host 127.0.0.1 --port 8617
```

访问 http://127.0.0.1:8617/mirror 。只连接一块 USB Serial/JTAG 开发板。点击开始后执行内部回环和 7 个 UUID 比对，临时启用 Type 24。停止时确认服务日志出现 `STOP off=1 late=0 bad=0 errors=0`。板端 450 ms 无心跳时主动请求关闭，板子断电或总线中断时无法保证该请求送达。

每个 24 字节 USB 包依次为 B6 01、序号 u32、板端接收时间 µs u32、CAN ID u32、原始数据 8 字节和 CRC16-CCITT-FALSE。除 CAN 原始数据外均小端。时间戳按 32 位回绕。页面最多 30 Hz 取最新状态，主机收包年龄不涵盖 USB 排队和显示耗时。未标定的编码器预览禁止用于控制。


## VERIFY1 失能验证版

在独立的 ESP-IDF 6.0.2 构建目录使用 `idf.py -B build-verify -DB601_VERIFY=ON build`。
沿用本地七轴身份文件。此版本替换 MIRROR1，不能同时提供 8617 镜像流。
电机断电、ESP32-S3 保持 USB 时，从 b601_studio 执行 `python -m backend.t2can_verify`。
默认仅检查内部回环、主动结束、心跳到期和绝对截止时间。DRY J6 仅运行计时状态机，
不生成 MIT 帧，也不能证明真实电机已失能或在故障时会停止。

现场确认恢复供电后可加 `--read-arm`，按顺序核对七轴身份、机械位置、控制模式参数和超时原值。
控制模式参数不是电机使能状态。USB 只接收 B601V1 前缀、一个 0–7 命令字及其反码。
0 内部回环，1 身份核对，2–4 只读参数，5 空跑，6 空跑续期，7 空跑结束。
此版本无使能、运动、设零、参数写入和主动上报接口。验证结束保持监听。

### 限定超时修复版

同时启用 CMake 选项 `-DB601_VERIFY=ON -DB601_TIMEOUT_REPAIR=ON` 时，额外支持固定的零值修复命令。
在 b601_studio 下运行 `python -m backend.t2can_verify --read-arm` 只读核验。
仅在获得授权、机械臂有支撑且现场安全时使用 `python -m backend.t2can_verify --repair-zero-300ms`。
逐轴核对身份，只把 0x7028 的零值改为 6000 计数（20 计数/ms），回读不符即停止。
不使能、不运动、不设零、不保存整组参数。断电重启后须重新只读核验。寄存器回读不验证实际停机时间。

### BIN2 七轴只读回读

在 b601_studio 下执行 `python -m backend.t2can_verify --binary`。需使用 B601_VERIFY=ON、B601_TIMEOUT_REPAIR=OFF 的 BIN2 固件。
12 字节 BRQ2 请求只允许身份、位置、模式和超时四类查询。54 字节 BRS2 响应含批次状态、请求序号、板端完成时间（µs）、批耗时（µs）、七个原始字及 CRC16-CCITT-FALSE，整数为小端。
主机拒绝序号不符、批次重叠、校验失败和不完整应答。50 ms 为诊断读取上限。此接口不提供电机使能或实时运动控制。

### J6OBS 影子控制窗口

在 b601_studio 下运行 `python -m backend.t2can_shadow stop`、`lease` 或 `deadline`，每次只执行一个窗口。
仅在现场授权后使用。此功能临时切换七轴 Type 24 遥测，要求原先没有其他主动上报会话。
每轮核验身份、模式与 300 ms 超时。板端以 5 ms 周期检查反馈，只有新 J6 样本推进模拟目标。
输出 ticks 为计算次数，frames 为七轴 Type 24 总帧数，elapsed_us 从 USB 命令接收计至退出判定，不含关闭遥测及静默检查。
reports_off 表示关闭发送成功并通过静默检查。motion_tx 是无运动构建的固定声明，不是独立总线计数。
状态 2 表示主动停止，5 表示过期（可能来自反馈或心跳），6 表示窗口截止。异常退出须检查现场，不自动重试。
此版本没有电机使能、目标发送或独立电机失能路径。

### ACK4 失能应答诊断

`python -m backend.t2can_shadow reset-ack` 仅用于已失能、有支撑且现场授权的 J6。核验身份、模式与通信超时后读取 0x700B。
短时观察七轴 RESET 反馈，关闭上报并检查静默后，发出固定 J6 Type 4 全零载荷，不清故障。只接受 J6 无故障 RESET 应答。
ack_us 从请求发送开始，不包含前置 120 ms 遥测清理。该诊断不构成运行中急停路径。peak_estimate_unm 是限幅后的模拟 PD 力矩，电机参数未写入。
J6OBS FAULT 代码 1 表示帧格式，2 表示反馈被拒，3 表示调度迟到，4 表示 CAN 错误，5 表示估算异常。遇到异常先核查原始报文，不放宽阈值。

### SPD6 速度对照

机械臂支撑、失能且无其他上报会话时，运行 `python -m backend.t2can_speed`。每次最多 40 组，采集窗口上限约 480 ms。
此诊断临时切换 J6 Type 24 上报，每次收到无故障 RESET 报文后按顺序读取 0x701B、0x7019。窗口内只采集，不运行目标生成器。
三列时间为板端发现 CAN 接收数据的相对时间（µs），并非电机内部同步采样时间。位置差分使用相邻 0x7019 读数与各自时间，首行留空。
结果保存至 logs/t2can/spd6-*.json。单帧速度与区间平均速度不能互相替代，也不能用来绕过原速度联锁。

### FILT6 板端估计与离线对照

仅在 SPD6 短时采集窗口计算。两种估计均来自 0x7019 浮点位置及其接收时间。每轮重新初始化，间隔达到 15 ms 拒绝更新。F6 记录包含序号、两路估计和调用区间 CPU 周期，CRC16 校验。测量包含可能发生的中断，不包含 CAN 或 USB 传输。
从 b601_studio 运行 `python -m backend.velocity_replay`（需 GCC），可离线读取 logs/t2can 下的原始 SPD6 文件，输出 velocity-replay.json。
静止对照剔除每轮首样本。动态对照为无噪声 100 Hz 合成输入，包含 0.08 rad/s 阶跃及 2 Hz 正弦。结果不证明实机运动精度。两路估计仅用于诊断，原始速度联锁仍然有效。

### AKF6 自适应速度诊断

在 FILT6 基础上并行计算第三路速度，A6 行增加自适应速度、位置创新平方除以创新方差（NIS）及上一样本的孤立偏差标志。
位置噪声标准差假设为 70 µrad，低速时使用较小过程噪声。NIS 超过 16 时暂用预测，下一帧同方向且 NIS 超过 9 时用两段位移重估速度，否则标记上帧为可疑。阈值是经验值，无概率保证。
离线回放区分原始、F6 与 A6 三批。challenge 使用固定种子 601，叠加 70 µrad 高斯位置噪声。异常命中只统计紧接注入帧的确认，低速响应另列。标志仅供诊断，不能判定真实故障或替代原始联锁。

### IMM2 三模型速度诊断

`python -m backend.t2can_speed` 使用 IMM2 固件。每个 I6B 短包 63 字节，含序号、时间偏移、原始测量、四套估计、静止及匀速概率、两段 CPU 周期和 CRC16。匀加速概率为剩余概率。每轮先用独立状态预热，随后新建的估计状态只接收本轮实测位置。
静止、匀速、匀加速三个模型混合均值和协方差，按位置创新似然更新权重。归一化单位为 70 µrad 与 10 ms。转移概率按约 100 Hz 采样设置，概率只表示模型相对匹配度。首样本初始化，间隔达到 15 ms 拒绝更新。运动输出及原始安全联锁不引用这些估计。
`python -m backend.velocity_replay` 按采集版本分组。旧数据使用当前 C 源码重新计算，历史固件的数值可能因调参不同。IMM2 组为本版验收。计时以 240 MHz 换算，排除每窗初始化，imm_timing 仅含 IMM，all_timing 为四套算法合计，均不含总线和 USB。
模拟阶跃 t90 为首次达到 90%，settling10 为此后一直处于真值 ±10% 的最早时刻。合成响应不可当成真实电机动作。challenge 的孤立异常标签来自 AKF6，不是 IMM 的故障识别结果。

### PHY6 位置约束和动力学对照

当前固件使用 P6B 短包。第 25–28 字节（从 0 计）记录投影速度，第 29–32 字节保留 Type 24 原始力矩和温度（大端），取代旧的 α‑β 和固定卡尔曼输出。历史 I6B 文件仍可回放。
板端在相邻两段位移的平均速度上估计局部加速度。速度幅度限制为两段平均速度绝对值较大者加上局部加速度绝对值乘半个当前周期，并受上报量程约束。估计超出 J6 模型位置范围或者时间无效时放弃窗口。这是诊断假设，不能覆盖原始安全观测。
在 b601_studio 运行 `python -m backend.physical_replay` 可离线生成 logs/t2can/phy6.csv 和 phy6.json。按每轮开始前 J1–J5 角度不变、原始角与 URDF 对齐、夹爪归一化开度 0.5、无额外负载和默认摩擦参数计算。每个窗口单独差分，使用模型关节惯性，不附加仿真转子惯量。Type 24 与位置回读时间差保存在 offset_us。失能时支撑与静摩擦未知，力矩残差不可解释为接触力。此分析不向控制器回写。

### BRIDGE1 USB-CAN 桥接与网页接管

在独立的 ESP-IDF 6.0.2 构建目录执行 `idf.py -B build-bridge -DB601_BRIDGE=ON set-target esp32s3` 和 `idf.py -B build-bridge -DB601_BRIDGE=ON build`。此版本把 A 路 MCP2518FD 配置为 1 Mbps 正常模式，在 USB Serial/JTAG 与 CAN A 之间双向转发 29 位扩展帧；不再提供诊断查询，也不使用 B 路。

固定 24 字节二进制包，最后两字节为前 22 字节的 CRC16-CCITT。TX 请求为 `A5 5A` + 序号 + CAN ID + flags + DLC + 数据；RX 上报为 `A5 5B` + 序号 + CAN ID + 毫秒时间戳 + flags + DLC + 数据；`A5 5C` 握手请求返回 `A5 5D` 与 `BRIDGE1`。启动时输出一条 `T2CAN BRIDGE1 1000000 A=OK` 文本行。

网页端「总线」页新增 `t2can` 驱动，通道填 `COM10`。切换后保持 IDLE 与 SAFE_DEBUG，点击扫描确认七轴在线后再使能。此固件不内置运动联锁，由电脑端控制器负责 50 ms 反馈超时和急停。

### PCFB7 / PCFB8 自动预检

在 `b601_studio` 目录运行。先按下方 PCFB3 步骤构建并部署包含 `Bin2.observe_window` 的 Rust 扩展。PCFB8 使用 PCFB2 的三个构建开关，保留 PCFB7 的内部回环。启动标识以 `PCFB8 J6INFO J6LP ACK6` 开头。两版都不提供电机使能和运动输出。

- `python -m backend.t2can_preflight` 自动识别唯一的 ESP32-S3，检查回环、空跑时限、七轴身份、MIT 配置和 300 ms 超时，使用 Rust 连续完成 200 次七轴位置查询和状态估计。默认不切换遥测、不发送失能、不修复参数。
- `python -m backend.t2can_verify --inspect-j6` 在 PCFB8 上额外查询 J6 力矩限值、位置、速度和[电机固件版本](https://github.com/RobStride/EDULITE_A3/blob/main/el_a3_sdk/docs/电机通信协议汇总.md)。BIN2 命令 14 的应答类型为 13，单条结果，保留版本原始字节。板端重新核验七轴 UUID 后只发固定寄存器读和 Type 26 版本查询。仅接受预期的无故障 RESET 帧和版本前缀，其他布局均报错。PCFB7 跳过不支持的查询。版本号本身无法确认 MIT 量程。
- 仅在机械臂受支撑、已失能且无其他控制源时，使用 `python -m backend.t2can_preflight --reset-tests`。该选项会临时切换 Type 24 遥测并向 J6 发送不清故障的 Type 4。先检查七轴 RESET，再测试主动停止、心跳中断和观察任务暂停，最后重新检查七轴 RESET。五个阶段复用一个串口连接，各自重查回环、身份、模式、超时和位置。失败立即中止，禁止据此启动电机。

报告保存在 `logs/t2can/preflight-*.json`。其中 `completed` 仅表示诊断流程执行完毕，`run_stop_verified` 保持为假。`j6_register_limit_nm` 为驱动器读数，`j6_debug_limit_nm` 为软件指令上限。未读到寄存器时结果为 `null`。三种停止检查均在 RESET 下进行，不能证明带载制动或无人值守保护。

单独测量时使用 `python -m backend.host_feedback --port COM10 --count 200 --transport window`，按实际设备替换端口。Rust 逐批校验并更新 18 维状态，整段结束后再交给 Python。每批只允许一条在途查询。`result_us` 从发起查询计至估计完成，不含整段返回、写盘或机械动作。需要逐帧返回 Python 时使用 `--transport rust`。两种路径均拒收间隔达到 15 ms 的反馈。操作系统调度和 USB 驱动可能延迟超时报错，不能用作独立停机回路。

### PCFB6 J6 观察任务停顿诊断

沿用 PCFB5 的失能前提。运行 `python -m backend.t2can_shadow stall-ack` 后，观察任务在第四个计算周期暂停四个系统节拍。高优先级监护任务每 500 µs 接受定时唤醒，检查 15 ms 计算时限、50 ms 心跳和 500 ms 窗口。若观察任务停顿，监护任务可接管积压遥测并发送 Type 4。验收要求 RESET 回包早于主任务恢复且遥测已关闭。last_tick_to_ack_us 为最后一次计算到确认的时间，pause_us 为同一起点到主任务恢复的时间。

仅在 J6 诊断窗口内生效。两个任务共用 MCU、调度器、SPI 和 CAN。此测试不覆盖持锁卡死、总线中断或实际运动制动。固件没有使能和运动命令入口。

### PCFB5 J6 静态停止与断心跳诊断

仅用于受支撑、已失能且没有其他控制源的机械臂。在 b601_studio 运行 `python -m backend.t2can_shadow reset-ack` 测试主动停止，或 `python -m backend.t2can_shadow lease-ack` 测试停止发送心跳。后者要求板端明确报告心跳过期，收到其他停止原因则拒收。

触发后先尝试 Type 4 失能，再关闭遥测并检查 120 ms 静默。触发起点为板端接收 STOP 或最后一次心跳后 50 ms。dispatch_us 包括调度、准备发送和检查排队遥测，ack_us 从触发 CAN 发送计到回包。旧应答、异常帧或无法区分的积压均使确认失败。trigger_to_ack_us 不含后续清理或电脑 USB 往返。

看门狗只在诊断窗口内工作，不能保护窗口外的运动。没有使能、实际转动或制动验证。

### PCFB4 J6 失能应答核验

沿用 PCFB3 构建开关。仅在七轴已失能、机械臂受支撑且无其他控制源时，从 b601_studio 运行 `python -m backend.t2can_shadow reset-ack`。该诊断短时开启七轴遥测，停止采样并关闭上报后，向 J6 发送一次不清故障的 Type 4 失能帧。固件仅在收到匹配的无故障 RESET 应答时确认。ack_us 从板端触发发送计到收到回包，不含此前的静默等待，不能用于推算制动时间。未开放运动命令。

### PCFB3 七轴位置流水查询

沿用下方 PCFB2 构建开关和超时恢复流程。新标识以 `PCFB3 TMO6000 SYNC7 BIN2` 开头。仅位置读取允许提前发送下一轴查询，其他寄存器与 UUID 仍串行核对。任何应答次序或字段异常均拒收本批。

在 rust_core 下执行 `cargo build --release --features python --lib`，将生成的 DLL 部署到项目的 `rust_core/target/release/b601_arm18.dll`。从 b601_studio 运行 `python -m backend.host_feedback --port COM10 --count 200 --transport rust`，按实际设备替换端口。仅用于已失能的只读采样。

默认 rust 一问一答。python 为同固件对照。prefetch 最多额外排队一条只读位置请求，单次延迟较长，限吞吐测试。host_hz 按电脑收到的相邻采样间隔计算，board_hz 按板端批次完成时间计算，rtt_us 包含排队。两种时钟不直接相减。

### PCFB2 电脑主控反馈桥与超时恢复

构建时同时开启 `B601_VERIFY`、`B601_PC_FEEDBACK` 和 `B601_TIMEOUT_REPAIR`。启动标识为 `PCFB2 TMO6000 SYNC7 BIN2 B601 VERIFY1 LOCKED`。不使能电机，不保存整组参数。

1. 在 b601_studio 目录用 `python -m backend.t2can_verify --binary` 核验七轴。控制模式值 0 本身不能证明失能。
2. 确认机械臂受支撑、处于失能状态且没有其他控制源后，仅在超时为零时显式运行 `python -m backend.t2can_verify --repair-zero-300ms`。只允许将零值改为 6000。每次板卡启动每轴最多尝试一次。异常停止并检查读回，不盲目重试。
3. 再次以 `--binary` 复核七轴 300 ms。电机重新供电后需重新核验。板卡仍通电且已用过修复机会时，须先按设备规程安全复位板卡，无需重新烧录。

### PCFB1 电脑主控反馈桥

构建时设置 `-DB601_VERIFY=ON -DB601_PC_FEEDBACK=ON -DB601_TIMEOUT_REPAIR=OFF`。启动标识为 `PCFB1 SYNC7 BIN2 B601 VERIFY1 LOCKED`。电脑发起 BIN2 位置查询或 SYNC7 限时观测，板端负责 CAN 收发和时间戳。此版本关闭 J6 影子控制、停止测试和测速会话入口，不开放电机使能或运动帧透传。

在 b601_studio 目录运行 `python -m backend.t2can_verify` 检查板内回环和空跑。现场失能状态确认后，可用 `python -m backend.host_feedback --port COM10 --count 40` 检查七轴反馈，端口按实际设备选择。板内回环通过仅说明内部通信正常。

### SYNC7 七轴观测

在 b601_studio 下运行 `python -m backend.t2can_sync` 执行一次现场授权的失能观测。要求支撑稳妥且没有其他上报会话。临时切换七轴 Type 24 遥测，使用板端 50 ms 续期和 400 ms 观察窗口，结束后逐轴关闭上报并检查静默。失败不自动重试。没有运动指令。诊断记录保留速度异常，不允许用插值或统计结果解除原始联锁。
板端缓存 360 个 16 字节原始记录，时间为 ESP32 轮询发现 CAN 接收数据的相对微秒数。关闭检查成功后按会话号读取 63 字节 CRC16 分页，每页最多三帧。禁止跨窗口拼接时间。遇到丢页、错误模式、故障、过温、时间倒退、角度跳变或单轴间隔达到 15 ms 则拒收。
离线运行 `python -m backend.sync_replay`，按所有 sync7-数字.json 重新校验并生成 sync7-raw.csv、sync7-aligned.csv、sync7-gmo.csv、sync7-report.json。各轴重叠区每 10 ms 线性插值，offset_us 为最近原始帧时间减网格时间，spread_us 为这七帧的最大时间差。夹爪保留电机原始弧度，不作第七个旋转关节。GMO 仅回放 J1–J6，采用默认摩擦、半开夹爪和原始角度已对齐的假设。未同步电机内部时钟，未标定外力。
