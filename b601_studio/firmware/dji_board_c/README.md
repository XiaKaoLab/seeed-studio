# RoboMaster C 板 USB CDC 发现协议 v1

bridge.c 为独立协议核心，board.c 与 board.ld 提供 STM32F407IG 的启动、时钟、USB FS 和 CAN1。仅支持握手、单轴与批量身份查询，无使能或运动命令。

## 接口

- 单一任务持有 Bridge。初始化、USB 断开、重新枚举和队列溢出时调用 bridge_reset，并清空软件收发队列。
- 对 CDC 收到的每个字节按序调用 bridge_byte。now_ms 为单调毫秒计数。NONE 无操作，TO_USB 将 out 的 20 字节复制进发送队列，TO_CAN 仅提交 ext_id 指定的 CAN1 扩展数据帧，DLC 8，数据全零。不要发送 out 作为 CAN 数据。
- 仅对 CAN1 扩展数据帧且 DLC 为 8 调用 bridge_reply。仅 TO_USB 时发送 out。任务按接收时间顺序处理，避免在中断里等待 USB 发送。
- 同时仅支持一个事务，等待窗口 40 ms。Type 0 回包无事务号，无法区分同一轴的延迟旧回包和新回包。UUID 发现不能用于使能授权。

## 线格式

固定 20 字节，多字节整数采用小端序。偏移 0–1 为 ASCII BC，2 为版本 1，3 为操作码，4–5 为序号，6 为轴号，7–9 保留全零，10–17 为数据，18–19 为前 18 字节的 CRC16-CCITT，初值 0xffff，多项式 0x1021，无反射和末异或。

HELLO 为 1，轴号 0，初始化序号。QUERY 为 2，轴号 1–7，序号逐次加一并按 16 位回绕。请求数据全零。响应操作码加 0x80，查询响应携带原始 UUID。主机号固定 0xFD，回包格式按本项目虚拟总线实现，待硬件核对。

## 离线验证

在 b601_studio 目录执行以下命令，输出仅为目标文件。主机测试需安装 GCC。

```powershell
arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -Os -Wall -Wextra -Werror -c firmware/dji_board_c/bridge.c -o bridge.o
python -m backend.bus.dji_c_bridge --help
```

在项目根目录运行 `python -m pytest b601_studio/tests/test_dji_c_bridge.py -v`。主机工具要求显式指定 --port，默认仅握手；--scan 逐轴查询，--batch 批量查询。

## 七轴批量发现

HELLO 后发送一帧 20 字节的 SCAN，操作码 4，轴号 0，序号递增，载荷清零。

- 收到 FILL_CAN 或 TX 完成通知时，由同一任务调用 bridge_fill。回调仅提交扩展数据帧，DLC 8，载荷全零。入邮箱成功返回 1，忙返回 0。一次最多提交 3 帧，忙时保留当前轴。发送错误、重新握手或断连时清理旧的 CAN 邮箱和软件队列。
- 每次回包调用 bridge_reply。即使没有 RX 也要在事务起点后 40 ms 调用 bridge_poll。两者返回 SCAN_USB 时立即复制 b->scan 的 63 字节进入 USB 发送队列，勿使用 20 字节 out。收齐即发，超时返回部分结果。
- 批量响应使用独立短格式。字节 0 为 B，1 为 0x84，2–3 为小端序号，4 为在线位图，最低位代表 ID 1。5–60 按 ID 1–7 存放 8 字节 UUID，缺轴清零，以位图为准。61–62 为前 61 字节的 CRC，算法同上。
- 握手后全轴成功时应用层流量从 7 × 40 B 降至 83 B，CAN 仍需七发七收。实际延迟待板测。

## 官方依据与候选配置

- [大疆 C 板资料入口](https://www.robomaster.com/zh-CN/products/components/general/development-board-type-c) 的用户手册说明 USB 设备端为全速 12 Mbps。原理图第 3–5 页标注 STM32F407IGH6TR、12 MHz 晶振、CAN1 PD0/PD1 和 USB PA11/PA12。上板前核对实物版本。
- [ST RM0090](https://www.st.com/resource/en/reference_manual/dm00031020-stm32f405-407-415-417-437-455-469-application-note-stmicroelectronics.pdf) 的 bxCAN 有 3 个发送邮箱。候选时钟为 HSE 12 MHz，PLLM/N/P/Q 取 12/336/2/7，AHB 168 MHz，APB1 42 MHz，USB 48 MHz。CAN 位定时候选 BRP 3，BS1 11，BS2 2，SJW 1，对应 1 Mbps、采样点 85.7%。协议核心尚未配置外设。
- [ST USB CDC 头文件](https://github.com/STMicroelectronics/stm32-mw-usb-device/blob/master/Class/CDC/Inc/usbd_cdc.h) 定义 FS 单包上限 64 字节。63 字节响应可装入一个短包，主机依然按字节流解析。

## 整板诊断镜像

在 b601_studio 目录运行。构建脚本只生成文件，不烧录。依赖 ARM GCC 14.2.1 和本机已有的 STM32CubeF4 CDC 工程，后者位于本仓库外，需保留其 Drivers、Middlewares、Inc 与 Src 目录。不会编译它的主程序、运动代码或时钟初始化，HSE_VALUE 显式覆盖为 12 MHz。启动地址为 0x08000000，不保留该地址上的引导程序。

```powershell
python firmware/dji_board_c/build.py "../../RM/RM2024-Sentry-Taurus/chassis+rudder"
```

输出位于 logs/cboard。构建验证初始栈、复位、SysTick、USB 中断向量和处理程序地址。USB 采用中断接收，主循环轮询 CAN 邮箱及 FIFO。CAN1 正常模式，关闭自动重发，三邮箱一次最多入队三帧。仅在隔离的诊断网络使用，正常模式可能对总线报文应答 ACK。发生 bus-off 时固件停机，需要复位。

仅在确认端口和固件身份后使用。下面的测试只发送 HELLO，含错 CRC、分片、50 次预热和 10000 次计时。串口读写、主机调度和协议校验都计入，未计 CAN。原始结果路径由参数指定，避免覆盖既有记录。

```powershell
python -m firmware.dji_board_c.bench_usb --port COM31 --output logs/cboard/new-run.json
```

调试符号 timing 包含批量扫描的最近周期数、峰值周期数、扫描次数、缺轴次数和错误计数。从解析批量命令后计到汇总响应生成，周期数除以 168 得到微秒。仅 HELLO 不启动批量计时。尚未验证真实电机反馈或总线负载。

## Windows Rust USB 往返测试

在 b601_studio 目录下编译。需要 64 位 Windows、Rust 1.82 以上、Windows 版 pySerial 和 NumPy。先确认端口对应本项目诊断固件，关闭其他串口程序。以下命令以 COM31 为例。

```powershell
New-Item -ItemType Directory -Force logs/cboard | Out-Null
rustc --edition 2021 -C opt-level=3 --crate-type cdylib firmware/dji_board_c/hello.rs -o logs/cboard/hello.dll
python -m firmware.dji_board_c.compare_usb --port COM31 --output logs/cboard/ab-new.json
python -m firmware.dji_board_c.bench_usb --native --port COM31 --count 30000 --output logs/cboard/native-new.json
```

compare_usb 以四种顺序轮换 Python、Rust 先写后读、预提交读取、写入与读取重叠。每段丢弃前 20 个预热样本，保存单次往返纳秒数。bench_usb 默认 Python，--native 开启重叠读写，保存微秒数。每次只允许一个 HELLO 请求，校验完整响应和序列号。Rust 从 pySerial 借用独占串口和两个事件句柄，等待读写都结束后才返回。依赖 pySerial 的 Windows 私有字段，其他平台请使用默认模式。

Rust 在 DLL 内计时，Python 在 request 调用外计时。两者均包括组包、系统 I/O 和响应校验，不计开串口和批次初始化。仅测 USB，不含 CAN 或电机处理时间。压力测试时不要与控制程序共用端口。

## DWT 分段计时

在 HELLO 测试结束且 USB 空闲后，用 arm-none-eabi-nm 从本次构建的 bridge.elf 查询 usb_cycles 地址，使用 SWD 从该地址读取 16388 字节保存为 snapshot.cycles。不要跨版本复用地址。在 b601_studio 目录运行以下命令。

```powershell
python -m firmware.dji_board_c.dwt_report snapshot.cycles
```

首个 uint32 为累计有效 HELLO 数，之后 1024 组各 4 个小端 uint32 周期差。依次记录触发 CDC 接收回调的 USB 中断入口到回调、回调到解析、解析与构造应答、构造完成到成功提交 IN 传输。分片只计最后一次回调所在中断。计数含预热，滚动窗口约占 16 KiB SRAM。按当前 168 MHz 换算，不含主机调度、此前 USB 数据包和提交后的物理发送。先汇总每行再计算总耗时分位数。

## HELLO 中断应答

空闲且无半包、无待处理查询和无待提交发送时，主循环在重新启动 OUT 前允许一次快速应答。仅完整 20 字节、保留位和载荷全零、版本与 CRC 正确的 HELLO 可在 CDC 回调中直接提交 IN。主循环提交序列号后才重新接收。其他报文走原解析器。fast_count 统计直接提交成功次数。这里的性能收益限于 HELLO，不能代替 CAN 测量。

CRC 表专用于固定格式 HELLO，四行对应低位至高位的四个序列号半字节。第 0 行包含固定头部和初始值，其余各行存相对于全零序号的 CRC 差值。修改协议时必须重新核验全部 65536 个序列号。DWT 的 dispatch 在这条路径计量回调内判断时间。
