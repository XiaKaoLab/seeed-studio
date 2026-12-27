# B601-RS Studio 安全与验证

## 代码规范

- **`official_ref/` 只读**：不修改官方参考仓库内的 URDF、STL 或 SDK 源码；二次开发仅写在 `b601_studio/` 内。
- **验证门禁**：涉及 CAN 协议、安全策略、运动学、控制环或日志黑匣子的修改，运行 `pytest b601_studio/tests -v`。

## 安全联锁（`backend/safety.py`）

- 连接或切换物理 CAN 时保持 `IDLE`，不自动使能；默认 `SAFE_DEBUG`，标定/调试经用户明确授权后可切换至 `FULL_POWER`（100% 额定力矩与 Kp），或通过 `POST /api/disable/recover` 自动重试确认 `RESET`。
- 每次使能或切换模式时对齐 `q_des = q_cmd_filtered = q_actual`、`dq_des = 0`。
- 正常任务结束失能前，必须检查机械臂是否已回到原位；若未回位，先在安全速度下缓慢回到零位/原位再执行失能（急停或故障触发时除外）。
- 单电机温度 ≥ 75°C、任一故障位或 `FAULT_REPORT (Type 21)` 触发全臂急停。
- 使能态下距离最后一次有效 CAN 回包超过 100 ms 触发全臂急停。
- `SET_ZERO_POSITION (Type 6)` 仅允许目标电机在 `RESET` 失能态执行。

## 指令限幅

软件指令上限见 [七轴回归测试](b601_studio/tests/test_command_limits.py)。额定连续输出、峰值与驱动器参数分别记录，不凭指令限幅认定驱动器限值已改变。RS-00 按[手册第 8 页](https://files.seeedstudio.com/products/RobStride/Product%20Literature/RS00/RS00User%20Manual251112.pdf#page=8)保留出厂力矩保护参数。
