独立用代码核查完整上下对比时序和工程：比较原片实解帧数、相对逐帧 PTS、上下对比栏及相机 Marker；用 Blender 后台查人物轨迹与速度突跳，碰撞箱/OBB 广筛后用实际 mesh BVHTree 与相机射线确认可见穿插；主动核查髋膝脚承重、跨人碰撞、桌椅与道具握点，按当前工程重建对象名与阈值，不能只看文件名或通过通知。

预览后自动脚本已按实际网格逐帧做世界轴对齐碰撞箱、BVH 三角面相交、首顶点包含候选与相机射线：`bend`（上下臂 >155° 或大小腿 >160°）、`jump`（单帧位移 >0.25 角色缩放单位）、`support`（向下未命中或距离 >0.16）、`slide`（近地脚端单帧移动 >0.035）。以上仅为候选，结合实际镜头、遮挡和支撑面二次核实（射线首命中不能单独证明穿模）。

只写 `geometry.json` 及实际证据产物：
- 顶层键：`passed`、`findings`、`evidence`、`project_sha256`、`preview_sha256`、`audit_sha256`、`resolutions`。
- `evidence` 须另附当前完整 `frames.json`（`first=0`，`last=总帧数-1`）及实际画面。
- `resolutions` 为对象，以 `index.json` 每个问题 ID 字符串为键，值为 `{"kind":...,"reason":...}`（没有候选用 `{}`）。`kind` 依实测选 `contact`、`occluded`、`false_positive`、`intentional_motion` 或 `minor_overlap`。仅当正常播放无可见影响且接触可信时才标 `minor_overlap`，每个连续区间至少附一张该区间内图证，并在顶层写 `playback_ok=true`（独立确认正常播放无实质问题）。每条 `reason` 至少 8 个字符，逐区间写明源帧、阈值、相机可见性与依据，禁止批量套话。
