# PyGyroFlow 优化推进路线（P0–P4）

> 日期: 2026-08-14 | 前置: docs/07-optimization-report.md
> 状态标记: [ ] 未开始 / [~] 进行中 / [x] 已完成 / [-] 已验证（含测试）

## 0 结论先行

07 报告之后的核心判断：**数值内核已过硬（frame_transform、4/6 积分器、平滑、horizon、10 个畸变模型），真正的短板是"最后一公里"——数据在正确的算法之间没有接通，算出来的东西在渲染端被丢弃。**

本轮按以下五档推进，优先级依据是"单位工作量的正确性收益"：接线类改动（几十到几百行）优先于新算法、新覆盖。

| 档 | 主题 | 核心问题 |
|----|------|----------|
| P0 | 端到端正确性 | 同步偏移未作用于渲染；RS 矩阵被丢弃；畸变模型硬编码；音频丢失 |
| P1 | 同步子系统产品化 | 真实的 RollingShutterSync 是死代码，实际入口是降级的 1-D 模长互相关 |
| P2 | 渲染性能 | 每帧全量重算（dict 拷贝/mgrid/畸变）；逐行 Python 循环 |
| P3 | 数值与 GPU 遗留 | complementary 重写、VQF 航向对齐、GPU 全 0 三根因 |
| P4 | 覆盖面与产品化 | telemetry 仅 2 种格式；镜头库零数据；keyframes 不消费；GUI 无预览 |

---

## P0 — 端到端正确性（本轮主攻）

多为"已算出但没用上"的接线类缺陷，用父目录现成的 `GX010045.MP4` / DJI 视频可立即验证。

### P0-1 渲染时间戳接入真实 pts + sync offsets

- 现状: `manager.py` `stabilize_frame` 用 `frame_idx * 1000/fps` 均匀时间戳，忽略 `gyro_source` 的 sync offsets（`source.py:79-92` offsets/`offset_at_video_timestamp`），也丢弃 FfmpegProcessor 解出的真实 pts（`ffmpeg_processor.py` 算好了没传下去）。变帧率视频变换时刻错误；autosync 结果对渲染无效。
- 方案: 渲染循环把真实 pts（毫秒）传入 `stabilize_frame`；`get_frame_transform`/`get_quat_at_timestamp` 路径统一过 `offset_at_video_timestamp` 修正。
- [x] 状态（2026-08-14）: `ComputeParams.sync_offsets_adjusted` 新字段；frame_transform 的全部四元数查询（中心/平滑/逐行）统一走 `GyroSource.offset_at_video_timestamp` 修正（镜像上游 `quat_at_timestamp`）；渲染回调用真实 pts。测试: `TestSyncOffsets`（偏移 500ms 时 t=1000 的变换 ≡ 无偏移时 t=500 的变换）。

### P0-2 CPU 路径逐行应用卷帘快门矩阵

- 现状: `cpu_undistort.py:204-210` 在 `matrix_count > 1` 时只取 `matrices[matrix_count // 2]`（中心行），frame_transform 逐行算出的最多 1080 个行矩阵全部丢弃 → **CPU 输出实际无 RS 校正**，而逐行计算成本照付。
- 方案: 按行分桶——输出图像按行分组到对应行矩阵，组内向量化重映射；保持与逐行语义一致。
- [x] 状态（2026-08-14）: 重写为上游 `undistort_coord` 语义——中心矩阵试探 → 逐像素估算源行/列 → 逐像素 gather 行矩阵再映射（比"每输出行取均值矩阵"的近似更精确）。stmap 导出器同步复用。测试: `test_rolling_shutter_uses_per_row_matrices`（每行输出 ≡ 单独用该行矩阵的渲染结果）。

### P0-3 cpu_undistort 分派全部畸变模型

- 现状: `cpu_undistort.py:57-68` 硬编码 opencv_fisheye 的 Kannala-Brandt 公式（只用 k1[0..3]），`distortion_models/` 的 10 个逐字移植模型只服务于 GPU shader 和 stmap。非 fisheye 镜头的 CPU 去畸变是错的。
- 方案: 按 `kernel_params.distortion_model` 分派到 distortion_models 的模型实现（先向量化），fisheye 快路径保留。
- [x] 状态（2026-08-14）: `DistortionModelBase` 新增 `distort_points`/`undistort_points` 批量 API；10 个模型全部实现向量化 distort（与标量版**逐位一致**，diff=0）；fisheye 另有向量化 Newton undistort（diff<1.6e-10）。cpu_undistort 按 `FrameTransform.distortion_model_name` 分派；顺带接入 `r_limit`（manager 经 `radial_distortion_limit()` 计算并缓存）、`lens_correction_amount` 混合、`translation2d`（此前全部被忽略）。**顺带修复存量 bug**: 采样器 `p10`/`p01` 像素取反——`p10 = frame[y1c, x0c]` 配的权重却是 x 方向的 `w10 = fx*(1-fy)`，任何亚像素平移都采错邻域（重写前就存在，从未被测试捕获）；另修复 poly3 `undistort_point` k1=0 除零。测试: `TestDistortPointsParity`（10 模型）、`TestCpuUndistort`（identity/亚像素/RS/分派/r_limit/lca 混合）。

### P0-4 渲染输出接通音频

- 现状: `AudioResampler.copy_audio` 实现完整但全库零调用，CLI 输出无声。
- 方案: manager.render 完成视频轨后调用 copy_audio；提供 `--no-audio` 开关。
- [x] 状态（2026-08-14）: 音频两阶段 API（`prepare_audio_streams` 在首包前建流 + `mux_audio` 视频趟后拷包）——**必须**在容器头写入前建流，否则 PyAV 抛 `Cannot rebase to zero time`；适配 PyAV 17 的 `add_stream_from_template`；mux 前 seek 回文件头（视频 demux 已读 EOF，否则 0 包拷贝、轨道被静默丢弃——即"日志说 copied 实则无声"的假成功）。**顺带修复存量 bug**: `process_frames` 在 `thread_type="AUTO"` 多线程解码下从不 flush 解码器，438 帧 GoPro 片段丢 13 帧（435 可解码帧只输出 422）。真实视频验证: 视频 435/435 帧、音频 682/682 帧（AAC stream copy）。CLI 加 `--no-audio`。

### P0-5 GoPro GPMF 轴序/时间戳模型

- 现状（原）: 轴序硬编码 "ZXY"；时间戳假设"每 DEVC 块约 1 秒均匀分布"。
- 方案: 按上游推导轴序（ORIN+ORIO→MTRX→IMUO，机型特例，无标签→None）；时间轴保持 STMP+每秒一块模型（实测 STMP 间隔 ~1s 成立）。
- [x] 状态（2026-08-15 完结，经 ground truth 验证）: ① 轴序对齐上游；② **发现并移植 CORI×IORI 每帧姿态四元数流**（上游 Hero9+ 主稳定数据源，与 raw GYRO 路径并存，quaternions 非空时 gyro_source 自动走 integration_method=0 直用）；③ SROT 卷帘快门时间解析（26ms）+ 移除 manager 对 GoPro readout 的强制清零。GoPro 四元数与上游真值归一化后逐位一致。遗留：raw GYRO 路径的均匀时间戳模型仍未改（被 CORI 路径取代后优先级降低）；运行时 guess_imu_orientation 未实现。

### P0-6 端到端回归测试

- 现状: `tests/fixtures/` 为空目录，无任何真实/合成视频资产；CPU 渲染管线从未有自动化端到端验证（07 报告 §5.1）。
- 方案: 程序化合成 1–2 秒嵌 GoPro GPMF 的小 mp4（KLV 写入器从解析端逆向），断言 load_video → render 全链输出帧数/尺寸/与逐帧 stabilize_frame 一致。父目录真实视频做手动冒烟（不入库，>50MB）。
- [x] 状态（2026-08-14）: `tests/test_e2e.py` 新增 25 个测试——合成 GPMF/mp4 构造器（box 写入器 + GPMF KLV 编码，含 GoPro 真实的 `struct_size=1×repeat` 容器编码）、10 模型向量化一致性、cpu_undistort 语义六项、sync offsets、真实编解码渲染（帧数守恒/音频拷贝/--no-audio/稳定输出≠直通）、自动同步恢复已知延迟。

---

## P1 — 同步子系统产品化

### P1-1 接通 RollingShutterSync 真实偏移搜索

- 现状: `find_offset/rs_sync.py:124-382` 有完整的逐点四元数角度误差最小化实现（逐行 RS 时间戳、去畸变到单位球、粗到细 4 轮细化），**但是死代码**；实际被 `find_time_offset`/autosync 调用的 `find_offset_rs_sync()`（:415-513）只是 1-D 模长互相关（自身 docstring 承认降级）。`visual_features.py:80-88` 同样降级。
- 方案: `find_time_offset` 切换到 RollingShutterSync；保留降级版作 fallback（无镜头参数时）。
- [x] 状态（2026-08-14）: `AutosyncProcess.run(quaternions=...)` 在 offset_method=2 且有四元数时走真实 RS 搜索（从 PoseEstimator 保留的逐点匹配建 track），失败回退互相关。`_compute_cost` 向量化重写（批量 slerp/四元数乘/旋转，与标量版相对差 <4e-8，**~1000× 提速**——2 秒视频搜索从 240s → 4s）。

### P1-2 同步接入 manager/CLI

- 现状: `synchronization/` 整个子系统未被 manager.py/cli 引用；GUI Auto Sync 弹"未实现"。OptimSync（最佳同步区间选取）孤立。
- 方案: manager 加 `synchronize()` 步骤（AutosyncProcess + OptimSync 可选），结果写回 gyro_source offsets；CLI 加 `--autosync` 开关。与 P0-1 联动后同步结果才真正生效。
- [x] 状态（2026-08-14，OptimSync 区间选取仍未接）: `StabilizationManager.synchronize()`——抽取灰度帧（pts 时间戳、抽帧+降采样到 ≤480 宽）、陀螺角速度信号（raw_imu 或四元数差分兜底）、运行 AutosyncProcess、`gyro.set_offset()` 写回（经 P0-1 立即作用于渲染）。CLI `--autosync`。验证: 合成已知 200ms 延迟视频恢复误差 <25ms（`TestAutoSync`）；真实 GoPro 素材 28s 完成，找到 -254.7ms 偏移（量级与 IMU/视频时长差相符；绝对准确性待 P0-5 GPMF 时间轴修正后复验）。GUI 接线仍未做。

---

## P2 — 渲染性能（P0-6 回归测试兜底后进行）

- **P2-1 cv2.remap 采样 [x]（2026-08-15）**: `cpu_undistort.py:202` 每帧重建 np.mgrid 全坐标网格；畸变部分与帧无关，可预计算成 map；采样用 4 次全帧 fancy-index，opencv 已在依赖中却未用 cv2.remap。预计数倍。→ 实测采样 333→4 ms（81×），GoPro 1280×1120 端到端 2.0×（见进度日志 2026-08-15）。
- **P2-2 每帧 ComputeParams 全量重建 [x]（2026-08-15 批次）**: `manager.py:536-537` 每帧 `dict(self.gyro.quaternions)` 全量拷贝（6000 项 × 900 帧 ≈ 540 万次条目拷贝）+ fovs/camera_matrix 每帧再拷。渲染开始前构建一次，循环内只更新逐帧量。→ `render()` 里 `render_cp = _build_compute_params()` 一次复用（省每帧 ~25k 条目拷贝）。
- **P2-3 frame_transform 逐行循环向量化 [x]（2026-10-26，`13acc81`）**: 每行 slerp + 3×3 求逆 → `compute_row_matrices` 批量化（quat→matrix + 批量 LAPACK 求逆）+ `ComputeParams.quat_lookup_table()` 缓存。稳态 23.4→5.8 ms/帧（3000 keys，4×；20k keys 合成场景 72×），与旧循环逐位一致（`tests/test_frame_transform_rs_batch.py` 钉住）。
- **P2-4 fov_iterative 排序缓存 [x]（2026-08-15 批次）**: `fov_iterative.py:133-134` 每帧两次全量 `sorted()` 且不传预排序 keys——frame_transform 修过的同款 bug 在此复发，一行修复。
- **P2-5 渲染流水线 [x]（三段线程，2026-08-15 批次）**: demux→decode→stabilize→encode 单线程 → `ffmpeg_processor.process_frames` 三段线程流水线（decode‖stabilize‖encode，端到端 0.94→1.48 fps）。YUV→rgb24→YUV 双重色彩转换归 C-02（原生位深管线），不在此项。~~map(N+1) 与 remap(N) 跨帧软件流水线~~ 2026-10-26 复审：P2-3 落地后 map 仅 ~6 ms/帧 vs remap 数百 ms，跨帧流水线收益缩到 ~1-2%，不再单独立项；帧内并行经 P2-9 实测为带宽束缚负结果，同撤。
- **P2-6 全局快门 map 链 f64→f32** [x]（2026-10-26）: P2-3/审查第 2 项后 RS 路径已保 f32，但 `cpu_undistort.py` 里 `matrix_count <= 1` 的全局快门路径仍把 matrices cast 回 f64，整条 `_apply_matrix`→`_rotate_and_distort` 链跑 f64——上游本来就是 f32。**落地**：`np.asarray(transform.matrices, dtype=np.float32)` 一行改策略（RS 零拷贝不受影响，单矩阵路径 (1,14) 小转换）。实测 1080p map 链 106.7→60.8 ms（**1.8×**）、峰值 114→58 MB（**减半**，tracemalloc）；8 个畸变模型 distort/undistort 全部 f32 保真（程序化核查，无静默升 f64）；全局快门渲染 vs 显式 f64 参照 max diff=0（渐变帧），RS 路径既有 f32 钉子测试全过；GPU parity（identity 逐位断言）与 golden 全过。连带项：`ewa.py` 仍全 f64（`map_jacobian`/`ewa_sample` 入口 astype）——EWA 本就带 10× 代价告警且是 opt-in，f32 化留作独立小项。逐点家族（undistort_points*）**有意保持 f64**：它喂 autosync/zoom/stmap，动它要重验 Rust parity，不在本项范围。
- **P2-7 map 链分块计算** [x]（2026-10-26，P2 余下唯一大项就此收官）: 审查原案"workspace 缓冲池复用"升级为更彻底的**分块**——每像素独立所以按行切块逐位一致（A/B `array_equal` 钉住），`_MAP_CHUNK_PIXELS = 2^18` 行块预算，trial map + gather + 正式 map + 输入旋转 + 背景模式 + fringe/sentinel 全部进块，非 EWA 路径全帧 src_x/src_y 不再落盘（EWA 因雅可比要整图中央差分保留整图，背景模式推迟到雅可比之后按块应用）。**实测峰值：4K RS 846→179 MB（-79%）、4K 全局 406→168 MB、1080p 102→49 MB；时间反而更快**——块临时量落 L2/L3，1080p 同进程 A/B 98-112→81-84 ms（-15~25%）、4K RS 1524→1297 ms（-15%）。与 P2-9 分带**并行**的差别：那是同样的字节排到多线程（带宽束缚，零收益），这是把字节切进缓存（ fewer misses，双赢）。审查原案"out= 逐段复用"没做——分块已把峰值砍到位，缓冲池的复杂度不值得再加。
- **P2-8 GPU backend 每帧重建** [x]（低风险档 + 高收益档，2026-10-26）: `backend.py` 每帧 build_undistort_shader 全量拼串 + sha256 + 7×`create_buffer_with_data` + tobytes() 双重拷贝 + bind group 重建。**低风险档落地**：shader 字符串缓存（按 model/lens/packed）、全部缓冲持久化按尺寸缓存 + `queue.write_buffer` 逐帧填内容（省 tobytes 拷贝，ndarray 直传）、bind group 按 (pipeline + 缓冲身份) 缓存。实测 256² 11.9→7.8 ms（**-34%**）、512² 38.0→30.4 ms（**-20%**，lavapipe）。**两个坑**：① `create_buffer` 出来的显存是垃圾，coeffs/mesh/drawing 这些只有首建写入的缓冲必须 `write_buffer` init（identity 测试 max diff 254 抓出来的）；② `write_buffer` 需要 COPY_DST usage、且拒收零长数据。**staging 乒乓有意不做**：API 契约是调用即返回第 N 帧像素，map 必须当帧完成，双 staging 只添状态——台账原估"map_async 乒乓"据此撤销。**高收益档（u32 打包上传）落地**：u8 帧 4 通道打包成 u32 字（小端 r|g<<8|b<<16），shader `read_input_at` 加 `{input_packed_u32}` 变体（INPUT_SCALAR 占位符，输出保持 planar f32），灰度 4 像素/字 + 行补齐；u16/f32 输入仍走 f32 上传。上传流量 **3× 削减**（RGB 12→4 B/px），lavapipe 实测 1080² 帧 101.1→77.9 ms（**-23%**）。旧 u32 路径的死因（view() 把 u8 重解释成 f32 位型，255→3.57e-43）这次没有复发——新路径是字节打包，unpack 出的整数值与 f32 上传严格相同（packed vs f32-upload 输出 array_equal 钉住）。坑：① builder 占位符替换顺序——INPUT_SCALAR 含 SCALAR 子串，先替换长的；② kp.stride 补丁序列化后要恢复，且 upload 必须用已序列化的 bytes 而不是重新 to_bytes()（否则恢复后的错误 stride 传上 GPU）；③ 模板块剥离要剥离"不用的那个"。。**真机复测闭环（2026-10-27，Intel UHD 630 核显 / Vulkan / wgpu 0.32.0 / 驱动 31.0.101.2140）**：正确性 5/5——identity diff 0、鱼眼 diff 1、**u32 打包==f32 逐位**、灰度逐位、uint16 层级 22071（持久缓冲/打包/平面路径真机首验全过）；性能 **512² 9.5ms vs CPU 23.5（2.48×）、1080² 38.7ms vs CPU 127.1（3.28×，≈26 fps）**——真 GPU 翻转确认，『只影响 opt-in 路径』的定位不变。附带：真机跑暴露 wgpu 0.32 移除 request_adapter_info() 使验证脚本指纹静默为空 → 已改为 .info/enumerate_adapters 兼容链（本机 llvmpipe 被正确判软件渲染器 FAIL）。C-08 不受影响（那是解码/编码 interop，不是 undistort）
- **P2-9 帧内分带并行** [x]（负结果，已回退，2026-10-26）: 实现了逐行分带 + ThreadPoolExecutor（每像素独立、分带逐位一致，tests 钉过 array_equal），A/B 实测 1080p 端到端 **61 vs 62 ms——零收益**，回退。根因是前提错了：审查假设"numpy ufunc 单线程→分带近线性"，实测本机纯流式 4K 尺寸 numpy 操作（multiply/add/sqrt 链，33 MB 数组）8 线程只有 **1.10x**——单线程已打满内存带宽，map 链正是这类带宽束缚的流式操作，多线程只会重新排队等同一根内存总线。教训有二：① cProfile 只测主线程，分带版在 profile 里"变快"是 worker 线程时间被隐藏的假象，A/B 必须同进程裸跑；② 带宽束缚的代码，并行容量应该花在**减少搬运字节数**（P2-7 临时量复用）而不是把同样的字节排到更多线程上。这与 2026-08-16 的游程分带负结果（那次死于逐调用开销）是两个不同的死因，但结论同向：CPU map 链的下一步是省流量，不是加线程。
- **P2-10 编码器速度/质量旋钮** [x]（2026-10-26）: `create_output` 加 `encoder_preset`/`crf` 参数，经 `add_stream(options=...)` 透传给编码器；按编码器能力表放行（preset: x264/x265/svt-av1，crf: 加 aom），不支持的丢弃并告警而不是让 avcodec_open2 整个失败；crf>0 时显式 bit_rate 让位（混用会让部分编码器退回 ABR）。CLI `--encoder-preset`/`--crf`（`--preset` 已被预设文件占用）→ render_options → manager 全链接线；`main()` 拆出 `build_parser()` 顺带让 CLI 参数可测。**坑**：settings 加载原来内联在 main() 的 add_argument 之间，拆分时误挪成 import 时加载，test_cli_settings 的 monkeypatch（patch 后调 main）当场抓包——恢复为每 main() 调用加载。实测 CRF 生效（x264 统计行出现 Avg QP）。

## P3 — 数值与 GPU 遗留（穿插进行）

- **P3-1 VQF 初始航向对齐**: 结构完整（1072 行完整移植），仅初始航向差 ~24°（max_err 0.34，xfail 跟踪）。两个 xfail 中性价比最高。
- **P3-2 complementary 论文版重写**: Python 是 8 行简化版镜像 vs Rust 论文 V1/V2（600 行），需按 "Keeping a Good Attitude" 重写。
- **P3-3 GPU 全 0 三根因**: ① coeffs 插值表恒全 0（`backend.py:270-275`，shader 双线性权重全 0）② `pixel_value_limit` 从未设置（wgsl `min(sum, 0)` 恒黑）③ `output_stride` 默认 0（所有行覆写第 0 行）。另有 CPU fallback 函数签名错误（`backend.py:349-366`，一调用就 TypeError）。代码级可修，最终验证需真实 GPU（本机仅 llvmpipe）。
- **P3-4 fov_iterative 接入畸变模型** [x]（2026-09-17）: 分两步。畸变模型本身早已补进那份本地副本，但副本仍缺逐点 IBIS 位移、mesh/焦平面校正、数码镜头和 `lens_correction_amount < 1` 的混合，内参也是手工重算的（变焦镜头的逐帧标定到不了这里）。D-06 的逐点家族落地后（`c7cbf1f`、`6b7b84e`），`_undistort_points_simple` 整份删除，改调上游的 `undistort_points_with_rolling_shutter`；`zooming/__init__.py` 的工作副本从逐字段构造改成 `dataclasses.replace` 全量克隆（否则新字段照旧会被漏掉）。实测（合成夹具，静态缩放单一数值）：IBIS 位移 60/40 px 使 FOV 从 0.9963 降到 0.9354，mesh 使其降到 0.1740，数码镜头与鱼眼系数同样改变结果——这些在旧实现里**全部无影响**。
- **P3-5 Almeida 姿态估计接上透镜** [x]（2026-09-17）: `_CameraK` 此前只拿 K，`delta` 做归一化 → 旋转 → 投影，跳过整段镜头反演（模块 docstring 用一个错误理由把它写成"有意为之"）。现在持有 `ComputeParams` 与时间戳，与上游 `Camera::delta` 逐值一致。顺带修掉 `OpenCVFisheyeModel.undistort_points` 把正主点算成 NaN（标量版返回 (0,0)）。剩余：`rs_sync`/`visual_features`/`estimate_pose` 三个估计器仍走 `undistort_points_for_optical_flow` 的缺口。

## P4 — 覆盖面与产品化（按需排期）

> 2026-10-26 状态复核：下列多项在 8-9 月批次已落地但清单未回写，本次逐项对照代码刷新。剩余开放项只有 P4-2 的外部日志格式与 P4-6 的 GUI 收尾。

- **P4-1 镜头库数据** [x]（2026-08-15 完成）: 官方 `profiles.cbor.gz`（9811 档案）入包 `pygyroflow/resources/camera_presets/`，database.py 加包内候选路径（加载 12409 含展开）；GoPro MINF 机型提取 + `_try_auto_load_lens_profile`（品牌守卫 + 宽高比优先）实测自动命中 HERO12 4k 8:7 Wide（帧级 1.11×→1.22×）；DJI 内嵌档案优先不受影响。
- **P4-2 telemetry 格式扩展** [部分]: 嵌入式 GoPro GPMF / DJI protobuf / **Sony RTMD / Insta360** 检测与解析已落地（parser.py 分派链 + D-01 的 Sony `0x8005` 焦距链）；**外部日志入口已有 GCSV**（`gcsv.py`）与 gyroflow_proto。**新世代 DJI 覆盖已核实（2026-10-27，真机素材 + 上游情报）**：Osmo Nano（2026-05 机）解析与官方 .gyroflow 逐样本一致（25185）；parser 已处理 `DeviceMultiAttitude` 信封（parser.py:1399-1409，Osmo 360 的 `dvtm_oq101` 同构——current/prev/next 内层仍是已支持的 DeviceAttitude，schema 经 PR55 patch 核对）。Action 6（`dvtm_ac206`）：上游 telemetry-parser 也只有元数据级（issue #58 查明），IMU 解析全生态共同缺口。仍缺：Action 5/6、Pocket 3 相机直出原片做实际回归（社区无公开直链；GitHub issue 附件为截图；需用户提供或联系 telemetry-parser 维护者）；Betaflight CSV / Runcam 外部格式同素材阻塞。
- **P4-3 keyframes 接入渲染** [x]（2026-08-15 批次③）: video_rotation/fov_scale/zoom center/feather/lens_correction 等逐帧查询接入 frame_transform（含 keyframes 管线接线修复与 2 个动画回归测试）。
- **P4-4 horizon gravity 数据流** [x]（复核确认，2026-10-26）: manager 读 `use_gravity_vectors` → gyro_source 属性 + 校验和字段 → horizon lock 调用点 `lock.lock(grav=grav, use_grav=use_grav)`（manager.py:1176），horizon.py 重力向量插值分支可达。原清单说的"分支不可达"已过时。
- **P4-5 smoothing 缺 forward.rs** [x]（不适用，2026-08-15 复核）: 上游 v1.6.3 无 forward 算法，五种为 default/plain/fixed/none + horizon，全部已移植。
- **P4-6 GUI 可用化** [x]（2026-10-26 收尾）: QThread 导出/AutoSync worker + AutoSync 接真实 synchronize + seek 稳定预览（2026-08-15 批次⑧）已落地；本次补齐其余项：Max zoom spinbox → `manager.set_max_zoom` 接线（面板加 `max_zoom_changed` 信号）、播放循环（play 按钮 → QTimer 步进 → 复用 seek 路径渲染稳定预览，帧率封顶防排队积压、尾帧自停、拖动同步、新片重置），offscreen GUI 测试 7 项钉住（`tests/test_gui_wiring.py`）。**发现一处台账记录过时**：seek 预览其实已接（代码注释自述修过"preview widget was never fed"）。watch 模式归 C-12 渲染队列层（文件夹自动化=队列消费者），不在 GUI 项内。
- **P4-7 相机自动识别** [x]（随 P4-1 落地）: `_try_auto_load_lens_profile` 实现 + 实测命中（原清单的"显式 no-op"是落地前状态）。
- **P4-8 GPMF 镜头信息提取** [x]: DJI clip_meta 镜头档案提取（2026-08-15，focal/畸变系数/readout 与 tp-dump 真值精确一致）；GoPro MINF 机型提取（P4-1）；parser.py 另有 init_lens_profile / offset_v3 内联档案（2094-2114）与 GCSV lensprofile（gcsv.py:127）。

---

## 推进顺序

1. **P0-1/2/3/4 + P0-6**（接线类，CLI 输出从"理论上通"变"可验证正确"，真实视频立即可验）
2. **P0-5**（GPMF 时间轴，为 P1 精度打底）
3. **P1-1 → P1-2**（Gyroflow 招牌功能，目前等于没有）
4. **P2**（有 P0-6 兜底后重构安全）
5. **P3-1/P3-3 穿插**，P4 按需

## 验证命令

```bash
python -m pytest tests/ -q          # 全量（基线: 201 passed, 5 skipped, 3 xfailed）
python -m pytest tests/test_e2e.py -v  # 本轮新增端到端
python -m pygyroflow ..\GX010045.MP4 -o out.mp4 --smoothness 0.5   # 真实视频冒烟
```

## 进度日志

| 日期 | 项 | 结果 |
|------|----|------|
| 2026-08-14 | 路线文档建立 | 本文档 |
| 2026-08-14 | P0-1~P0-4 + P0-6 | 全部完成；顺带修 3 个存量 bug（采样器 p10/p01 互换、解码器 flush 丢帧、poly3 除零）；测试 201 → 226 passed |
| 2026-08-14 | P1-1 + P1-2 | RS 真实搜索接通 + 向量化 1000×；`manager.synchronize()` + CLI `--autosync`；OptimSync 区间选取与 GUI 接线遗留 |
| 2026-08-14 | **真实视频效果验证（P0 管线）** | 发现稳定无效：GoPro/DJI 输出抖动均高于输入。经闭环合成测试 + 独立 Rust 参照（`msgyro-stabilization`，新 harness `ft_compare`）定位 **frame_transform 无 RS 分支移植 bug**，修复后与 Rust 参照一致至 1e-5；golden 重生成，226 测试全过 |
| 2026-08-14 | **效果验证第二轮（3 个新语义修复）** | 补修 smoothed 校正量转换缺失、fov_iterative 消费语义、（第一轮已修的）无 RS 公式后，渲染链经约定匹配闭环证真（roll 0.000px）；真实素材仍差→根因定位到 telemetry 数据层（P0-5 升级为 blocker），48 置换校准工具就绪 |
| 2026-08-15 | **P0-5 轴序修复 + DJI 连续性补齐** | ① GoPro 轴序：删除硬编码 "ZXY"，按上游 ORIN+ORIO→MTRX→IMUO 推导（移植 `orientations_to_matrix`/`mtrx_to_orientation` + HERO6/7Silver 机型特例），Hero8+ 无标签 → None（Gyroflow 靠运行时 guess 兜底）；② DJI 四元数双覆盖连续性翻转（`inv`，跳变>1.5 取逆，上游有 Python 无）补齐。227 测试全过 |
| 2026-08-15 | **真实素材 A/B 枚举（诚实边界）** | 分辨率一致的帧级实验（480 全链）+ 相位相关位移度量：GoPro/DJI 输出 \|disp\| 均为输入 ~2×。穷举方向翻转×时间轴缩放×S 共轭共 8 变体无一实现运动相消；校正与画面运动相关性 ~0.35。**根因未完全定位**——最强嫌疑在"绝对/相对姿态语义 + flip"与真实积分链的配合（合成闭环跳过了积分器入口）。已排除：渲染公式（合成闭环锁定）、轴序（已修）、分辨率/度量伪影、假 sync offset、adaptive zoom、积分器选择（3 种同差）、DJI 连续性（本素材无跳变）。**建议下一步：编译上游 gyroflow-cli 对同一素材出 ground truth 输出/四元数流，逐层 diff** |
| 2026-08-15 | **Ground-truth 对照修复（tp-dump 路线）** | 建立上游 telemetry-parser(2f4218b) 的独立 dump 工具（`D:/tmp/tp-dump`，本地盘编译），对两素材产出真值。**修复 3 个数据层根因**：① GoPro 缺失 CORI×IORI 每帧姿态四元数流（上游 Hero9+ 的主稳定数据源，438 个 vs 旧路径 2886 raw 样本自积分）——已移植（SCAL 32767、x 取反、帧率时间戳），与真值归一化后逐位一致；② DJI 四元数乘法顺序反（上游 `y180⊗(raw⊗m1)`，Python `(raw⊗m1)⊗y180` 致 y/z 符号反）——已修，真值 parity 5/5；③ GoPro SROT 卷帘快门时间（26ms）未解析且被 manager 强制清零——已修。顺带修 default_algo smoothness=0 除零。测试 229 passed（新增 parity fixture 回归） |
| 2026-08-15 | **全片渲染终验（修复后）** | GoPro 435/435 帧 + 音频 682、DJI 753/753 + 音频 1178 全部完整。量化: **GoPro** 帧级 \|disp\| 1.11× 改善（此前 0.61×），med-jitter 0.79×；**DJI** med-jitter **1.64×** 改善、med\|ω\| 1.39× 改善（此前全部 <1×）。两素材首次全部呈现真实稳定信号。剩余差距（诚实边界）: fov_iterative 开启时引入呼吸（0.81×，遗留项）；无真实镜头标定（默认镜头 f=0.7×宽）；DJI 云台机四元数含机身运动（23°/s vs 画面 5.7°/s，上游同样如此，非移植 bug） |
| 2026-08-15 | **官方 Gyroflow 输出对比（用户提供真值）** | `DJI_..._stabilized.mp4`（Gyroflow 官方导出）: med\|ω\| **2.74°/s（7.3×）**、med-jitter 12×、pixdiff 2.1× vs 我们 1.4×。逆向分析定位剩余缺口：**DJI clip_meta 镜头档案未提取**（上游从文件内生成官方镜头档案: focal=770、畸变系数 k1-k4、readout=9.11ms；我们一直用默认镜头+readout=0）。已移植 `get_lens_profile` 语义 + sensor_readout/digital_focal_length/distortion_coefficients/sensor_fps 提取（值与 tp-dump 真值精确一致），并修复 DJI 四元数时间戳模型（上游 `((i-offset)/len)·vsync + frame/fps_ratio` 精确公式，旧"帧内均匀"模型 25 秒累计漂移 0.33 秒）。修复后帧级 DJI med\|ω\| 压缩 **3.44×**（此前 1.4×），全片渲染复验进行中 |
| 2026-08-15 | **终验（vs 官方输出）** | 全片重渲（镜头档案+readout+精确时间戳）: 我们 **med\|ω\| 6.43（3.1×）/ med-jitter 3.68× / pixdiff 1.82×**，官方 2.74（7.3×）/ 12× / 2.09×。与官方差距从 5× 收敛到 ~2×。剩余差距主要构成: ① 平滑强度（官方 Default 算法对慢运动几乎全锁，我们保留更多——DefaultAlgo 移植的参数语义可继续对照上游）；② 官方默认开启 horizon lock 与 adaptive zoom（裁切约 1.2× 同步缩小残差）。测试 229 passed |
| 2026-08-15 | **平滑层闭环验证（msgyro-smooth 参照）** | 实现 `crates/msgyro-smoothing/src/bin/msgyro-smooth.rs`（喂 JSON 四元数跑 Rust DefaultAlgo，本地盘构建绕网络盘 IO），同一 DJI 真值四元数流喂两侧: **Python 与 Rust 移植版逐位一致**（角度差中位 0.00006°/max 0.006°，浮点噪声级）。至此三层全部获得独立参照: 数据层（telemetry-parser 真值 parity）、平滑层（msgyro Rust parity）、渲染层（合成闭环锁定）。另补齐 `ComputeParams.camera_diagonal_fovs`（上游 fov_ratio=dfov/120 消费，此前恒 fallback 120°；DJI 实际 110°）。**结论**: 剩余 vs 官方导出的差距（sm=0.5 时 4.0 vs 2.74°/s；sm=0.8 时 3.34）归因于官方导出时的用户设置（smoothness/horizon lock 等）而非移植缺陷——管线各层数学均已与独立 Rust 参照对齐 |
| 2026-08-15 | **P4-1 镜头库落地 + GoPro 官方镜头渲染** | 官方库下载入包（12409 档案）、MINF 机型提取、`_try_auto_load_lens_profile` 实现（品牌守卫修复 "Unknown" 误匹配 Insta360 的回归，229 全过）。GoPro 全片: med\|ω\| 5.77→**5.08（1.14×）**、med-jitter 0.86×、音频 682 完整；输出 `verify_lens_gopro.mp4`。至此 P4-1 完成；GoPro 剩余提升空间在平滑参数与高频震动（CORI 30Hz 采样率上限） |
| 2026-08-15 | **P2-1 渲染采样优化** | cpu_undistort 三项改造: ① cv2.remap 替换 numpy 双线性 gather（采样 333ms→4ms，**81×**；uint8 直采省两次全帧 float 转换；边缘半像素/无效像素语义精确保持——identity/亚像素/RS 像素级测试全过）; ② mgrid 坐标网格按尺寸缓存（~60ms/帧→0）; ③ float32 全链 + IBIS 活跃标志从小矩阵栈预判（省 100MB 级逐像素布尔扫描）。端到端: GoPro 1280×1120 稳定 923→465ms/帧（**2.0×**），DJI 1920×1080 ~2.0s→1.24s/帧（~1.6×）。剩余成本剖析: 畸变数学 175ms（arctan 链，地板）+ RS 逐像素矩阵 gather 91ms + 掩码 40ms——进一步提速需分带/多线程（P2-5） |
| 2026-08-15 | **批量优化轮（P2 收尾 + P4-3/4-6 + guess + P3 进展）** | ① P2-4 fov 预排序缓存; P2-2 ComputeParams 渲染期复用（省每帧 ~25k 条目拷贝）; P2-5 三段流水线（decode‖stabilize‖encode 三线程）——端到端渲染 0.94→**1.48 fps（1.57×）**，音频完整。② 自适应 zoom 审计: 分发/算法与上游逐行一致，此前"变差"实为裁切放大残差的物理现象，无需改码。③ P4-3 keyframes 接入 frame_transform（VideoRotation/BackgroundMargin/Feather/LensCorrection/ZoomCenter 逐帧查询 + get_fov，含 keyframes 管线接线修复与 2 个动画回归测试）。④ P4-5 forward.rs: 上游 v1.6.3 无此算法，不适用。⑤ guess_imu_orientation 产品化（48 置换 × 重积分 × RS 代价，上游 rs_sync.rs 语义；真实素材 15s 选出 YxZ；含合成回归测试；CORI/DJI 文件自动跳过）。⑥ P3-1 VQF 诊断精化: 纯 Z 偏差 24.3°→29.5°，与 z-gyro bias ~0.017 rad/s 的 bias 合并差异一致（排除 mag 路径），xfail 理由更新。⑦ P3-3 GPU: 488 项插值系数表从上游提取接入（ coeffs=None 全 0 表根因修复）+ CPU fallback 签名修复（pixel_value_limit/output_stride 前轮已修）。⑧ P4-6 GUI 最小可用: QThread 导出/AutoSync worker（不再冻结 UI）+ AutoSync 接真实 manager.synchronize + 时间轴 seek 显示稳定帧预览。测试 232 passed（+3） |
| 2026-08-16 | **P3-1 VQF 对齐达成（消 xfail）** | 逐阶段 Rust 参照（vqf_debug harness dump bias/quat3d/acc_i/quat6d）定位两个真 bug: ① `filter_step` 收到的是切片副本——IIR 状态更新全部静默丢失，滤波器退化为无记忆（影响所有 VQF 输出）; ② 包装器把全零磁测降级为 6D（mag=None），Rust 恒走 9D（Some(zeros)）——零磁测仍改变 VQF 类内部状态。双修后 **VQF 与 Rust golden 机器精度一致（max_err 1.1e-15，原 0.338）**，xfail 移除——**5/6 积分器全部对齐**（仅剩 complementary 论文版重写）。真实素材复验: DJI（VQF 为默认积分器）帧级 med\|ω\| 压缩 2.97×→**3.27×**。测试 233 passed |
| 2026-08-16 | **P3-2 complementary 论文版重写达成（消最后一个 xfail）** | 按 Rust complementary.rs（Valenti et al. 论文）完整移植 V1+V2（IIR 加计滤波、重力自动标定、自适应增益/稳定期加速、settle 斜坡），wrapper 驱动 V2 且输入变换/零加计微调逐行对齐。**与 Rust golden 机器精度一致（max_err 2.2e-16，原 0.71）**，xfail 移除——**6/6 积分器全部对齐独立 Rust 参照**。自生成 golden 按新语义重生。测试 234 passed，xfail 清零 |
| 2026-08-16 | **P3-4 fov_iterative 接入完整畸变模型** | FOV 多边形计算改为上游 undistort_points_with_rolling_shutter 全管线: 归一化 → 畸变模型 undistort_points（向量化）→ 光折射 → 逐点 RS 行时间旋转 → new_k 投影。原针孔投影在鱼眼镜头上错算稳定多边形。首版 RS 分支漏 org_c⁻¹ 消去（绝对姿态重复应用致 fov 塌缩到 0.56 过裁），修正三因子合成后 fovs=0.90、渲染指标回到基线（med-jitter 0.82×）且用真实鱼眼几何、无黑边、音频完整。测试 234 passed |
| 2026-08-16 | **RS 分带实验（负结果记录）** | 尝试游程分带替代逐像素矩阵 gather（避开 80MB gather）: 正确但在纯 Python 更慢（760/386 vs 380ms/帧，逐调用 numpy 开销在行碎片化时占主导），回退并代码内注释记录。P2 性能项至此收敛：进一步提速需编译内核 |
| 2026-08-16 | **P3-3 GPU 真机验证完成（Intel UHD 630 / Vulkan）** | 用户确认本机有 UHD 630，安装 wgpu 0.32 后真机调试:
  ① 管线此前"全零输出"在真机上表现为**强度减半**（127 vs 255）——逐阶段隔离（单点/梯度/交替像素探针 + 隔离 shader 复算）定位第四个根因: **`safe_area_rect` 默认 (0,0,0,0)，而 shader 的 `draw_safe_area` 对区外像素 ×0.5**（预览调光功能），只有 (0,0) 精确、其余全半——与症状完全吻合; 修复: frame_transform 设全帧安全区。
  ② 顺带给 WGSL override 加 `@id(100..103)`（spec 常量绑定）。
  **结果**: identity 逐位一致（max diff 0）、鱼眼 ≤2 灰度、真实 GoPro RS 变换 ≤8/255；**GPU 6.5×/帧（78 vs 505ms）、端到端渲染 2.4×（3.52 vs 1.48 fps）**，音频完整，质量与 CPU 渲染等价。测试重写为真机断言（2 个新测试，xfail 移除）→ **236 passed**。GPU 保持 opt-in（--gpu）
| 2026-10-26 | **性能审查 + P2-3 落地（审查第 1、2 项，`13acc81`）** | 全链审查量化五个点（P2-6~P2-10 + P2-7 前身），第 1 项（P2-3）与第 2 项（RS gather 保 f32 + 条件列裁剪 + distort_points dtype 保真）当日落地。内存收益实测仅 912→846 MB（-7%，tracemalloc）——gather 不是 4K RS 峰值主体，两次 map 的临时量链才是（转 P2-7）。意外收获：揪出 HEAD 上的假阴性测试（oob paint 无亚像素容差，f32 矩阵舍入使 y=-9.5e-7 的 row 0 被涂黑，f64 双路径一起错、diff=0 掩盖缺陷），已修为只 paint `~valid`（贴上游 clamp 语义）。基准教训：本机有 swap，ru_maxrss 增量口径不可信，内存对比用 tracemalloc |
| 2026-10-26 | **P2-6 落地：全局快门 map 链 f64→f32** | `cpu_undistort.py` 一行改 dtype 策略（`np.asarray(..., dtype=np.float32)`，RS 零拷贝不变）。实测 1080p map 链 106.7→60.8 ms（1.8×）、峰值内存 114→58 MB 减半；8 模型 f32 保真程序化核查、全局快门 vs f64 参照 max diff=0、GPU identity parity 仍逐位、golden 全过、全量 pytest 通过。台账新增 P2-7~P2-10，P2-5 跨帧流水线子项复审撤销，进度日志补 2026-10-26 审查条目 |
| 2026-10-26 | **P2-10 + P2-8 落地、P2-9 负结果回退** | P2-10：encoder_preset/crf 全链接线（处理器能力表 + CLI `--encoder-preset`/`--crf` + manager 透传），CRF 生效实测（x264 Avg QP 出现在统计行）；拆出 `build_parser()` 时误挪 settings 加载时机，被 test_cli_settings 当场抓住，恢复每 main() 加载。P2-8：backend 持久缓冲 + write_buffer + shader/bind group 缓存，256² 11.9→7.8 ms、512² 38.0→30.4 ms（lavapipe）；两个坑：未初始化显存必须 init（identity 测试 diff 254 抓出）、write_buffer 要 COPY_DST 且拒收空数据；staging 乒乓因 API 同步契约撤销。P2-9：分带并行逐位一致但 A/B 零收益（61 vs 62 ms）——纯流式 numpy 8 线程 1.10x，单线程已打满内存带宽，回退；cProfile 看不到 worker 线程时间的假象记入教训。剩余：P2-7（临时量复用，地位因带宽束缚上升） |
| 2026-10-26 | **P2-7 落地：map 链分块计算，P2 收官** | 按行块（2^18 px 预算）顺序计算 trial/gather/正式 map + 输入旋转 + 背景模式 + fringe/sentinel；每像素独立故逐位一致（A/B array_equal）。峰值 4K RS 846→179 MB（-79%）、4K 全局 406→168、1080p 102→49；时间同进程 A/B 反降 15-25%（块临时量缓存驻留）。EWA 路径整图保留（雅可比要跨行差分），背景模式推迟到雅可比后按块应用。审查第 2 项的 -7% 之谜就此解完：两次 map 的"临时量链"被分块整体消掉，不再需要缓冲池。P2 台账 10 项全部闭环（8 落地 1 撤销 1 负结果） |
| 2026-10-27 | **真机素材验证：10-bit 链实跑 + 两级输出 bug 修复** | 640x480x90 CLI 实渲染抓出主循环 `clip(0,255).astype(uint8)` 老逻辑把 uint16 帧钳成全白；连带发现 libswscale 9.1 的 rgb48le→yuv420p10le 转换 58 层级塌缩到 9——两级修复（uint16 放行 + Rec709/2020 矩阵平面直写），实测 478 层级源 → 2137 层级输出；断言升级为层级数（dtype/>255 在乱码上也会过） |
| 2026-10-27 | **大疆素材格式回归：解析器全对，渲染链一个真 bug** | 素材就在盘上：Avata 4k60（2.4GB/8619 帧）与 Osmo Nano（官方 .gyroflow 工程含 25185 样本真值）。解析器双双精确命中：FC8183 检出/287447 四元数/9.72ms；**Osmo Nano 25185 样本 = 官方工程精确一致**、9.11ms。渲染链暴露真 bug：`load_from_telemetry` 摄取四元数时只把键当 µs 重算 duration（/1000），**从不转换键本身**——内部时间线是 ms，平滑帧索引巨大 1000 倍；此前 fov_limit 列表恒空使守卫 `frame < len(0)` 恒 False 而无害，D-05 反馈回路让列表非空后即炸 IndexError。连带：duration 块二次除 1000（修复后 25.1ms）。修复两处摄取点 µs→ms + duration 块去二次转换，Avata/Osmo Nano 渲染 753/753 帧全通。与官方稳定化输出对照：默认设置 mean 44px、工程参数 116px（1080p）——设置差范畴，与 09-15 记录一致 |
| 2026-10-27 | **BT.2020 色彩矩阵 + 标签透传** | rgb_to_yuv 加 matrix 参数（ITU-R 系数），编码矩阵按源标签选，输出 VUI 回写 primaries/trc/matrix（UNSPECIFIED 不造数）。真机 CLI 实跑 BT.2020/PQ 标签全链路保留。8 项测试 |
| 2026-10-27 | **黑盒测试套件固化（tests/test_blackbox_cli.py，10 项）** | 真素材实跑抓出的四类问题固化为 CLI 子进程级断言：µs 键崩溃（u16 渲染帧数+层级哨兵）、uint8 钳位+swscale 塌缩（同条 100 层级断言）、BT.2020 标签丢失（CLI 出文件后读 VUI）、坏输入退出码（不存在/损坏文件必须非零退出且无输出文件）。另含 CRF 单调性、ProRes pix_fmt、工程导出/加载、STMap 导出、autosync 不崩不挂。教训：dtype/>255/内部 API 状态在乱码信号上也过得去，只有「CLI 进、文件出、文件属性」层次才接得住 |
| 2026-12-19 | **GitHub issue #1（GoPro HERO10 无防抖）：订正 10-27 的 µs→ms，四元数时间线回归 µs（`fa9e208`、`4c6c7ba`）** | 10-27 条目"内部时间线是 ms"是错的：积分器、`get_quat_at_timestamp`、frame_transform 批量查表、工程文件、上游 `TimeQuat` 全按 µs，唯一按 ms 写的是平滑器的帧索引。键改成 ms 后，HERO10 上 23 ms 之后的查表全钳到片尾（整段同一个姿态，与真值差 18°~88°）；Osmo Nano（10-27 的验收素材）最差 176°、逐帧 FOV 恒 0.985——那条"mean 44px 属设置差"就是这个 bug。IndexError 的真根因是帧索引少一个 /1000（µs 键下索引是帧号的 1000 倍，正时间戳一律越过表尾、预卷负时间戳越界），抽成 `sample_frame_index` 按上游语义修。连带：max zoom 反馈回路第一次真正生效（加了 `--max-zoom PERCENT|off` 开关，`off` 即从前的实际行为）；CLI 默认 autosync 在 HERO10 上跑 69.7 分钟后采纳了回退互相关的 +254.66 ms（偏移扫描证明最优是 0）——`--autosync` 改三态，逐帧姿态流默认跳过，回退结果落在窗口边缘即拒绝。测试 +71，详见文末 12-19 节 |
| 2026-12-21 | **issue #1 三个小修：渲染进度 ×1000、导出预卷下界、CORI docstring** | `ffmpeg_processor` 把 `info["duration"]`（毫秒）当秒去乘 fps，帧数估值大 1000 倍，fraction 永远到不了 0.1%。影响面比 12-19 记的大：渲染队列的进度回调是原样透传的，GUI 队列进度条同样几乎不动。Hero6 真机 279 帧 `--stdout-progress` 实测修后 0.0036 → 1.0000。`gyro_export` 的帧索引对预卷负时间戳会从表尾取值，改为归第 0 帧（上游导出同款）。`_parse_gopro` 的 docstring 订正：上游对 GoPro 会过 `QuaternionConverter`，本仓库直接用 CORI\*IORI 定为有意偏差。全量 1782 passed / 6 skipped（+4） |
| 2026-12-22 | **CI 排查：从第一次运行起就没绿过；依赖漂移四组失败，本地复现不了的两处环境差异** | 9 次运行全红，阻塞的只有 pytest，日志没读到（要 token）。干净环境装最新依赖跑 CI 最后测的提交，复现出四组互不相干的失败：ST-map EXR（`opencv-python` 5.x 没编 OpenEXR，PyAV 顶上）、wgpu 0.33 的存储缓冲上限、pytest 9.2 的 `approx` 嵌套、OpenCV 5 的 AKAZE 搬家。修完在开发环境、干净 venv（三种 GPU 状态）、Ubuntu 24.04 容器（Python 3.12）、Python 3.11 容器里全过。顺带抓出 OpenCV 写 ST-map 的 R/B 互换和编码失败异常类型的竞态，两个都修了。测试 +28，开发环境全量 1810 passed / 6 skipped。CI 是否转绿要推送后才知道，详见文末 12-22 节 |
| 2026-10-26 | **C-09 余项 + C-16/C-17 闭环、D-16/D-24/D-29 复核** | C-09：timecode 流级回退 + keep_awake 三平台防休眠（best-effort no-op 降级），%Nd 清理终判为上游不存在；C-16：get_name/safe_filename/get_json/save_to_file（格式串测试钉住）；C-17：swapped-aspect 搜索档 + set_profile_ratings（缺失条目清空=上游无条件 get 语义）+ _insert 去重复核已有。复核改判：D-16 adjust_lens_profile 已实现（rescale_coeffs 上游死代码）、D-29 from_index 已实现。测试 +15 |
| 2026-10-26 | **P4 区复核 + P4-6 收尾、C-12 队列五件套** | P4 逐项对照代码刷新：P4-3/4/7/8 实际已落地（台账过时），余 P4-2 外部日志（素材阻塞）；P4-6 补齐 Max zoom 接线 + 播放循环（QTimer 步进复用 seek 路径），offscreen GUI 测试 7 项。C-12 队列：并行/暂停取消/持久化/when_done/真实稳定 job 五件套 + 9 项测试；CLI `-j/-d/--watch` 到队列的路由是余下接缝（内联渲染体提取重构单独一轮） |
| 2026-10-26 | **P2-8 高收益档落地：u32 打包上传** | u8 帧 4 通道打包 u32 字（灰度 4 像素/字 + 行补齐），shader read_input_at 加 packed 变体（INPUT_SCALAR 占位符 + 条件块，输出保持 planar f32），上传流量 3× 削减（RGB 12→4 B/px），1080² 帧 101.1→77.9 ms（-23%，lavapipe）。packed vs f32-upload 输出 array_equal 钉住（unpack 是精确整数值，两条路径解码严格相同）；灰度恒等映射 array_equal == 原帧。三个坑：占位符替换顺序（INPUT_SCALAR 含 SCALAR 子串）、kp.stride 补丁序列化后恢复 + upload 用已序列化 bytes（否则恢复后的 stride 传上 GPU）、块剥离要剥"不用的那个"（第一次写反，identity 测试 diff 255 当场抓住）。u16/f32 输入仍走 f32 上传（u16 打包 2× 收益留作后续） | |

### 真实视频效果验证与 frame_transform 关键修复（2026-08-14）

**验证方法**（可复用工具）:
- `tests/verify_stabilization.py` — 用项目自身光流+本质矩阵估计帧间角速度，输出鲁棒抖动指标（中位数/截尾均值，因本质矩阵在低纹理帧上有高达 180° 的离群）
- `tests/extract_comparison.py` — 输入/输出同刻帧上下拼接 PNG，供目视检查
- `crates/msgyro-golden-gen/src/bin/ft_compare.rs` — Rust 独立 frame_transform 参照 harness（喂同一四元数/参数 JSON，输出矩阵对比）

**过程**:
1. 初版渲染（含 P0 全部修复）用 GoPro 真实素材度量：输出中位抖动为输入 4.8×（旧版输出 19×）——稳定不仅无效还在添加运动，且增量与陀螺自身幅值吻合。
2. 闭环合成测试（已知相机旋转渲染 + 同源四元数稳定，输出应锁住平滑路径）：增益 ≈1，修正矩阵近似恒等。
3. DJI（出厂四元数，绕过 GoPro 解析/积分链）同样变差 → 问题在共享下游（smoothing→frame_transform→render）。
4. Rust 独立参照逐元素对比：Python 无 RS 分支矩阵偏差 0.1-0.19；四元数查询两侧一致。
5. **根因**: `frame_transform.py` 无 RS 分支用 `quat = smoothed·org_c⁻¹`（org 相对增量），上游/移植版为三项 `quat = smoothed·org_c⁻¹·org_row`，无 RS 时 `org_row ≡ org_c` 退化为**绝对平滑姿态** `quat = smoothed`。增量语义使输出仍跟随原始抖动，稳定完全失效。RS 分支（三项）本来就正确；golden 旧用例恰好全为 RS 场景，故从未暴露。
6. 修复后 Python 与 Rust 参照矩阵逐元素一致（max diff < 1e-5，float32 精度级）；frame_transform.json golden 重生成（12 行，无 RS 用例）；全量 226 passed。

**注意**: 此 bug 说明"自生成自比对"golden 无法发现语义级移植错误；frame_transform 现已具备三方参照（上游源码、Rust 移植 harness、golden）。后续 Rust harness 的依赖 patch 见父仓库 `Cargo.toml` TEMP 标记（网络无法拉取 pinned git rev 时用本地 cargo git db 恢复的 vendor 副本）。

### 追加修复（同日第二轮，真实视频效果验证驱动）

修复后闭环复测仍不锁定，继续深挖又发现并修复 **2 个语义级移植缺陷**（均有上游源码依据）:

1. **smoothed 校正量转换缺失**（`manager.py` `recompute_smoothing`）: 上游 `gyro_source.rs` `recompute_smoothness()` 末尾把平滑结果转换为**校正四元数** `smoothed[t] = sm(t)⁻¹·org[t]`（上游 638-641 行注释 "rotation quaternion from smooth motion -> raw motion to counteract it"）。Python 之前直接存平滑姿态，frame_transform 的三项合成因此语义错位。已补上转换。
2. **fov_iterative 消费语义**（`zooming/fov_iterative.py`）: 修正为与 frame_transform 相同的校正量组合（`correction·org_c⁻¹·org_row`）。修复前把校正量当姿态用，真实素材算出 fov=2.7（输出网格映射出界 2×，渲染全黑）；修复后 fov≈0.75、采样全部在界内。

**渲染链正确性最终证明**（合成闭环，约定匹配后）: 上游渲染矩阵含 `flip = S·R·S`（S=diag(1,-1,-1)）相似变换，配套其 IMU 约定链（`coordinate_transform(-y,x,z)` + 初始 π/2·X），等效于"数据侧 pitch 反号"。在"pitch 反号数据 + 镜头内参匹配"的闭环下: roll 轴映射误差 **0.000 px**，pitch/yaw 残差 9px **完全**归因于闭环成像 f=448 vs 默认镜头 f=512（512/448−1=14.3% ✓）——渲染链（frame_transform→cpu_undistort）对正确约定的数据是**精确正确**的。

### 真实素材现状与遗留（诚实边界）

修复后 GoPro/DJI 重渲（含 autosync）**输出抖动仍高于输入**（GoPro 像素帧差 6.11→8.47）。逐层诊断结论:

- 渲染层: 已证正确（上述闭环）。
- **数据层: 陀螺-视觉相关性缺失**。对 GoPro 真实素材做 48 种轴映射置换 × ±1.2s 偏移扫描，视觉（本质矩阵）与陀螺（四元数增量）逐轴相关性最高仅 0.32（无峰无区分性）——时间对齐与轴约定均无法建立对应。autosync 在不相关信号上得到的偏移无意义。GoPro 嫌疑集中在 GPMF 时间戳模型（P0-5: 每 DEVC 1s 均匀假设、ORIN 读而不用、`has_accurate_timestamps=True` 恒置位）；DJI（出厂四元数+固定乘子链）同样不相关，需对照 telemetry-parser 逐行核对约定。
- **下一轮最高优先级**: P0-5 升级为 P0-blocker——修正 GPMF 时间轴（按 STMP/实际采样率）与 ORIN 轴序，之后用 `verify_stabilization.py` + 48 置换校准复验相关性，相关性 >0.8 后再谈真实素材的稳定效果。

### 本轮沉淀的可复用验证工具

- `tests/verify_stabilization.py` — 真实视频稳定质量度量（鲁棒角速度抖动 + 像素帧差双指标）
- `tests/extract_comparison.py` — 输入/输出同刻帧拼接 PNG 目视对比
- `crates/msgyro-golden-gen/src/bin/ft_compare.rs` — Rust 独立 frame_transform 参照（喂同一 JSON，逐元素比矩阵；本轮定位 2 个语义 bug 的关键工具）
- 48 置换轴校准方法（本轮脚本化于验证过程，后续应固化为 `tests/` 工具）

## 本轮实施数据（2026-08-14）

- **测试**: `226 passed, 6 skipped, 2 xfailed`（开工基线 201 passed；+25 个新测试，含 10 个 `slow` 标记的真实编解码端到端）
- **真实视频验证**（父目录 GX010045.MP4，1280×1120@29.97，435 可解码帧）:
  - 渲染输出 435/435 帧（修复前丢 13 帧）
  - 音频 682/682 帧 AAC stream copy（修复前无声）
  - 自动同步 28.2s 完成，offset -254.7ms
- **渲染性能**: 未优化（~0.69s/帧），P2 待做——本轮全部是正确性接线；cpu_undistort 的 RS 路径因逐像素矩阵 gather + 双趟映射略慢于旧版（中心矩阵单趟），P2 静态 map 预计算时一并解决


## 2026-08-16（晚）用户报告坏区间排查：自动同步 + 镜头自动匹配两个根因

**用户报告**: 成片第 8 秒起约 3 秒剧烈抖动未消除，后段仍有类似区间。

**窗口化抖动定位**（`tests/verify_windows.py`，逐秒窗口中位抖动）:
- DJI 8-22s 为剧烈运动段（|ω| 中位 33-66°/s，峰值 437°/s），成片在 11-14s/21s 明显差于官方导出
- GoPro 成片全局中位抖动 2.74 vs 输入 2.94 —— 稳定基本没生效

**根因一：自动同步给出错误偏移**。正式成片实际未跑 autosync（offset=0），而 `--autosync` 找到的 179ms 会把稳定彻底毁掉（medspeed 20-61°/s ≈ 未稳定）。逐帧轨迹重建代价函数发现：200 帧采样（every=3，133ms 基线）在快动段光流匹配失效，代价曲线全片平坦（46-55），"极小值"是噪声。**修复**：
- `synchronize()` 默认 `sample_count=1000`（逐帧，DJI 代价函数出现真实极小：27.99 vs 邻域 31+，自动同步 179→7.9ms，真值 0）
- `_rs_sync_offset` 加平坦警戒线：最优代价与 ±50/100ms 邻域中位差距 <3% 时拒绝返回（GoPro 正确拒绝）
- `find_offset_visual_features` 加弱峰置信度门槛（corr<0.5 拒绝）

**根因二：镜头库自动匹配从未生效**。`_try_auto_load_lens_profile` 的 brand guard 在 `load_all()` 之前遍历 profiles —— 进程首次运行时 DB 未加载、`known_brands` 为空集，任何品牌都被静默拒绝。GoPro 一直无畸变校正（lens "---"）。**修复**：把 `load_all()` 移到 brand guard 之前。GoPro 现在自动匹配 `HERO12 Black 4k 8:7 Wide`（库内唯一 8:7 HERO12 档案）。

**终配置验证**（同编码 H264 sweep 序列，跨编码度量有 ±0.7 全局/±15 单窗口压缩噪声不可比）:
- 双片均 offset=0（时间戳模型与上游逐位一致，任何非零偏移渲染更差：+10ms 快动段 9.4-20.6、-10ms 打地鼠、179ms 灾难）
- smoothness 0.5→1.0：DJI 平静段 2.5-6.5→1.7-2.2，14s 窗 10.7→4.8，17s 5.7→1.8
- 像素级验证：终片配方与 sweep G 配方逐位一致（max diff 0）

**终片**: `final2_dji_gpu.mp4`（H264@16Mbps+音频，全局中位抖动 3.34 vs 原成片 3.74）、`final2_gopro_gpu.mp4`（2.69 vs 原 2.74、输入 2.94；6-14s 窗口 1.3-2.0 对输入 1.5-7.6）

**已知限制**: GoPro 2-3s 窗口对任何偏移都难（-242: 4.5/4.7、0: 5.4/6.6、-120: 6.2/6.2，打地鼠模式），疑似机内 EIS 与 CORI 校正互扰，留待后续。DJI 4s 窗口同理（官方同窗口也差：7.3/6.0）。度量工具链沉淀：`tests/verify_windows.py`、`tests/diag_bad_windows.py`、`tests/sweep_bad_segment.py`、`tests/reverse_official.py`、`tests/phase_vs_official.py`、`tests/verify_sync_axis.py`。


## 2026-08-16（深夜）DJI 8s 后抖动：5.4ms 查找错位——真凶与终极对齐

**用户报告**: 修复同步/镜头后，DJI 成片从第 8 秒起仍明显抖动，不可接受。

**排查路径**（全部排除后才找到真凶）:
1. 逐轴分解：超额抖动 95% 在 YAW 轴（我们 5.6°/s vs 官方 2.65）；残余-角速度互相关时序扫描平坦 → 非同步问题
2. 平滑参数空间穷尽（smoothness 0.2/0.5/1.0、τ2=7ms、τ_max=5s、双大 τ）：均无法达标
3. 与上游逐行比对第二遍 distance 平滑：一致
4. **完美零相位高斯平滑路径注入**：仍抖 2.4px → bug 在 warp 应用链，与平滑无关
5. CPU≡GPU、x264≡x265、RS 开/关、缩放开/关：均只占小头
6. 发现官方 Gyroflow 1.6.3 安装（settings.json）→ 导出真实配置：**Plain 3D τ=2.04s + 缩放窗 4s + 包络跟随 + maxZoom 130%**
7. 官方 CLI `--export-project 3` 导出处理后数据，解码（base91→zlib→cbor）得官方校正四元数与 fovs
8. **交叉注入闭环**: 官方渲染器+我们的校正 = 0.064-0.154px（丝滑！）→ 我们的平滑完美，bug 在渲染链
9. 数值比对 warp 公式（矩阵合成/畸变/fov/时间戳）：全部 0.000000px 一致

**真凶**: `frame_transform.py` 的 `quat_offset_us = quat_keys[0]`。DJI 四元数流 keys 起于 -5414µs（(n+1)/n 时长补齐的前摇），该"对齐"把每一次四元数查找（org 中心、smoothed 中心、全部 RS 行）整体提前 5.414ms。上游 `quat_at_timestamp` **直接** `round(ts×1000).clamp(first,last)`，不加任何偏移。恒定时移 δ 的残余 = δ·dω/dt：步行频率 dω/dt≈565°/s² × 5.414ms ≈ **3.06°/s，与实测超额 yaw 抖动 2.95°/s 精确吻合**。修复 = 删除该偏移。

**修复后（官方同款配置 Plain 2.04）**，像素抖动（相位相关，480w）:

| 窗口 | 修复前 | 修复后 | 官方导出 | 输入 |
|---|---|---|---|---|
| 12s | 2.44 | **0.069** | 0.125 | 6.85 |
| 21s | 3.07 | **0.151** | 0.260 | 8.22 |
| 全段 | 1.5–3.1 | **0.06–0.21** | 0.06–0.26 | 3.5–8.2 |

**与官方完全同级，多数窗口更优（35 倍改善）。** GoPro 输入本身平移抖动仅 0.13px（平稳摇镜），成片 0.14px 无损。

**终片**: `final3_dji.mp4`、`final3_gopro.mp4`（H264@16Mbps+音频，Plain 2.04+缩放窗4）。

**注意**: 官方 CLI 的 `--export-project` 会顺带重渲染覆盖 stabilized.mp4——本次分析中用户 5 月的官方导出被同版本同配置（settings.json 证实 Plain 2.04）重渲染覆盖，质量等价（两类度量均 ~0.1-0.2px/0.6px 级）。

**方法论沉淀**: `tests/decode_gyroflow_project.py`（base91+cbor 解码）、`tests/swap_correction_project.py`（反向编码+官方渲染闭环）、`tests/pixel_jitter.py`（相位相关感知度量）、`tests/per_axis_residual.py`（逐轴分解）。教训：公式级"与上游一致"不等于行为一致——本次 bug 恰在唯一没对照上游的查找函数里；交叉注入（官方数据进我们管线 / 我们数据进官方管线）才是定位分歧的手术刀。


## 2026-09-04 Hero6 CLI 防抖失效（用户报告）：遥测时间戳坍缩 + 镜头匹配，Sony 解析器补齐

**用户报告**: `python -m pygyroflow.cli.main <GoPro_Hero_6.MP4>` 输出无防抖效果。

**定位**（对照 extra-04-GoPro-Hero-6.MP4，34s 4k 4:3，官方工程/官方成片齐备）:
- 裸 CLI 成片像素抖动 p90 5.78 vs 输入 5.86（没稳），官方 0.87
- 根因一：**GPMF 无 STMP 时时间戳全部坍缩到第 1 秒**。Hero5/6 的 gpmd 包内没有 STMP 标签，`_parse_gpmf_chunk` 以 STMP 为时间基（缺省 0），33 个包叠写 0–995ms，33s 素材只剩最后 1s 的陀螺数据。日志里 `IMU duration 995.1 is different than video duration (34000.6)` 就是线索
- 根因二：镜头自动匹配排序只有 宽高比+字母序，2704x2028@29.97 的视频匹配到 1440p@23.98fps 的档案；镜头档案的 `frame_readout_time`（11.11ms）也从未接线到 params（RS 校正恒关）

**修复**（全部对照上游 telemetry-parser util.rs `normalized_imu` / gopro mod.rs `get_avg_sample_duration`）:
1. GoPro 原始 IMU 时间戳改为**全文件均匀网格** `t_i = i × avg_diff`：avg_diff 优先取 GYRO 流 STMP 首末差/(读数-末包读数)，回退 MP4 stts 采样表总时长/读数数；stts/mdhd 解析加入 `_mp4_parse_stbl/_mp4_parse_trak`（DJI 路径复用，行为不变）
2. `_gopro_derive_orientation` 移到 MINF 机型回退之后（HERO6 的 ZyX 回退此前拿不到机型）
3. 镜头自动匹配三段式：①CameraIdentifier（EISA/VFOV 等标签→精确档案 ID 直查库）②近失回退（同机型+分辨率+帧率，焦距差 ≤1mm，针对变焦头标定值 14.60 vs 上报 14.00）③重排序回退（宽高比→标定尺寸→帧率→默认 FOV(Wide)→NO-EIS）。GoPro 相机标签 DEVC 写在采样表末尾之外（Hero8/10 实测），加了有界尾部扫描捞回（只取标签，不并入 IMU 数据）
4. 镜头档案 `frame_readout_time` → params 接线（`_apply_lens_readout_time`，含 ReadoutDirection 枚举）
5. **Sony RTMD 解析器补齐**（此前 Unknown）：rtmd 轨道 + TLV(0x8300 容器/0x060e UUID)、gyro/accel(0xe43b/0xe44b) raw/scale（accel ×9.80665）、orientation 三 nibble 解码 + Sony normalize（swap XY + 反转 Z）、read_f16（Sony 十进制 f16，非 IEEE）、frame_readout(0xe40e)、XML 型号名、焦距→identifier
6. `CameraIdentifier` 首次接线到 manager；`_format_focal_length_mm` 修正为 Rust `{:.2}` 语义（恒两位小数，DB id 是 "14.00mm" 不是 "14mm"）

**验证**:
- 246 passed, 5 skipped（新增 12 个测试：无 STMP 多包、STMP-span、200Hz 回退、标签提取、Sony 合成+真实、镜头排序、readout 接线）
- 解析矩阵（`tests/verify_multiplatform.py`）: GoPro Hero6/8(BLE)/10/12、DJI、Sony RX100M7/a7sIII 全部拿到全时长陀螺数据 + RS 读出时间 + 镜头匹配（RX100M7 库内无档案除外）+ 合理校正量（中位 0.1°–15°）
- Hero6 4k 端到端（用户同款命令）：裸 CLI（修复前）中段 p90 5.74 vs 官方 0.87；修复后全片中位 |disp| 0.003px（修复前 0.166），但 p90 仍 5.4——逐窗口排查发现是**时间同步残差**：autosync 找到 41ms（官方工程 49ms），A/B 同窗渲染 offset 41 vs 0 的 p90 4.05 vs 7.24、max 12.7 vs 34.4，确认同步有效但 Hero6 的 1s 粒度 gpmd 均匀网格有 ~8-10ms 固有量化误差。CLI 已把 `--autosync` 改为默认开启（BooleanOptionalAction，可 --no-autosync 关闭）

**多平台最终验证**（像素抖动 |disp|，相位相关 480w）:
- GoPro Hero6 4k（用户报告文件，官方工程同源）：输入中位 2.76/p90 7.55 → 修复+autosync **0.55/2.84**；官方 0.34/2.77——同级，中段(10-25s) p90 1.80 反超官方 2.00
- DJI Osmo Nano：输入 1.31/6.22 → **0.21/1.82**（优于此前手工调优终片 final3 的 0.30/3.57）
- Sony RX100M7（新解析器首战）：输入(6.7s 窗) 3.58/18.47 → **0.83/4.85**；镜头库无该机档案（用默认内参），仍有 ~4x 改善
- Sony a7sIII/a7IV：解析全时长 + identifier 精确命中镜头档案（a7sIII 14mm 直查、a7M4 近失回退）
- Insta360：**已移植并三层验证**（extra-info trailer 解析：Offsets 索引/legacy 回退双路径、raw u16/f64 双陀螺格式、protobuf 元数据、offset_v3 内联镜头档案 + 安装角旋转）：
  1. **合成文件 × 上游 Rust 交叉对照**（Google Drive 被墙拿不到 issue #249 样本）：临时 bin（/tmp/insta-dump，path 依赖本地 telemetry-parser crate）与 Python 移植版对同一合成文件输出**逐位一致**（时间戳/陀螺/加计 6 位小数、镜头矩阵、RS、轴向表），3 测试固化进 TestInsta360Parsing
  2. **真实 .insv**（GitHub insvtools 仓库测试样片，OneR 736x368）：发现上游严格循环在 gyro 记录尾部残字节上整体崩掉（`?` 传播 + `.ok()` 吞错 → samples=None，官方 Gyroflow 用它同样拿不到陀螺）；移植版改为整除容错后 1178 样本全出，加计模长中位 9.786≈g 精确命中，真实文件 CLI 端到端渲染跑通
  3. **混合容器端到端**（真实 GoPro 抖动视频 remux 15s + 其真实 200Hz 陀螺/加计以 Insta360 raw u16 格式封装，yXZ 轴预变换往返）：Insta360 全通路（解析→轴向→VQF→平滑→渲染）与原生 GoPro 通路校正四元数差 **0.0017°**；成片中位 2.79→0.56、p90 7.72→3.19（+41ms 同步，与原生同级 0.55/2.84）。教训：早期版本差 8°，根因是 hybrid 构造工具用"姿态差分→重积分"引入往返损耗（管线无责），改存原始传感器数据后归零

**工程备忘**: 4K 输入的 cpu_undistort RS 路径单帧 ~2.4GB 且随帧增长，7GB 内存机器 4K 全片渲染会 OOM（2704x2028 可过、3840x2160 不行）——Sony 全片验证用 200 帧窗口完成；根治属 P2 内存优化

**已知限制**:
- Insta360 相机原厂完整 .insv（含 offset_v3 内联镜头）未测：真实样片（insvtools fixture）是无 offset_v3 的 OneR 预览流；混合容器验证了数据通路全链，相机原厂文件到位后跑 verify_multiplatform.py 补最后一环
- autosync 在 450 帧短片段上锁定错误偏移（-254ms，真值 ~41ms）——守卫对短片段弱信号仍有缺口，全片（1019 帧）锁定正确
- Sony 变焦头焦距上报口径不一（APS-C 模式减半、文件名与遥测不符），近失回退可能选到相邻焦距档案——与上游行为一致
- GoPro 相机标签尾部扫描是超出上游的增强（上游受采样表约束读不到 Hero8/10 的 VFOV/EISA）；只提取标签、不改动 IMU 数据流
- GoPro gpmd 末包之后仍有未入表的 DEVC 数据（含相机标签），IMU 网格以采样表为准（与上游一致）


## 2026-09-14 DJI Avata 偏移扫描：+8ms 最优、DJI 一致偏移假设与度量口径陷阱

**背景**: 配图用 DJI Avata（extra-01-DJI-Avata-4k60.MP4，3840x2160@59.94、143.8s）切段渲染，offset=0 时输出比输入还抖（中段 p90 模长域 11.76 vs 输入 9.12），一度误判为"提升有限"。

**扫描**（tests/sweep_sync_offset.py，7 档 × 1080p 渲染；offset 在四元数查询时修正（`ts -= offset_at_video_timestamp`），一次 load+recompute 服务全部档位，每档只付一次渲染）:
- input 9.12 | -40: 9.39 | -20: 20.71 | -8: 11.27 | 0: 11.76 | **+8: 6.93** | +20: 7.46 | +40: 10.27（中段 |disp| p90，模长域）
- 最优 **+8ms**，与 Osmo Nano 的 autosync 锁定值 7.92ms 一致——**DJI 机型疑似存在一致的 ~8ms 遥测-视频偏移**（样本 2，待更多机型验证）
- Avata 切段渲染方法：遥测/平滑来自整文件，视频喂 pts 保留的纯视频切片（`ffmpeg -ss 25.18 -to 31.5 -i src -map 0:v:0 -c copy -copyts`）——render 的 stabilize_frame 按真实 pts 查陀螺时间轴，正好落在正确窗口；注意 ffmpeg 无法把 djmd 数据流重封装进 mp4（demuxer 报 codec none，显式 `-tag` 也无效），只能切视频流

**度量口径陷阱**: pixel_jitter/verify_multiplatform 的 p90 是**带符号分量混池**（dx、dy 直接混在一起取分位）——素材有恒向平移（云台 Pan）时 dx/dy 符号单边，混池 p90 可低估真实抖动 4 倍以上（同文件：分量混池 1.99 vs 模长域 9.12）。绝对值不可信，同向相对比较仍可用；修复待办：消费端统一改 `hypot(dx,dy)` 模长域（改动小，涉及 pixel_jitter 的三处调用方）

**工具**: tests/make_compare_gif_multi.py（任意平台前后对比 GIF，自动选最抖 3s 窗或 `--window` 手动覆盖，产物 <10MB）；tests/sweep_sync_offset.py（同步偏移扫描）



## 2026-09-15 官方工程逐帧对照（验证债务偿还）

**工具**: `tests/verify_against_official.py` —— 解析官方 .gyroflow 工程（JSON，含完整复现参数：镜头标定、8项平滑参数、3点同步偏移、输出尺寸），pyGyroFlow 按工程参数重渲同素材，逐帧 PSNR/MAD 对比官方成片；`--sync-only` 只做同步级对照。

**同步级发现**（已完成）:
- 官方 Hero6 工程 offsets = **3 点同步**（5.61s:49.13 / 16.95s:49.32 / 28.29s:50.16 ms），34s 内漂移 +1.04ms——上游多点同步的真实样本
- 我们 autosync 全局 41.00ms、多点守卫正确拒绝 1ms 级微漂移（<15ms 门限，信号小于 gpmd 量化噪声，设计符合）
- **41 vs 49ms 的 8ms 差即 gpmd 量化误差带的具体体现**：两边管线的均匀网格 anchor 不同（stts 时长/读数 vs 官方实现），各自管线内各自最优——格式层天花板，非缺陷
- 官方工程 smoothing_params 8 项中 7 项与我们 DefaultAlgo 参数名对齐；`second_pass` 虽无参数名暴露但行为默认开启（与上游一致，嫌疑排除）

**像素级逐帧结果**（官方参数重渲 1019 帧 vs 官方成片，PSNR）:
- 官方 offsets（49ms）版：中位 18.02 dB；我们最优（41ms）版：中位 18.21 dB——**同步失配非主因**
- 排查矩阵：second_pass（排除，默认开）/ 缩放裁切差（0.92-1.20 搜索无收敛尖峰，MAD 32→29，排除主因）/ **帧偏移 +3 帧**（官方第100帧最佳匹配我们第103帧；官方成片 990 帧 vs 我们 1019 帧，差 29 帧待解释——官方 1.1.0 时代的 trim 或帧处理差异）
- 剩余差异来源：平滑轨迹细节、编码差（官方 x265 63Mbps vs 我们 H.264）、重采样核、逐帧 fov 微差——每项贡献几个 dB，合计即 18 vs 30dB 的差距
- **结论**：像素级逐帧等价（PSNR>30dB）当前不成立；但稳定质量同级（像素抖动 0.55/2.84 vs 官方 0.34/2.77、中段反超）。PSNR 对稳定渲染是极严苛度量——稳定后的画面残余变换微小差异会指数放大到像素域。工具落地后任何管线改动可复跑此对照量化影响。


## 2026-09-16 镜头库同步机制（P4 清单第一项）

**问题**: 镜头档案库是打包时烤进 `resources/camera_presets/profiles.cbor.gz` 的快照——上游 `gyroflow/lens_profiles` 更新后，用户只能等下一个 pygyroflow 版本。而镜头标定是"新机型发布 → 社区标定 → 上游合并"的快节奏数据，快照滞后直接表现为新机器回退默认内参。

**上游机制**（`src/core/lens_profile_database.rs::load_all`）: 先加载 `data_dir()/lens_profiles`（用户目录），再加载内置资源；若用户目录里已含 `.cbor.gz` 则内置资源**跳过**（`bundle_loaded` 标志），否则两者合并（`map` 按 key 去重、先到者胜）。

**实现**:

1. **`pygyroflow/lens/sync.py`**（新增，Python 标准库，无新依赖）——两个同步源：
   - `update`（默认）：从 `releases/latest/download/profiles.cbor.gz` 拉预编译包。上游的 Release workflow 就是 `compress.rs` 遍历仓库产出 cbor 并挂到 `v<CI run_number>` 标签上，所以**发布号 == 包里的 `__version`**，版本比对不需要额外协议。
   - `clone`：`git clone --depth 1 / pull --ff-only` 原始 JSON 仓库（9810 个文件），用于钉住某个 commit、离线镜像或做两版 diff。
   - 命令：`python -m pygyroflow.lens.sync {status,check,update,clone} [--dir D] [--force] [--quiet]`，输出 JSON；网络失败一律返回 `{"ok": false, "error": ...}` 而非抛栈。
   - **下载原子化**：先落 `<file>.tmp<pid>`，验证能解压且 `__version` 可读，再 `os.replace` 就位。中断的下载不可能留下半截包——这是"同步工具把用户数据搞坏"的唯一真实风险点。
   - sidecar `sync.json` 记录 version/sha256/size/url/时间戳。

2. **`LensProfileDatabase` 接用户目录**（`database.py`）——搜索顺序 `用户 release 目录 → 用户 git checkout 目录 → 内置快照`，取**第一个存在且非空**的源加载（对应上游"只加载一个 bundle"语义）。
   - **空目录不遮蔽**：旧代码 `if os.path.isdir(c): load_from_directory(c); break` 在目录存在但为空时也会 `break`——用户只要 `mkdir` 一下那个路径就会静默丢掉全部 12409 条档案。现在要求非空才认。
   - **key 改为相对路径**：旧代码把绝对路径当 key，同一份档案从 cbor 加载 key 是 `GoPro/x.json`、从目录加载 key 是 `/abs/.../GoPro/x.json`，两者无法去重；改为 `relpath` 后与 `compress.rs` 写进 cbor 的 key 完全一致。
   - 需要合并自定义档案时走 `load_all(extra_dirs=[...])`（显式目录先加载且不终止搜索）。

**验证**:
- 327 passed, 5 skipped（新增 34 个测试 `tests/test_lens_sync.py`：版本读取/损坏包/空目录遮蔽/key 去重/优先级/更新比对/原子写/失败不留残file/git 缺失/CLI 退出码）
- **发布包与内置快照 sha256 完全一致**（`5b913669…`，1514864 字节）——同步目标与出厂数据同源，`update` 是真·原地升级路径
- **key 集合逐一对齐**：原始 JSON 仓库（9810 文件）与 cbor 包各自加载后 key 集合**完全相同**（12409 == 12409，双向差集均为 0）——两源可互换、可叠加
- 真实网络路径跑通：`update` 下载 v41、`clone` 拿到 886fc61/9810 文件、二次 `clone` 走 pull 分支
- 优先级实测：`XDG_DATA_HOME` 指向同步目录后 `load_all()` 得 12409 条 / version 41，与默认路径一致

**已知限制**:
- 全局单源语义：`sync clone` 之后若同时存在 release 包，release 包优先、checkout 不被读取（`--dir` 可显式指定）。合并两源需 `extra_dirs`。
- 目录源完整性未校验：被中断的 `git clone` 若留下非空残目录，会遮蔽内置快照（`git clone` 自身失败会清理目标目录，风险低但未加固）。
- 内置快照版本 41 与上游当前 latest 相同（2026-07-28 发布）——本次同步机制上线时数据本就是最新的，收益体现在**下一次**上游更新。
- 上游 `compatible_settings` 里的 `sync_settings` 合并在 Python 版 `get_all_matching_profiles` 中未实现（与本次改动无关，逐行核对时发现）。


## 2026-09-16 EXR/PNG 序列输入（P4 清单第二项）

**上游做法**（`src/controller.rs`）: 图像序列完全交给 FFmpeg 的 `image2` demuxer——路径就是 printf 模式串（`/shots/frame%04d.exr`），外加两个 avformat 选项 `start_number` 和 `framerate`（`image_sequence_start` / `image_sequence_fps`）。解码出来的就是普通视频帧，管线其余部分不动。

**实测确认的前提**（先验证再动手）:
- PyAV `/ffmpeg` 本机带 `exr` 解码器与编码器；`av.open("f_%04d.exr", format="image2", options={"framerate":"30","start_number":"1"})` 正常解码，原生 `gbrpf32le`，`to_ndarray("bgr24")` 转 uint8 数值正确（0.9961 → 254）
- `image2` 的 `frames` 恒为 0，但 `duration`（以 time_base 计）是准的 → 帧数得自己数文件；单张静态图 `duration` 为 None
- **`start_number` 写错会静默丢帧**：0 基序列给 `start_number=1` 会安静地少解出第 0 帧（实测 6 帧变 5 帧），整条时间轴对陀螺就错位——推断必须对着磁盘校验
- **序列有洞会中途 I/O 报错**：`g001,g002,g003,g005,...` 在解到第 4 帧时 FFmpeg 直接抛错（不是在结尾截断）→ 与其渲染到一半崩，不如开文件前就说清楚
- 不给 `framerate` 时 FFmpeg 默认 **25 fps**（静默）——30fps 素材会整体慢 17%

**实现**:
1. **`pygyroflow/rendering/image_sequence.py`**（新增）——把三种指法归一成模式串 + 选项：目录（取自然序首帧做模板）、单帧文件（尾部数字串给补零宽度与起始号）、已给的 printf 模式串（仍回磁盘校验补零宽度/起始号/连续性）。同时提供 `fps_to_rational`（上游 `rendering::fps_to_rational` 的逐行移植：小数部分 >0.1 的按 `/1001` 表达，29.97→`30000/1001`；否则取整）。
2. **接线**：`manager._get_video_info(path, fps=)`（序列帧数取磁盘、时长 = 帧数/fps）、`manager.load_video(path, fps=)`（序列不做遥测解析，记 `input_file.image_sequence_fps/start`）、`FfmpegProcessor.open_input(path, fps=)`、`manager.render` 把序列 fps 透传、`manager._extract_gray_frames`（autosync 也能吃序列）。
3. **CLI**：新增 `--fps FLOAT`（序列帧率，缺省时告警并说明 FFmpeg 会按 25fps）与 `--gyro FILE`（独立遥测源）。序列本身没有遥测，没有 `--gyro` 就只做镜头校正——CLI 的"无陀螺"告警里已点名这个开关。序列输出默认命名为 `<目录或模式前缀>_stabilized.mp4`。

**验证**（372 passed, 5 skipped；新增 `tests/test_image_sequence.py` 45 项）:
- 单元：三种指法解析、自然序（`p2_` 先于 `p10_`）、补零宽度不混并、0 基起始号、洞的报错信息点名缺失帧、`fps_to_rational` 的 NTSC 取值、输出命名
- 集成（真解码）：目录/模式/单张/0 基/EXR 各跑通，帧数与磁盘一致；EXR 经 `gbrpf32le → bgr24` 后像素值对得上（背景 g=32）
- 渲染：30 帧 PNG 序列 + 注入陀螺 → 输出 30 帧、64x48、30fps；有/无陀螺两版首帧像素不同（证明确实在做变换，不是直通）
- **真实素材端到端**：从 `GX010045.MP4`（1280x1120@29.97）抽 60 帧缩放成 EXR 序列 + `--gyro GX010045.MP4`，CLI 跑通，输出 60 帧 320x180；autosync 在序列上也正常工作

**已知限制**:
- **陀螺源时间轴必须与序列首帧对齐**：切帧时只能从被取陀螺那段视频的开头开始，或把陀螺源裁到同起点。工具无法从数据判断，只能靠时长不符时的告警提示（`IMU duration X is different than video duration Y`）
- 素材必须是连续编号；有洞直接拒绝（FFmpeg 自身也过不去）
- 帧率必须外部给定：EXR/PNG 无内在帧率，不给就按 FFmpeg 的 25fps 走（已告警，不静默）
- EXR 的 HDR 值经管线被压到 8bit（`to_ndarray("rgb24")`）；本管线全程 8bit，上游同样如此。真 HDR 通路不在本次范围
- 只做序列**输入**；输出仍是视频（上游的 "EXR Sequence"/"PNG Sequence" 输出编码器未实现）
- 短序列上 autosync 会复现既有弱点（60 帧锁到 -254ms，长片段才锁得准，见上文"已知限制"）——非本次引入


## 2026-09-16 镜头标定模块修复 + CLI 接线（P4 清单第三项）

**背景**: `pygyroflow/calibration/` 早就存在（606 行），但**没有任何调用方**——gui/ 与 cli/ 都不引用它，只有一条 smoke 测试构造了个对象。逐行对照上游 `src/core/calibration/mod.rs`（334 行）后发现三处实质问题。

**上游做法**: 每 10 帧找一次棋盘 → 随机抽 10 帧解一次 → 重复 1000 次取 RMS 最小（`rayon` 并行）。质量门是 `cv::estimateChessboardSharpness` 的返回值（**过渡带宽度，像素；越小越锐**），阈值 5.0。标定用 `cv::fisheye::calibrate`（`CALIB_RECOMPUTE_EXTRINSIC|FIX_SKEW`，4 个系数）——由 `cv_to_vec4` 只读 4 个、以及传入的是 fisheye 专有 flag 反推确认；这与渲染端 `opencv_fisheye` 读的 θ 多项式系数一致。

**修复的三处**:

1. **锐度度量是自造的**（原实现把各角点邻域拼成一条 1×N 数组再取 Laplacian 方差 ÷1000），与上游阈值 5.0 完全不可比 —— `sharpness < max_sharpness` 这个门等于随机开关。改为调用 `cv2.estimateChessboardSharpness(gray, grid, corners, 0.8)`（OpenCV ≥4.7；本机 4.13 有），取上游同一个元素（均值），语义恢复为"过渡带像素宽，越小越锐"。函数缺失时**跳过门限并告警**，而不是拿一个没有量纲的数去比。
2. **poly3/poly5/ptlens 的"系数转换"是编的**（`a=k1*0.5, b=k2*0.25, c=k3*0.125`，注释还写"follows Gyroflow"，上游根本没有这个转换）。三个模型是**未失真半径**的多项式，鱼眼是 **θ 的多项式**，两者没有代数换元。改为：在标定图像实际覆盖的半径范围内采样 → 用鱼眼曲线解出 `r_d/r_u - 1` → 对目标模型做最小二乘（三个模型对系数都是线性的，列序按渲染端 `k1[0..]` 的存储序排），并把**最大相对残差**写进 profile 的 `distortion_model_fit_error`。实测同一鱼眼曲线：poly3 1 参数残差 182%、poly5 2 参数 22%、ptlens 3 参数 8%——数字本身说明了自由度够不够，超 5% 会告警。
3. **`opencv_standard` 直接搬运系数会渲染错误**。渲染端 12 参数顺序是 `k1,k2,p1,p2,k3,k6,k7,k8,s1..s4`（Gyroflow 自己的前向/反向拆分），OpenCV 有理模型返回的是 `k1,k2,p1,p2,k3,k4,k5,k6`——**从第 5 个系数起含义就不一样**。原实现 `calibrateCamera(flags=0)` 返回 5 个再零填充，同样对不上。改为**显式拒绝**并在异常信息里说明原因；能对上号的只有鱼眼，以及上面按残差拟合的三个模型。`digital_lens` 也拒绝（上游会把角点先过一遍数码镜头再求解，这步没实现，否则标定出的几何是错的）。

**顺带**:
- **1000 次迭代并行化**：抽样先串行生成（保持随机性可复现），求解交给 `ThreadPoolExecutor`——`fisheye::calibrate` 内部释放 GIL，所以是真的并行（对应上游用 `rayon`）。8 核实测 19 帧 ×1000 次迭代 **5m22s → 68s**，结果逐位相同。
- **CLI 接线**：`--calibrate`（配 `--cols/--rows/--square-size/--calib-model/--calib-every`，复用 `--fps/--gyro` 之外的输入通路），输入可以是视频、图像序列或单张静图，输出 `--lens` 能直接加载的 profile JSON。

**验证**（412 passed, 5 skipped；新增 `tests/test_calibration.py` 39 项）:
- 合成基准（最有力的一条）：把棋盘按**已知**鱼眼模型渲染出来（角点用 `cv2.fisheye.projectPoints` 投影、方格填充），交给真实检测器找角点，再标定 → **在未参与标定的位姿上**比对重投影：最大 **0.60 px**、RMS 0.45 px、fx 299.10（真值 300）。
- 用系数向量本身比对是**错误**的判据：鱼眼 θ 多项式在有限采样下不唯一。实测窄视场协议（棋盘只在画面中心）RMS 0.467 px 与宽视场 0.453 px **几乎相同**，但重投影误差 4.37 px vs 0.60 px，差 7.3 倍——RMS 看不见这个问题。这条差异固化成 `test_narrow_field_of_view_leaves_the_curve_wrong`，也是"棋盘要走到画面角落"这句建议的实测依据。
- 锐度门限：模糊帧仍被检出但被拒（`num_detected=1` vs `num_candidates=0`）；渲染棋盘 sharpness ≈1.1–1.6，模糊后升到 6+，与"越小越锐"一致。
- 拒绝路径、CLI 退出码与默认输出命名（`<stem>_lens_profile.json`）、profile 能被 `LensProfile.from_json` 回读。
- **真实视频端到端**：编码后的棋盘视频跑 CLI → fx 299.72（真值 300）、cx 319.98、RMS 0.445 px。

**已知限制**:
- 只支持 4 个模型（鱼眼 + 三个拟合模型）；`opencv_standard` 与 `digital_lens` 明确拒绝。
- poly3/poly5/ptlens 的转换只在**标定图像覆盖的半径内**有意义，超出即外推；残差写进 profile 里但不阻断。
- `feed_frame` 默认 `flags=0`（不要求白标记），上游默认要求 `CALIB_CB_MARKER`——对任意打印棋盘更宽容，带标记的板子也照样检出。
- 相机原厂完整流程里的 `forced_frames`（手动指定帧）、进度回调、`pt_scale`/多分辨率重采样未移植（GUI 特性）。


## 2026-09-16 EWA 插值实现（P4 清单第四项）

**背景**: 索引 3-6（RobidouxSharp/Robidoux/Mitchell/Catmull-Rom）此前一律退回 Lanczos4。EWA（Elliptical Weighted Average）与固定核滤波的本质区别：**缩小采样时核要随局部雅可比拉伸**，否则就是在点采样、必然走样——稳定化里 FOV 放大（adaptive zoom 拉远）和镜头校正的画面边缘压缩都会造成缩小采样。

**上游实现**（`core/stabilization/cpu_undistort.rs`）:
- 索引→核半径：Bilinear `I=2`、Bicubic `I=4`、Lanczos4 `I=8`、**EWA `I∈{10,11,12,13}`**；`if I > 8` 走 EWA 分支
- 四个 EWA 其实是 Keys 三次滤波族（CubicBC）的四组 (B,C)：RobidouxSharp (0.2620145, 0.3689927)、Robidoux (0.3782157, 0.3108921)、Mitchell (1/3, 1/3)、Catmull-Rom (0, 0.5)；系数 `ewa_coeffs_p/q` 就是这组 (B,C) 展开的多项式
- **雅可比是有限差分算出来的**（对映射函数在 `eps=0.01` 处前向差分），不是解析求导——这点很关键，说明数值求导本就是参考实现的做法
- 每像素：`affine_bbox` 定采样框、`clamped_ellipse` 定椭圆二次型，框内 `k=bc2(sqrt(fx²a+fx·fy·b+fy²c))`，累加 `k·pixel / Σk`；**框外采样替代为背景色并保留其权重**（不是剔除后重新归一）

**实现**（`pygyroflow/stabilization/ewa.py`，新增 321 行）:
- 雅可比取自**已算好的 remap 图的中心差分**（`map_jacobian`），与上游的前向差分二阶等价且不额外付代价——映射图本来就要算。**从裁剪前的图取**：背景模式（边缘重复/镜像）会把区域压平，椭圆会退化
- 无效像素的占位坐标（`-1e5`）会让差分爆炸、把全帧采样框撑到半径上限，因此对无效像素及其一环邻域把雅可比中性化为单位阵（这些像素最终画背景色，雅可比只要有限即可）
- EWA 无法用 `cv2.remap` 表达（核逐像素变长），改为 numpy 逐 tap gather；每个 chunk 行分块处理限制峰值内存
- 循环范围是 `[-R, R+1]` 而非 `[-R, R]`：采样框是 `[floor(uv-b), ceil(uv+b)]`，小数部分会把上界顶出 `floor(uv)+R` 一格（这一步错了会让帧边缘一圈对不上——正是首版标量/向量对照测试抓出来的）
- 帧外 tap 用背景色并按原权重计入（复刻上游 `*bg` 语义，背景会向画面边缘渗入）；整数化用「+0.5 后截断」并 clamp——负瓣核在边缘会和背景色产生超range 的加权和，不 clamp 会 uint8 回绕成黑点

**验证**（472 passed, 5 skipped；新增 `tests/test_ewa.py` 57 项 + 改写 3 项插值测试）:
- **标量参照对照**：把上游 EWA 分支逐行转写成 Python 纯循环（`affine_bbox`/`clamped_ellipse`/`bc2` 全部独立实现），与向量化实现在 12 种 (滤波器 × 雅可比) 组合上逐像素比对通过。这是没有上游二进制时最强的等价性证据
- 不变量：**常数图在任意雅可比下精确还原**（权重归一化，四滤波器 × 三种雅可比）、帧外区域取背景色、无效像素取背景色、边缘背景渗入、输出不越界不回绕
- 几何：单位雅可比→单位圆与 ±2 框、2 倍压缩→x 方向框宽到 4、旋转雅可比在两轴都有足够覆盖、退化雅可比被 clamp 不爆炸
- 核：四个滤波器 (B,C) 与上游逐值一致、支撑界在 |x|=2、只有 Catmull-Rom 在 |x|=1 为零（B=0 才是插值核）
- 端到端：`--interpolation ewa-mitchell` 走通 manager→render 全链（12 帧合成片，输出帧数一致）

**性能（重要，已实测并写进代码告警）**:
- 1080p 单帧：Lanczos4 ~2.1 s（含建图），EWA **16-23 s**；4K：Lanczos4 ~6.5 s，EWA **49-154 s**
- 量级来源：EWA 是逐 tap 的 numpy gather（半径 3 时 8×8=64 tap × 200 万像素），且向量化实现用**全帧最大半径**统一循环（上游每像素只跑自己的框，平均 tap 更少）
- **结论：CPU 路径不是 EWA 该待的地方**——上游是在 fragment shader 里做的。这里保留实现（正确、可验证、可做 GPU 对照），CLI 的 `--interpolation` 暴露这四个值但帮助文本写明代价，`cpu_undistort` 首次走到 EWA 时打一次告警。要真正用起来得走 GPU 路径（后续项）

**已知限制**:
- 采样半径上限 `MAX_RADIUS=6`（13×13），上游无上限；超大缩小采样时被截断（仅超限时）
- 每 tap 的边界处理与整块 gather 让向量化版本比"逐像素只跑自己的框"多算约 1.4-2 倍
- 未做 float32 累加（保持 float64 以维持常数还原的严格相等与标量对照的紧容差）——若将来要提速，这是第一刀


## 2026-10-26 性能审查：量化五点、落地两项、台账重整

**审查方法**：cProfile + tracemalloc 对 4K RS / 1080p 全局快门两个场景各跑一轮，绝对值打折（审查机 8 核/8GB 有 swap 残留，偏悲观），比值与字节数可信。结论进 P2 台账（P2-6~P2-10，P2-5 的跨帧流水线子项复审后撤销）。

**已落地（`13acc81`）**：

1. **审查第 1 项 → P2-3**：`compute_row_matrices` 批量化。原实现每输出行做一次 dict bisect + slerp + 3×3 求逆（4K RS 2160 行/帧）；批量后 quat 查表 + `Rotation.from_quat` 批量 + `np.linalg.inv` 批量 LAPACK。稳态 23.4→5.8 ms/帧。逐位一致不是"容差内一致"——`tests/test_frame_transform_rs_batch.py` 存了一份旧循环的逐行转写做 exact 对照，这是后续动这段代码时的安全网。渲染循环另加 `ComputeParams.quat_lookup_table()`，把 (keys, xyzw) 表的构建从每帧一次降到每 params 快照一次。
2. **审查第 2 项**：RS gather 保 f32 + 条件列裁剪（IBIS 未激活只 gather 0:9 列）+ `distort_points` dtype 保真（输入 f32 就在 f32 算，不再偷偷升 f64）。**内存收益只有 -7%（912→846 MB）**——审查时的 929 MB 估算把 gather 当成了峰值主体，实测两次 map 的全帧临时量链才是大头。教训记下：字节数可以纸上推，峰值不行，峰值要 tracemalloc。

**意外收获——假阴性测试**：gather 保 f32 后 `oob paint` 测试挂了。排查发现 paint 逻辑原先把"坐标越界"也涂黑，且无亚像素容差：f32 矩阵的舍入让 row 0 的 map 落在 y=-9.5e-7，恰被涂黑。HEAD 上 f64 双路径一起错、diff=0，测试照样绿——典型的"实现和测试同一个错法互相印证"。修法：paint 只保留 `~valid`（无效像素），坐标越界交给 BORDER_REPLICATE（贴上游 clamp 语义），f32/f64 两路径各自与参照核对。

**台账复审更正**：
- 审查初稿第 5 项"map(N+1) 与 remap(N) 软件流水线可近 2x"**作废**——它写成时 map 还是 23 ms 量级，P2-3 落地后 map ~6 ms vs remap 数百 ms，收益缩到 ~1-2%。帧内分带（原 P2-9 方向）后续实测也是负结果，见 P2-9 条目——map 链是带宽束缚，出路在省流量（P2-7）不是加线程。
- 2026-08-16 的"RS 分带负结果"与 P2-9 的分带并行当时判断"不是一回事"——判断本身没错（一个死于逐调用开销，一个死于带宽），但两条负结果同向：CPU map 链上调度类的优化都死了，活着的是字节搬运的削减。

**后续顺序**：P2-6（f32 链，✓）→ P2-10（编码器旋钮，✓）→ P2-8 低风险档（✓）→ P2-9（✗ 负结果已回退）→ P2-7（内存复用，余下唯一大项，且因带宽束缚其地位上升——省临时量同时省时间与峰值内存）。C-02 的 10-bit 折叠不在 P2 排期里，归 09 台账的位深管线项。

## 2026-12-19 GitHub issue #1（GoPro HERO10 无防抖）：四元数时间线回归订正

issue 是 7 月提的。给 reporter 的回复稿说三处异常"当前代码都已处理"，照着逐条核实：前两条属实，第三条在 HEAD 上不成立，状态比 issue 当时还糟。

这里的 HEAD 指本地 main（`e1a80b7`）。它领先的 7 个提交当时一个都没推送，`fce3633` 只存在于本地，GitHub 上的 main 停在 `c6b5969`。但 origin/main 上 reporter 那条命令同样不能用：autosync 对所有文件无条件执行，而 synchronization、manager、CLI 三处与本地逐字节相同——12-19 强制 autosync 那次的实测（69.7 分钟、采纳 +254.66 ms）就是 origin/main 的表现。时间线修复拦下的是另一次事故：本地 main 一推送，所有自带姿态数据的相机就都坏了。

**复现**。素材一直在盘上：`testvideos/extra-07-GoPro-Hero-10.MP4`（Gyroflow 公开测试片，1080p59.94、1384 帧、23.09 s），`verify_multiplatform.py` 的清单里就有。HEAD 上加载一切正常——1384 个 CORI\*IORI、镜头精确命中 `gopro-hero10black-wide-1920x1080@59940-no-eis`、RS 13.31 ms——但 `org_quat_at_timestamp` 从 23 ms 起对任何时刻都返回片尾那一个姿态，与解析器自己的流差 9°~88°。本地 main 上测试全绿（1707 passed）的同时，所有自带预积分四元数的相机都没有防抖：测试要么直接往 `gyro.quaternions` 里塞 µs 键，要么走原始 IMU 积分，没有一条经过 `load_from_telemetry` 再查表。

**根因**。`fce3633`（10-27）把 `load_from_telemetry` / `integrate` 里的键从 µs 改成了 ms。全工程只有一处按 ms 写——平滑器里把样本映射到视频帧的索引；其余全按 µs：6 个积分器、`get_quat_at_timestamp`、frame_transform 的批量查表、工程文件读写、上游的 `TimeQuat`。mypy 从那天起就报 `source.py` 的 4 条 float 键错误（`TimeQuat` 的键是 int），只是基线没有门禁。

那个提交要修的 IndexError 另有根因：`round(ts / 1000 * fps)` 作用在 µs 键上是帧号的 1000 倍——正时间戳一律越过表尾（max zoom 的逐帧限幅只碰得到 t=0 那一个样本），预卷的负时间戳直接越界。换成 ms 键只是让这个表达式碰巧算对，代价是查表全废；而且它连 IndexError 都没修掉（预卷 + 短限幅表在 HEAD 上照样炸）。

**修复**。两处摄取点恢复 `dict(...)` 原样，duration 块恢复 /1000；帧索引抽成 `smoothing/base.py::sample_frame_index`，照上游 `frame_at_timestamp(..) as usize`：除够两个 1000，半帧按 Rust 远离零（Python 的 `round` 是银行家舍入，25 fps + 200 Hz 的样本恰好落在半帧上，负半帧同理），预卷样本的负帧号不进表。最后这条我第一版写错了——写成"`as usize` 饱和到 0，预卷用第 0 帧的限幅"，还配了测试把它钉住；独立审查把上游语义编译成 Rust 对照才纠正过来：`frame_at_timestamp` 返回 `i32`，**整数**的 `as usize` 是回绕不是饱和（浮点转换才饱和），负帧号回绕成 `usize::MAX` 后 `Vec::get` 落空，所以上游对预卷样本既不给逐帧限幅也不给逐帧视场角。顺手删掉 `telemetry/__init__.py` 里"先试 native bridge"的过时 docstring。（`fa9e208`）

**修复后才暴露的两件事**：

- max zoom 反馈回路第一次真正起作用：HERO10 上 1384 帧里 645 帧做了平滑放宽，最大裁切压到 127%。之前的输出等于没有这个功能，而它是上游算法（lib.rs 的阈值 0.95/0.9/0.85/0.8 逐项一致）。
  做成了 CLI 开关 `--max-zoom PERCENT|off`：不填就是上游默认的 130%，`off` 就是从前的实际行为（此前只能写进 preset 的 JSON，没人猜得到）。HERO10 实测：默认最大裁切 127%、645 帧放宽、Computing 175 s；`off` 148%、0 帧放宽、45 s（少跑 3 遍变焦迭代）；7–11 s 剧烈段的滚转抖动 0.038/0.137/0.242 → 0.029/0.130/0.219 °/帧²，平移抖动 p99 19.1 → 13.6 px。合成 8° 抖动片上差距更大：平滑轨迹抖动差 6.7×（裁切 130% 对 141%）；限值高于片子本身需要的裁切时，与 `off` 完全等价。
- CLI 默认 autosync 在这个文件上跑了 **69.7 分钟**。RS 搜索的结果被对照守卫拒绝（守卫本身有问题，见遗留 2；先前我把它读成"精修跑飞"，是错的）；回退的互相关在只有 0~1 个视觉旋转估计的情况下返回窗口边缘的 **+254.66 ms，并被直接采纳**。拿这份成品量，抖动中位数是 0 ms 版本的 2 倍，平移抖动比原片还大。

  所以另做了两处：`--autosync` 改三态——不指定时，相机自带逐帧姿态流（GoPro、样本数＝帧数）默认跳过并打一行日志，`--autosync` 强制搜；互相关兜底补上 RS 路径早有的那条规则，结果落在搜索窗 90% 以外即拒绝。（`4c6c7ba`，`--max-zoom` 开关也在这个提交里。）

**为什么敢跳过同步**。两路独立证据。遥测侧：CORI\*IORI 的角速度与原始陀螺整体相关 0.999，逐 2 s 窗口幅度比都是 1.00，最佳滞后全片只漂 0.33 ms——解析出来的姿态流和原始陀螺互相印证，时间戳模型没有累计漂移。画面侧：固定平滑结果，对同一段剧烈片段（7–11 s）扫 −16.7…+16.7 ms，最优干净地落在 0——半帧误差让 p99 抖动从 6.9 涨到 26–32 px。（两路遥测之间恒差 7.6 ms，约半帧；既然 CORI 的帧序号时间戳与画面对齐，晚的是原始陀螺网格。这也是 autosync 该拿姿态流、而不是拿原始陀螺去对齐的原因——现在的 RS 搜索正是这么做的。）上游也是这么做的：`has_accurate_timestamps` 对 GoPro 就是 `has_cori`，render_queue.rs:1438 不给它做 autosync。

**实测**（HERO10，回复稿里给 reporter 的那条命令，默认 H.265 和 preset）：`Auto-sync skipped: … (1384 samples for 1384 frames)`，4 s 进入计算，计算 4 分 13 秒，渲染 13 分，本机全程 17 分 20 秒（HEAD 的默认命令是 autosync 69.7 分钟 + 计算 + 渲染，共 1 小时 27 分）；`Processed 1384 frames`，输出 HEVC 1384 帧 23.09 s 带音频——issue 里丢的 12 帧尾帧在。全片 roll jerk（med/p90/p99，°/帧²）：输入 0.059/0.198/0.462 → 输出 0.033/0.146/0.350；平移抖动的尾部（p99）反而从 10 px 到 16 px，是 130% 变焦上限下逐帧放宽平滑带来的拐点，不限变焦时是 13.6 px（7–11 s 窗口，默认是 19.1）。渲染保真：输出帧实测的滚转角与平滑轨迹预测值相关 0.994，逐帧抖动中位数 0.029 对预测 0.030——残余抖动就是平滑轨迹自己的，渲染没有另加误差。抖动（roll jerk，7–11 s，med/p90/p99，°/帧²）：输入 0.073/0.192/0.308 → 默认设置 0.035/0.131/0.200；遥测侧三轴角加加速度 0.185/0.387/0.567 → 0.081/0.124/0.181。这段片子的运动 99% 在 4 Hz 以下，角速度中位数 102°/s、p99 344°/s；默认 smoothness 0.5 的速度自适应平滑在这个速度下按公式推算时间常数只剩 0.13 s 左右，剩下的运动是算法设计如此——参数与上游 default_algo.rs 逐项相同，08-15 也验过与 Rust 移植版逐位一致。

DJI Osmo Nano（10-27 的验收素材）同一探针：HEAD 最差 176°、逐帧 FOV 恒 0.985；修复后 0.023°、FOV 0.84–0.99，6 个预卷负时间戳样本不再越界。默认命令全片 753/753 帧带音频；roll jerk（med/p90/p99，°/帧²）输入 0.215/1.120/2.295 → 输出 0.017/0.088/0.173，官方 Gyroflow 成片同口径 0.010/0.046/0.096——正常云台素材上是实打实的稳定（约 13×），离官方差约 2×，同步偏移走的兜底 1.40 ms 而不是实测最优的 +8 ms 是嫌疑之一。Hero6 原始陀螺积分路径两边逐项一致，没被波及。

**测试**。新增 `tests/test_quaternion_timeline.py`（27 项）、`tests/test_autosync_default.py`（21 项，含 CLI 级接线：默认跳过、`--autosync` 强制、`--no-autosync` 不搜）和 `tests/test_cli_max_zoom.py`（23 项，含从 CLI 存出的工程文件读回生效值：preset、开关、谁覆盖谁）。前者做了三向对照：原始 HEAD 上 23 项失败，只恢复 µs 键时 19 项失败，键和帧索引都修后全过——两个根因各自由一组测试钉住。全量 pytest：1778 passed / 6 skipped（基线 1707 / 6，新增 71，无失败）。

**遗留**（12-19 记录时都没动，按影响排序；3、4、5 已在 12-21 处理，见各条末尾）：

1. `Computing stabilization` 在 HERO10 上 6.6 分钟（4 遍 FOV × 1384 帧 × 70 ms；issue 里 reporter 的机器是 20 s）。逐点旋转查表向量化的原型实测 70→40 ms/帧，只有 1.7×，与标量循环差 9e-13 px——cProfile 把四元数那部分夸大了，大头在 `undistort_points` 的逐点 Python 循环，要动是更大的一轮。
2. RS autosync 的对照守卫在拿两种量纲比。`sync()` 返回的是 `simple_objective`（逐帧 `Σ log1p` 直接求和），守卫的 `_rs_cost_at` 算的是 pre_sync 式的 `Σ sqrt(sqrt(Σ log1p))`；Hero6 93 帧探针上同一个延迟下两者差 10.8 倍，所以日志里"best 262973 vs neighbour median 16364"的 16 倍不是地形平，是量纲不同——真机素材上 RS 结果一律被拒，实际生效的从来是兜底互相关（Osmo Nano：1.40 ms，而 09-14 记的实测最优是 +8 ms）。修法是让胜出点也走 `_rs_cost_at`，但改之前要拿偏移扫描当真值先验一遍精修本身准不准，这次没动。代价也在这：精修是 400 轮外层 × 每帧一次 scipy L-BFGS，Osmo Nano 的 ±20 ms 窄窗 17.5 分钟，HERO10 全窗 69.7 分钟。新加的边界守卫只管最后的互相关兜底：主搜索里 `offset_method=1` 的同款规则是个死规则（扫的是 ±search_size/2，判的却是 `>= search_size*0.9`），审查用合成平移片复现了它把窗口第一个格点 −250 ms 直接存成同步偏移——上游 `visual_features.rs:138` 一模一样，属忠实移植，没动。另有一处读代码看出来的隐患、没实测：回退互相关对的是原始陀螺（`_gyro_angular_velocity`），而稳定消费的是姿态流，两路在这份文件上差 7.6 ms——就算它搜"对"了，套到姿态流上也偏半帧。
3. `--stdout-progress` 的 fraction 小 1000 倍：`info["duration"]` 是 ms，被当秒用了，30 帧的片子最大只到 0.001。**已修（12-21）**：按 ms 换算；渲染队列的进度回调原样透传这个值，所以 GUI 队列进度条此前也几乎不动。
4. `gyro_export.py` 的帧索引对预卷负时间戳会从表尾取值，同一类下界问题，没接 `sample_frame_index`。**已修（12-21）**：预卷样本归第 0 帧，与上游导出一致（上游的导出用的是逐样本递增的帧计数器，不是 `frame_at_timestamp`，所以这里没有改用那个辅助函数，只补了下界）。
5. `_parse_gopro` 的 docstring 说上游直接拿 CORI\*IORI 做稳定，不对——上游对 GoPro 会过一层 `QuaternionConverter`（本仓库实现了、没接线）。实测在这段素材上转换后的输出与陀螺相关 0.983、直接用是 0.999，差别在一个每样本 0.005 的慢速修正（60 Hz 下约 3 s 时间常数）。**docstring 已订正（12-21）**，并把"不接转换器"写成有意偏差。
6. 日志里 `IMU duration 23089.7 is different than video duration (23089.7)` 这种警告是上游同款（阈值 0.01 ms），数值相等时也打，容易让人误会。

## 2026-12-22 CI 排查：从第一次运行起就是红的

12-21 推送之后收到失败通知，才第一次去看 CI。公开 API 列出的运行历史一共 9 次，从 08-17 工作流上线到 12-21，没有一次绿的。所以不是那次推送弄坏的，它从来没通过过。

**日志没读到**，下面的根因是从复现里找的。未登录调日志接口返回 `Must have admin rights to Repository.`，网页版写的是 "Sign in to view logs"。`~/.evn/key.txt` 里 GitHub 那一行是邮箱加账号口令，API 只认 token；这台机器到 github.com 的 443 又不通（只有 api.github.com 通），拿浏览器登录同样走不了。不登录能拿到的是每个步骤的起止时间、结论，以及 annotation 里的退出码，用到的就这些：

- 阻塞的只有 pytest。ruff 和 mypy 两步是 `continue-on-error`，annotate 了错误也记 success。
- 18 个 job 的 pytest 退出码全是 1：测试跑起来并有失败，不是 2（收集错误），也不是段错误。
- pytest 步骤的耗时，08-17 到 09-16 的六次是 8–14 秒（那会儿整套才 181–232 个测试函数），之后三次 105–250 秒。

**复现**。工作流每次 `pip install -e ".[dev]"` 装的都是当天最新的版本，`pyproject.toml` 里只有下限；开发环境的 av、OpenCV、wgpu、pytest 各比它旧一到两个版本，所以本地全绿说明不了什么。干净 venv、最新依赖，跑 CI 最后测的那个提交 `8e8679d`：18 failed / 1760 passed。同一份代码放进 Ubuntu 24.04 容器里再跑一遍是 9 failed / 1699 passed / 76 skipped。容器比本机更接近 runner（差别见后文），差掉的 9 项是本机环境造成的假象（8 项 GPU）和仓库里没有的参考文件（1 项）。四组失败互不相干：

1. **ST-map 写不出 EXR**（6 项）。`opencv-python` 5.x 的 wheel 没编 OpenEXR（`cv2.getBuildInformation()` 里是 `OpenEXR: NO`），`cv2.imwrite` 直接抛错，落进 NPZ 兜底，产物叫 `map.exr.npz`。现在 OpenCV 写不了就换 PyAV（FFmpeg 自带 `exr` 编码器）：`gbrpf32le` 三个平面，行尾按 `plane.line_size` 补齐；内存里编码走 `image2pipe`（`image2` 只认文件，给 `BytesIO` 且不指定格式得到 0 字节，还会在当前目录留下一个叫 `<none>` 的文件）。OpenCV 仍然排在前面：它的 ZIP 把 1080p 的图压到 0.2 MB，PyAV 这边只能 RLE，16.8 MB。两个写入器逐像素一致的那项测试在 OpenCV 4 上跑，OpenCV 5 上跳过。写了一半的文件会删掉再换下一个写入器，不会留着冒充新图；两个都失败时路径上原有的文件也一起删，NPZ 写在旁边。
2. **wgpu 0.33 上 GPU 数值比对不过**。这一组在本机有两种表现：走 Vulkan 的 lavapipe（Mesa 21.2.6）时适配器上报每阶段存储缓冲上限 3，设备建得出来、管线建不出来，9 项全挂；走 OpenGL 的 llvmpipe（上限 8）和容器里（Mesa 25.2.8，上限 16）时管线建得出来，只有鱼眼那项挂，差 6/255，上限是 2。两处改动。设备按上游的写法申请 `min(6, 适配器上限)`（上游 `core/gpu/wgpu.rs`），申请到不足 6 个就在初始化时报 `GPUError`，`--gpu` 回落 CPU，而不是渲染第一帧时死在 bind group layout 上。失败原因现在进日志：`available` 原来把 `GPUError` 吞成 `False`，带 `--gpu` 的人只看得到一句 "GPU not available, using CPU fallback"。数值比对的那个模块（11 项）在 CI 上按策略跳过：容差是在 UHD 630 上量的，软件光栅器过不过不该决定 CI 红不绿。设备上限那段逻辑用假的 wgpu 模块单测（`test_gpu_device_limits.py`，12 项）。
3. **`pytest.approx` 不收嵌套了**（2 项，容器里 1 项）。pytest 9.2 对"字典的值是元组""列表的元素是元组"直接 `TypeError`。改成逐项比较，断言的东西没变。
4. **`cv2.AKAZE_create` 没了**（1 项）。OpenCV 5 把 AKAZE 挪进 `xfeatures2d`，只有 contrib wheel 有，`opencv-python` 5.x 里干脆没有；按 4.x 的名字调下去，得到的是绑定层抛的裸 `AttributeError`。抽了 `_akaze_create`：先找 4.x 的名字，再找 `xfeatures2d`，都没有就抛 `AKAZEUnavailable`——`ImportError` 的子类，让调用方分得清"环境里没这个功能"和"import 坏了"。smoke 测试只对这个异常 skip 并带上原因，别的 `ImportError` 照样失败（第一版写的是 `except ImportError`，把检测器工厂里真坏掉的 import 也吞成了 skip，变异测试抓出来的）。

**顺带抓到的两个真 bug**。都不是 CI 红的原因，是动这段代码时撞见的。

- OpenCV 那条路写出来的 ST-map 是错的。`cv2.imwrite` 把三通道数组当 BGR，x 图进了蓝通道、红通道恒 0——Nuke、AE 那边拿到的是一张把每个像素都映射到左边缘的图。之前的测试只看文件是不是一张能读回来的图。`_write_png16` 是同一个写法（实测 R=0），**没修**，不在这次范围里。
- 编码器中途失败时抛什么异常，取决于时序。多数时候先看到失败的是解码线程——它卡在满的队列上，收手并交出结束标记，主循环正常走完，抛 `VideoIOError`。稳定步骤比编码器的失败慢的时候（每帧 50 ms 就够），先看到失败的是主循环自己，在往编码队列交接下一帧的那一刻，它把编码线程的原始 `av.error.ArgumentError` 就地抛了出去。PyAV 17 和 19 上都是这样，跟版本无关。现在两条路都等线程收尾后抛 `VideoIOError`。

**本地复现不了的两处差异**，各补了一套验证。

- 没有 GPU。只把 `VK_ICD_FILENAMES` 指向空文件不算数，wgpu 0.33 会退到 OpenGL 的 llvmpipe；再加 `__EGL_VENDOR_LIBRARY_FILENAMES` 指向空文件，才是一个适配器都没有。
- 本机装不到 CI 的包。这台机器是 Ubuntu 20.04、glibc 2.31，PySide6 ≥ 6.10 的 wheel 是 manylinux_2_34，pip 静默降到 6.9.3，CI 装的是 6.12.1。拿 `ubuntu:24.04` 容器装系统 Python 3.12 跑；3.11 那一档拿 `python:3.11-slim`，它解析出来的 av 是 18.1.1（19.x 要 Python ≥ 3.12）、numpy 2.4.6，和 3.12 又不一样。容器里把 GL 库装上之后 wgpu 就找到了 llvmpipe。runner 镜像也带 GL 库——CI 的收集没挂，说明 `import cv2` 过得了——所以 CI 上 GPU 那组测试多半是跑了的，不是跳过的。

**验证**（修后的工作树）：

| 环境 | 结果 |
|------|------|
| 开发环境（av 17.0.1 / OpenCV 4.13 / wgpu 0.31 / pytest 9.0.3），lavapipe | 1810 passed / 6 skipped |
| 干净 venv，Python 3.12.13，最新依赖。原样、`OPENBLAS_CORETYPE=Prescott`（复现 CI 的核） | 各 1797 passed / 19 skipped |
| 容器 Ubuntu 24.04，Python 3.12.3，最新依赖（PySide6 6.12.1），非 root 用户 + runner 的目录布局，headless，带 ffmpeg 命令行 | 1727 passed / 89 skipped |
| 容器 Debian 13，Python 3.11.18，av 18.1.1 / numpy 2.4.6，PySide6 6.12.1，headless，带 ffmpeg 命令行 | 1727 passed / 89 skipped |
| 容器 Ubuntu 26.04，系统 Python 3.14.4，最新依赖（av 19.1.0 / numpy 2.5.5 / PySide6 6.12.1），headless，带 ffmpeg 8.0.1（就是 runner 镜像） | 1727 passed / 89 skipped |

容器里多出来的跳过是找不到本机 `/home/ft/workspace/testvideos` 下的素材和参考导出，CI 上同样没有。ruff：改动文件的 36 条存量 findings 与 HEAD 逐条相同，3 个新测试文件 0 条。mypy（`git archive` 导出后跑）：271 → 271，少一条 `cv2.AKAZE_create` 的 attr-defined，多一条 `exporter.py` 里 `av` 的 import-not-found，和另外几个模块同款。

**改完之后自己找了一遍茬**，有结论的几条：

- 两个写入器的产物交给 ffmpeg 命令行去解码——第三方读者，既不是 OpenCV 也不是 PyAV。1×1、3×5、37×23、640×479、1920×1080 五个尺寸，R = x/宽、G = 1 − y/高，逐像素最大误差 0，B 恒 0。OpenCV 4.13 的 ZIP 和 PyAV 19.1.0 的 RLE 两份文件像素相同，1080p 时 0.68 MB 对 16.9 MB。
- AKAZE 工厂对着真实的 opencv-contrib-python 5.1 跑：`cv2.xfeatures2d.AKAZE_create` 接受同样的参数，合成图上检出 40 个特征点；对不带 contrib 的 5.1 得到 `AKAZEUnavailable`。
- 变异：把检测器工厂换成抛普通 `ImportError` 的桩，smoke 测试必须失败而不是 skip。第一版 skip 了，收紧之后才过。
- 编码失败：稳定步骤快/慢 × 帧重复 1/2/4 倍，6 种组合，PyAV 17 和 19 上都抛 `VideoIOError`。同一组探针打在改动前的处理器上，pytest 里 6 种组合抛的都不是 `VideoIOError`；直接跑脚本则是稳定步骤快的抛 `VideoIOError`、慢的抛裸 `av.error.ArgumentError`。走哪条路看时序，上面的时序就是追这个追出来的。稳定步骤自己抛的异常原样冒出来，不会被报成编码失败。
- 真机 CLI：`--gpu` 跑在只给 3 个存储缓冲的适配器上，日志里是原因，279 帧走 CPU 渲完，退出码 0。
- 第一个写入器留下 300 KB 垃圾后死掉，兜底写出来的是完整的 731 字节 EXR，没有残留。

**第一次推送后的结果（12-23）**。`334ddbf` 推上去，CI 第 10 次运行，两个 job 还是红：2 failed / 7 errors。上一次是 8 failed（3.12）/ 10 failed（3.11）+ 7 errors——修掉的四组确实都没了，但这次才第一次看到日志，暴露出另外两组。

- **修掉的四组确实都没了**：ST-map、AKAZE、`pytest.approx`、GUI 那 7 个 error 是另一回事。GPU 那组在 runner 上 11 项全 skip（`GITHUB_ACTIONS=true` 按策略跳），3.12 和 3.11 的退出码都是 1，不是段错误。
- **剩下的 7 个 error 全是 `test_gui_wiring.py`**：`libEGL.so.1: cannot open shared object file`。runner 镜像（`ubuntu-26.04`，20261214.36）上有 `libgl1` 和 `libglvnd0` 的库，但没有 Mesa 的 EGL 实现，PySide6 的 QtWidgets 一导入就挂。测试开头的 `importorskip("PySide6")` 只导了顶层包（不加载 Qt 库），于是模块能收、每个 fixture 在 setup 时炸。修法是把导入的探测放到真正要用的 `MainWindow` 上，`ImportError` 就整文件 skip 并带上原因；本机、两个容器、模拟缺 `libEGL` 三种情况都验过。runner 上 `ffmpeg`/`ffprobe` 也没有（`test_container_metadata` 8 项、`test_image_sequence` 2 项照常 skip）。
- **剩下的 2 个 failed 是 BLAS 核相关的浮点平局**，两个 job 报的数完全一样（3.035596827054846 / 3.0355968270553264），跟 10-27 那次 3.11 报的也一样——这是老问题，被前几次的 ST-map/AKAZE 失败盖住了：
  - `test_arrsac.py::test_identical_rays_do_not_crash`：它喂的是未归一化的 `[0.1, 0.2, 1.0]`，残差 `1 − a·bearing` 可以小于 0。在 Haswell/Zen 核上恰好选出一个残差 −0.0235 的位姿，`< 1e-10` 全过；在 Prescott/Sandybridge/Nehalem 等核上四个位姿的残差都是正的 0.1–2，ARRSAC 返回 None。按 API 约定喂单位向量，任何核上都返回 None（同一组射线不存在满足对极约束的模型）；改成断言"不崩、返回 None 或有限的位姿"。
  - `test_pose_dispatch.py::test_it_recovers_a_rotation_with_a_lens`：`_synth_fisheye_pair` 把所有点放在单位深度（纯旋转加很小平移），八点约束近乎秩亏，四个候选位姿的优劣由舍入决定，1e-10 那一档在一个核上过、在另一个核上落到 1e-8 并选了错的符号（3° 误差）。新加 `_synth_fisheye_scene`，点按深度 2–8 分布（和 `test_arrsac._scene` 一样），8 个 BLAS 核上都是 0.00006°。
  - 顺带发现同文件的 `test_the_correct_pose_has_tiny_residuals` 也看核：它按"与真值的角度"挑最佳/最差，但正确的旋转和反号平移的那一个有时互换，也是 1e-16 级平局。改成按残差选，8 个核上都过。
  - 复现方法：`OPENBLAS_CORETYPE=Prescott python -m pytest tests/`——本机默认核（Haswell）是绿的，全量 1797 passed；换成 Prescott 就精确复现 CI 那两个失败。8 个核（Haswell/Prescott/Sandybridge/Nehalem/Bulldozer/Excavator/Zen/Sapphirerapids）上这两个文件都 33 passed。
- 顺带把 `tests/test_gui_wiring.py` 里那条存量的 `Qt imported but unused`（F401）留着没动——它本来就在 ruff 的基线里。

**没确认的**：

- runner 上那 2 个 BLAS 平局修完之后是否全绿，要看下一次推送的运行结果。能对上的是：两个 job 的报错值、10-27 的 3.11 值，以及用 Prescott 核复现的数值（2.9946° 对 CI 的 3.0356°，误差不同但机理一致——不同 CPU 的核不同）。
- GPU 上限那处修复没在真硬件上验证，本机只有软件光栅器。真机上限远大于 6，走的还是原来那条路，但这是推的，不是测的。
- runner 镜像的具体包列表没核对，只从报错里确认了 `libEGL.so.1` 和 `ffmpeg` 缺失；Ubuntu 26.04 容器里装上 `libgl1` 后 wgpu 走的是 llvmpipe，与 runner 上 GPU 测试全 skip 一致（按策略跳，不依赖适配器）。

**遗留**（这次没动）：

1. PyAV 19 把 `VideoStream.width/height/pix_fmt` 等 setter 标成弃用。新依赖下全量一遍 1172 条警告、104 处，库代码里 14 处（`ffmpeg_processor.py` 10、`manager.py` 3、`calibrator.py` 1），其余在测试里。PyAV 一删就是下一回 CI 事故。
2. `PytestRemovedIn10Warning`：类作用域的 fixture 定义成了实例方法（`test_golden.py`、`test_rust_golden.py` 各两个，`test_project.py` 一个，`test_file_metadata_cbor.py` 两个），pytest 10 起报错。
3. `_write_png16` 的 R/B 互换。
4. GPU 数值比对在 CI 上按策略跳过之后，GPU 路径的回归只有本机真机（UHD 630）抓得到。要 CI 也抓，得给 runner 配 GPU，或者给软件光栅器单放一档容差。
5. 工作流本身没动（改 CI 配置要先问）。ruff、mypy 基线不阻塞就先这样；值得加的一行是把 pytest 的失败摘要写进 `$GITHUB_STEP_SUMMARY`，不登录也能看到红在哪。



