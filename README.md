# RM27 Sim — 獨立仿真工作區

## Current ownership (2026-11-13)

後續飛機模型、場地、道具、碰撞幾何、重量／慣量資料與場景資產選擇，
統一由 **`rm27_sim` 維護**；`rm27_non_rl` 與 `rm27_RL` 透過共用介面和設定使用，
不各自維護一份最新模型或地圖。既有外部 MJCF 資產倉庫仍可作為登記依賴；
此職責約定不會自動搬移資產或改寫歷史基線。

This checkout is `components/rm27_sim`. It owns native physics, scenes,
synthetic sensing, collision scoring and replay. Traditional planning,
guidance, estimation and recovery belong to
[`../rm27_non_rl`](../rm27_non_rl/README.md), formally **RM27 Non-RL**.
`../rm27_RL` retains its existing responsibilities. Old `rm_uav_mujoco` paths
and explicit ASM2 module entries are compatibility aliases for historical
evidence and callers. Install local source packages as described in the
Non-RL README; shared Sim can be imported without Non-RL, while legacy
research/M3 entries require it. Historical commands and experiment results
below retain their original scope. Installation is qualified for editable
source checkouts; portable wheels and packaged scene/config assets remain
unqualified.

## PDF-aligned current scope (2026-10-30)

Research source: `RM27 无人机组开发文档 (2).pdf`, SHA-256
`d4526f85248623ada0a7c64e120184c8b6838dae215593ea034ee6e8825c437e`.
The current research goal is for a UAV to identify a fixed target armor plate
through vision, then make controlled contact with a designated underside pad at a
prescribed attitude relative to the plate. The mission includes separation,
recovery of stable flight and state estimation, and visual reacquisition for
repeated contact in one sortie.
As of 2026-11-11, RK3576 is the sole active RM27 onboard platform.
M3C is retired from development and deployment; its source, data, and validation
records remain historical references. Platform acceptance requires RK3576 evidence.
Return-to-dock and precision landing below belong to historical baselines, not the
new season's mandatory deliverables. Traditional/RL allocation remains a research
choice. Detailed algorithms/hardware tasks are scheduled separately by the user.

Component responsibility: Shared Physics, scene composition, synthetic sensing,
continuous native execution, engineering scoring and replay. The 2026-10-30
interface batch below exercised synthetic VehicleEstimate and CTBR proxy
reception only. Later recorded native/SITL experiments have their own model,
source and acceptance boundaries; their actual scope is stated in the relevant
sections below. New experiments require their corresponding task authorization.

Integration source when in the parent checkout: [../../docs/INTEGRATION.md](../../docs/INTEGRATION.md). The local `interface_worker.py` is a JSONL test endpoint; it does not qualify the underlying estimator/controller.

## Local cross-process interface contract

Run `python -u -m interface_worker` from this repository's root using its isolated
Python environment. Input/output is one JSON object per line; stderr is diagnostic.
Envelope: `version: 1`, `source: coordinator`, increasing integer `seq`,
`input_kind: synthetic`, `kind`, and object `payload`. `kind: hello`, payload `{}`
returns actual loaded source paths and dependency versions. Replies echo kind/seq,
identify this component, and contain `ok` with payload or typed error. Other input
provenance labels are intentionally refused by this synthetic acceptance endpoint.
The application schema below is owned by this repo; JSONL is not the final vehicle bus.

`kind: state` validates/serializes native `VehicleEstimate`: position/velocity in
world NWU (m, m/s), body-to-world rotation (3×3), omega_body in FLU (rad/s),
timestamp (simulation seconds) and source. `kind: ctbr` receives four action values
[collective N, FLU roll/pitch/yaw rad/s], explicit frame/units, maximum_collective_N,
and proxy mapping (omega, inertia, arm_m, yaw_coefficient_m, rate_gain). It uses
native `RateThrust`, `motor_mixer` and `apply_proxy`, returning motors_N and saturation.
No physics step is performed. This profile uses MuJoCo 3.17.0 with the existing
Physics package installed without resolving its historical 3.12 dependency; this
proves only the exercised data/control mapping, not engine equivalence.


完整任務仿真在**本 repo** 開發與執行。`rm27_sim/` 提供場景組合、任務執行、
SITL 橋接和回放；`packages/physics/` 提供共用 Physics；RL 訓練留在獨立 `rm27_RL`。
以下既有 Pygame/M0–M3 baseline 仍保留，與新的任務 CLI 是不同入口。

## 版本、入口與驗證範圍

本 repo 的 GitHub 名稱是 `shiuhou/rm27_sim`；整合工作區仍使用
`components/rm_uav_mujoco/` 作本地資料夾名稱。獨立下載不需要父倉庫：

```bash
git clone --branch main https://github.com/shiuhou/rm27_sim.git
cd rm27_sim
```

請在已安裝本版本依賴的獨立 Python 環境中執行下列命令。新機器仍需另外取得並
登記所需資產；clone 不包含本地 `.local/assets.json`、CAD、錄製或飛控二進位。

| 入口 | 提供什麼 | 結果不能代替什麼 |
|---|---|---|
| Pygame + M0–M3 | 既有通用機體、控制／估計與任務 benchmark | Ver2 完整場地任務或真機資格 |
| `python -m rm27_sim` | 場景、任務、ArduPilot SITL、viewer／回放 | PX4 或真實 VIO 已整合的證據 |
| `packages/physics/` | RL 和研究可消費的共用物理套件 | RL 的 reward、訓練或 policy 本身 |

README 的命令以本分支實作為準。可動基地與 impact 的後續工作另見
[PR #2](https://github.com/shiuhou/rm27_sim/pull/2) 和
[PR #3](https://github.com/shiuhou/rm27_sim/pull/3)；本地研究分支／未提交結果
不會自動出現在 main。不要用局部試驗台成功推論新完整場地的接觸、恢復、返航與落庫。
## 目前開發場地

`configs/field.json` 是目前場地的唯一選擇，指向
`rmuc2027_moving_base_mjcf/model.xml`，並驗證 manifest 與全部 runtime hashes。
`build-dock` 預設使用 `configs/scene_v2.json`：四架 150 g Ver2 加入新場地的
負 XY 機庫，重用既有機庫與碰撞。滑台預設保持中央，不會自動隨機移動。
`view`、Pygame 標靶展示和 mjviser 標靶展示省略場景參數時都使用此場地。

```bash
python -m rm27_sim view
python -m rm27_sim build-dock --output artifacts/my-current-scene
python -m rm27_sim.integration.check_scene artifacts/my-current-scene/scene.xml
python -m rm27_sim.simulation.base_rail --speed 0.30
# 另裝 requirements-base-rail-browser.txt 後：
python -m rm27_sim.simulation.base_rail_browser --target-speed 0.30
```

目前開發環境以 MuJoCo 3.17.0 驗證；請用獨立環境，保留歷史回放的原環境。
`.local/assets.json` 中的 `mjcf` 定位目前資產庫；`field` 仍是歷史 2026 資產登記，
不會把歷史路徑偷偷轉向新地圖。`configs/scene.json`、原始生成器 `base_rail.json`、
舊 isolated 場景、G1、存檔、既有 RL 訓練設定與 checkpoint 保留原圖。
明確指定 `--scene`／`--config` 的呼叫仍使用該輸入；舊錄製不會被重建或覆寫。

全場進場實驗預設也讀取上述新地圖與 `configs/base_target.json`；基地下斜裝甲固定，
`marker_center_m` 是滑台在中央時的位置。新場地的飛行路線、SITL 與視覺控制須重新驗收，
歷史任務成功不能直接沿用。新增自由度已用命名索引處理，飛控僅寫入自己的馬達。

## 從這裡開始

### 已抽取的 2027 基地、機庫與飛機測試仿真場景

**本專案已有一份從完整 2027 場地抽取的測試仿真場景**，本機位置為
[`artifacts/2027-base-dock-ready/`](artifacts/2027-base-dock-ready/)。
它包含基地、機庫／停放托盤、四架 Ver2 飛機及所選碰撞幾何，供局部影像、
回放及仿真整合測試使用；抽取範圍、刪除項目與新增測試地板見下文。
這份產物是來源版本 `d9439a97cee80baba9d13a1de9882f2d8095fca5` 的固定快照，
不是完整場地，也不會自動跟隨目前開發場地或新版機庫更新。

其他倉庫可唯讀引用此目錄的 `scene.xml`；複製取用時須保留整個 `assets/`
及 [`summary.json`](artifacts/2027-base-dock-ready/summary.json)，其中記錄來源、
SHA-256、抽取設定、驗證與限制。`scene.mjb` 是 MuJoCo 3.12.0 快取，
其他版本應從 XML 重新編譯。此目錄屬 Git 忽略的本機產物，clone 不會附帶；
目前尚未建立版本化的共用資產發布入口，其他機器須另行取得產物或依下列命令重建，
重建前仍須核對設定所指向的來源版本。

```bash
MUJOCO_GL=egl python -m rm27_sim extract-base-dock \
  --config configs/field_subset.json \
  --output artifacts/my-base-dock-aircraft --preview
python -m rm27_sim view artifacts/my-base-dock-aircraft/scene.mjb
```

使用新的輸出目錄。此命令先核對 `configs/field.json` 的 145 項來源 hash，
抽取目前 2027 的 +X 藍方基地、中央機庫結構與兩個原生托盤，保留世界座標、
所選碰撞參數、完整視覺網格及基地滑台。外部資產按原始位元組複製到輸出的
`assets/`；`scene.xml` 可離開原資產目錄載入，`scene.mjb` 供相同 MuJoCo 版本快速載入。
其餘場地移除；跨選取區域邊界的碰撞幾何整件省略並計數，另加 z=−0.31 m
平面測試地板。沒有切割三角形、減面或混用舊 2026 模型。

直接重用已存在的 150 g Ver2 CAD／動力模型，四架飛機對齊負 XY 托盤的槽位。
`parked` keyframe 是四機停放參考；預設 `mission_start` 讓 1 號機位於槽位地板上方
2 m（世界 z=3.76 m），其餘三機仍停放，初始速度、馬達命令及馬達狀態為零。
這是仿真初始條件，省略庫內起飛；未接入控制時仍受重力作用，不代表已實現空中懸停。
`--preview` 保存 overview/base/dock/parking/airborne 五張實際渲染 PNG。

本次配置沿用紅方飛機、+X 藍方基地。原始兩個 H 邊框都是藍色，兩個托盤都是灰色，
**原檔未確立機庫的隊伍歸屬**；負 XY 停放處的紅方指定只屬仿真設定，沒有把顏色或
舊版地圖的隊伍方位當成已核實規則。原資產不重新上色。Ver2 的質量來源與未標定
慣性／推力等限制仍見 `configs/drone_v2.json`，此場景不等於新 RK3576 機體認證。

本機已生成 `artifacts/2027-base-dock-ready/`：Python 3.12.3／MuJoCo 3.12.0／EGL，
實際編譯 95.54 s、含五張預覽總計 102.65 s，MJB 約 380.48 MiB。
29,101 個編譯幾何中，28,084 個來源幾何及 10 個原生 site 與完整場地逐項完全一致；
42 個複製資產與全部來源 hash 通過。兩個 keyframe 初始碰撞、速度和致動器輸出均為零。
相關 camera／hover／field／workspace 回歸 92 PASS、2 個環境 SKIP、2 個目標／接近案例排除。
此結果只涵蓋模型、載入與實際渲染；新空中初始狀態的飛行及影像→航向控制為 NOT_RUN。
預先生成的 MJB 請用上述相同 MuJoCo 版本載入；不同版本從 `scene.xml` 重新編譯。

```bash
cd /home/shiuhou/Projects/rm27_drones/components/rm_uav_mujoco
/home/shiuhou/venvs/mujoco/bin/python -m rm27_sim --help
```

新機器請建立 Python 環境，安裝 `requirements-simulation.txt`。完整源碼 checkout
可直接 `python -m rm27_sim`，不需安裝或載入父倉庫、RL、Gymnasium 或 Torch。
若主機設了其他軟體的 `PYTHONHOME`／`PYTHONPATH`，先 unset 再執行。

大型 CAD、場地、MJCF 和歷史錄製不複製入 Git。用本機實際資產目錄登記：

```bash
python -m rm27_sim configure-assets --field /path/to/rmuc2026_battlefield_mjcf --cad /path/to/cad_raw --mjcf /path/to/rm_mjcf --recordings /path/to/recordings --ardupilot /path/to/ardupilot
```

只需提供要用的資產；回放不需要 ArduPilot，建構場景也不需要 RL。資產設定保存於
忽略的 `.local/assets.json`，可以用 `RM27_SIM_ASSET_CONFIG` 指定另一份設定。
目前場地驗證 manifest 與 runtime hashes；明確選擇歷史設定時仍執行原 commit／CAD 檢查。
本機已登記目前資產位置。分開 clone 時請登記新機器的路徑，程式不會搜尋父倉庫。

```bash
# 新場地與機庫，預設 150 g Ver2；歷史 180 g 場景請明確選 --config configs/scene.json
python -m rm27_sim build-dock --output artifacts/my-scene
python -m rm27_sim view artifacts/my-scene/scene.xml

# 既有單機 SITL 起飛／懸停／返回機庫降落；--view 開啟觀察視窗
python -m rm27_sim micro-flight artifacts/my-scene/scene.xml --output artifacts/my-flight --instance 68 --view

# 原 Teacher 完整場地第一視角；INPUT 必須是既有錄製目錄
python -m rm27_sim replay /path/to/recordings/teacher-return-01/balanced --camera fpv --speed 1 --loop
MUJOCO_GL=egl python -m rm27_sim render-replay /path/to/recordings/teacher-return-01/balanced --output artifacts/my-fpv
```

`route-flight` 保留既有完整路線任務入口，需要匹配場景雜湊的走廊 audit 和 mission
配置；詳細參數用 `python -m rm27_sim route-flight --help`。此次只遷移實作，沒有新增
PX4/VIO 整合、改變路線控制或把動畫當成閉環驗證。既有 `micro-flight` 使用 ArduPilot；
新增的 PX4 固定懸停與被動相機入口如下。

輸出目錄每次必須是新目錄。原錄製和二進位模型保留原位；MJB 回放需要相容的
MuJoCo 版本。舊 `rm27` 命令只是相容轉接，今後仿真程式請改本 repo 的 `rm27_sim/`。

### 2027 場地原始相機資料錄製與回放

`record-camera` 直接讀取 `configs/field.json` 選定且通過雜湊驗證的完整 2027 場地。
只建立私人模型與渲染狀態，場地資產唯讀；物體維持初始化姿態，不執行物理步進或飛行控制。
獨立 checkout 先用 `configure-assets --mjcf` 登記目前資產庫，並在執行 Sim 的同一個
Python 環境安裝已驗證的 `rm27-tracking` 0.3.0 wheel；此依賴僅在新命令執行時載入。

```bash
python -m rm27_sim configure-assets --mjcf /path/to/rm_mjcf
python -m pip install --no-deps /path/to/rm27_tracking-0.3.0-py3-none-any.whl
MUJOCO_GL=egl python -m rm27_sim record-camera \
  --config configs/camera_recording.json --output artifacts/camera-recording-001
```

預設 640×480、30 FPS、300 幀，payload 上限 512 MiB。10 秒排程中，相機看向模型
場景中心，距離為 extent 的 1.5 倍、俯視角 −30°，方位角由 135° 線性朝 165° 變化；
採樣時間為 `[0, 10)` 秒。這些是資料鏈測試設定，不代表實際鏡頭或飛機安裝參數。
本機相機資料鏈的執行環境為 MuJoCo 3.12.0；上文開發場地及
`requirements-simulation.txt` 的 3.17.0 profile 另列，不能據此宣稱兩個版本已同等驗收。

每個新輸出目錄包含 `recording/manifest.json`、`frames.jsonl`、append-only `payload.bin`，
保存同步寫入的原始 `RGB3`、逐幀雜湊、相機姿態與來源版本；另有
`first.png`、`middle.png`、`last.png` 和 `summary.json`。原始檔案位於 `recording/` 內，
預覽與摘要位於輸出目錄根層。仿真排程時間、主機渲染邊界與新回放接收時間分開保存，
`source_kind=simulation`；它們不是曝光時間。容量不足或寫入／渲染失敗保留不完整證據，
一般回放會拒絕不完整錄製；只有明確指定 `--allow-incomplete` 才驗證並讀取完整前綴。

沿用通用套件的解碼、預處理、bounded queue 與統計；以下命令都使用同一個 Python，
不依賴 wheel 命令是否在 shell 的 PATH。各輸出目錄必須是尚不存在的新目錄：

```bash
python -m rm27_tracking.replay artifacts/camera-recording-001/recording/manifest.json \
  --out artifacts/camera-replay-001
python -m rm27_tracking.benchmark \
  --input artifacts/camera-recording-001/recording/manifest.json \
  --out artifacts/camera-benchmark-pass1 --fps 30 --complete
python -m rm27_tracking.benchmark \
  --input artifacts/camera-recording-001/recording/manifest.json \
  --out artifacts/camera-benchmark-pass2 --fps 30 --complete
python -m rm27_tracking.benchmark \
  --input artifacts/camera-recording-001/recording/manifest.json \
  --out artifacts/camera-benchmark-paced --fps 30 --seconds 60 --paced
```

benchmark 沿用 320×240 灰階預處理。比較兩次完整 pass 的處理幀數與
`processed_frames_sha256`；效能、P50/P95/P99、CPU、RSS、queue depth 與 drops
見各 benchmark 的 `run/summary.json`。60 秒測試循環讀取同一份錄製，以主機時間 pacing，
不推斷曝光延遲或實體相機丟幀；主機數字不代表 RK3576 效能。

本機基線（2026-11-02，America/New_York）：Python 3.12.3、MuJoCo 3.12.0、
OpenCV 5.0.0、NumPy 2.5.1、rm27-tracking 0.3.0；EGL / RTX 5060 Ti /
NVIDIA 580.196.07。驗證 wheel SHA-256 為
`3aa6915dc342858007dcd1b81511e1b795557438e744fbad27e9624ec0b45a65`。
實際錄製在 `artifacts/camera-recording-002/`：300 幀、276,480,000 bytes，
逐幀確認原始 RGB → 回放 BGR 完全相等，三張 PNG 與對應像素一致；
序號、仿真時間與原始 metadata 保留。場地來源 `d9439a97`，全部 145 項 runtime
hash 前後通過，未修改場景資產；程式與設定的完整 hash 見錄製摘要。

| 主機測試 | 影格數／吞吐 | P50 / P95 / P99（ms） |
|---|---|---|
| RGB 錄製，含同步寫入 | 300 / 90.59 FPS | render 9.261 / 9.539 / 9.825 |
| 完整回放 pass 1 | 300 / 1,561.44 FPS | preprocess + process 0.097 / 0.109 / 0.134 |
| 完整回放 pass 2 | 300 / 1,598.11 FPS | preprocess + process 0.097 / 0.103 / 0.112 |
| 60 秒、30 FPS paced 循環 | 1,801 / 30.02 FPS | preprocess + process 0.160 / 0.251 / 0.327 |

兩次完整 pass 的有序處理像素 SHA-256 均為
`6e97e079279a7ba00775a7a547347e48f6b21fecd7427aa730001534904dfa4a`。
回放 CPU 分別約 131.62%、131.83%、3.32%（100% 為一個核心）；queue drops 均為 0，
paced queue high-water 1 / capacity 2。paced RSS 首末增加 221,184 bytes，
10 秒後介於 56,770,560–56,786,944 bytes；這是短時觀察，不是長期穩定性保證。
各 pass 的輸入 hash、版本、設定、逐階段統計及資源樣本位於上述命令的輸出目錄。

完整場地模型載入耗時 382.21 秒，逐幀錄製 3.31 秒，整個命令 388.45 秒；
渲染程序 RSS 高水位約 4.07 GiB。錄製 FPS 不包含昂貴的模型載入，不能當作
端到端啟動效能。此場景預設顯示 253 個 visual geoms；其餘透明 group-3 碰撞幾何
不渲染，沒有因 Renderer 容量而截斷。

回歸命令：

```bash
MUJOCO_GL=egl PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_camera_recording.py tests/test_sim_workspace.py tests/test_field_migration.py
```

32 passed、4 skipped；4 項既有完整飛行場景檢查未設定 `RM27_CURRENT_FIELD_SCENE`，
標記 NOT_RUN，不計入 camera-data 通過數。已安裝通用影像 wheel 的 62 項既有測試通過。

共用真實影片另沿用 [data/shared_vision/README.md](data/shared_vision/README.md) 的
encoded-video catalog，先核對 SHA-256，再把 MP4 傳給同一回放入口；不要把該 catalog
當作 original-payload manifest。輸出留在 `artifacts/shared-video-regression/`，
`rm27-real-camera-exposure-01` 的 clip01–04 各兩次 60 幀，共 480 幀，
全部通過前後 SHA 核對、首幀 native 像素 hash 與兩次處理摘要一致性，queue drops 0。
`config.json` 和 `verification.json` 保留設定、影片 ID、hash、版本與實際命令。
曝光集合為 1500／2500／2500／3000 μs、LCG、1×，逐檔曝光仍未知；
沒有同步 IMU 或匹配標定，僅驗證主機解碼與前處理資料鏈，不是 VIO 或實機驗收。

### PX4 SITL 定點懸停與機載相機

`px4-camera-hover` 在同一份雜湊核對的完整 2027 場地加入 Ver2 與固定機載視角，
啟動本機 PX4 SITL，依序起飛、固定位置連續懸停至少 5 秒、正常 LAND、自動停轉。
起飛前必須核對全部期望參數讀回與導航狀態；另以物理真值獨立評分。
相機只觀察，不向控制器輸出資料。EKF2 融合由仿真真值產生的合成 ODOMETRY；
這項實驗不是 VIO、綠燈導引或真機飛行驗收。

先在同一環境安裝 PX4 元件的最小通用 bridge wheel、上節驗證的 tracking wheel
及 `pyulog==1.2.4`。PX4 wheel 的建置方法見該元件 README；不安裝整個父倉的 `rm27`。
必須明確提供已建置的乾淨 PX4 v1.17.0 checkout，commit
`d6f12ad1c4f70ad3230afd7d86e971421e02fef4`，含 `build/px4_sitl_default/bin/px4`
和對應 `etc`；缺少依賴或來源不符時停止。

```bash
python -m pip install --no-deps /path/to/rm27_px4_sitl-0.1.0-py3-none-any.whl
python -m pip install pyulog==1.2.4
MUJOCO_GL=egl python -m rm27_sim px4-camera-hover \
  --config configs/px4_camera_hover.json \
  --firmware-source /path/to/PX4-Autopilot \
  --output artifacts/sitl-camera-new --instance 75
```

預設機庫 slot 原點上方 0.6 m，640×480 RGB、仿真 10 FPS，最多 550 幀／512 MiB payload，
任務最多 55 秒仿真時間／180 秒執行時間（不含場景編譯）。正常 LAND／自動停轉
最多 30 秒，包含原 profile 的 0.05 m/s 低空下降及接地後推力減小／降落偵測時間。
相機安裝與 70° 垂直 FOV
是軟體測試設定；不是 OS04A10、實物外參或測量標定。
只使用 loopback SITL sockets，不連實體飛控。只有一架起飛，其他機體不受控制。

輸出包含 `scene/scene.xml`、與 MuJoCo 版本綁定的 `scene.mjb` 及雜湊、
`flight/frames.jsonl`（最多 50 Hz）、PX4 參數／ULog、
`flight/camera/recording/` 原始同步 RGB3，以及首／懸停／末張 PNG。
`replay/` 由已安裝的共用 runner 產生 320×240 灰階處理與有界佇列統計。
頂層 `summary.json` 只有在正常落地停轉、ULog 確認合成定位融合、相機完成、
每幀回放與來源前後核對全部通過時才標為 PASS；失敗保留未完成摘要與完整錄製前綴。
仿真狀態時間、主機 render 邊界和新回放 receipt 分開保存，不相減當作曝光延遲。

2026-11-02（America/New_York）本機完整命令 **PASS**，證據位於
`artifacts/sitl-camera-003/summary.json`；Python 3.12.3、MuJoCo 3.12.0、
PX4 v1.17.0、EGL / RTX 5060 Ti，其他版本與來源 hash 留於摘要。
全部 73 項期望參數在解鎖前讀回相符，145 項場地 runtime hash 前後不變。

| 實測項目 | 結果 |
|---|---|
| 固定位置連續懸停 | 5.004 秒；物理真值最大 XY 誤差 6.13 mm、高度誤差 80.41 mm、速度 0.03460 m/s、傾角 0.2078° |
| 正常 LAND 與停轉 | 21.376 秒請求 LAND，45.676 秒確認自動停轉，46.676 秒完成接地／零輸出檢查；沒有強制 disarm |
| 原始相機錄製 | 467 幀、430,387,200 bytes；RGB3 640×480、10 Hz 仿真排程，0 漏槽 |
| render P50 / P95 / P99 | 10.423 / 57.890 / 57.890 ms；含同機平行驗證的本次負載，不是隔離效能比較 |
| 完整回放兩次 | 各 467 幀、1,712.41 / 1,749.65 FPS；queue drops 0、high-water 1 / capacity 2 |
| 回放 preprocess + process P50 / P95 / P99 | 第一次 0.097 / 0.186 / 0.204 ms；第二次 0.094 / 0.106 / 0.134 ms |

所有錄製幀均核對原始 RGB→回放 BGR 逐值相等，首／懸停／末 PNG 與對應幀相等；
完整序號、原始時間、來源、相機姿態與五個任務階段保留。
另以 123 ns 與 9×10¹⁸ ns 兩個回放主機 epoch 驗證原始時間不被改寫。
兩次回放的有序處理像素 SHA-256 均為
`8efece2ddca3f3b256bbc2bf222b0bcd18c9488550cea71cd3c22180c08d97f1`。
`replay/`、`replay-second/` 包含逐階段統計與 CPU／RSS：CPU 約 142.79% / 137.32%
（100% 為一核心）；第二次獨立回放的 RSS 樣本為 63,934,464 bytes。
每次回放不足一秒，只有一個 RSS 樣本，不能宣稱持續穩定性；第一次回放與場景共用程序，
其約 3.82 GB RSS 也不能當作影像套件的獨立需求。較長的有界回放結果見上節。
場景編譯 369.51 秒、飛行執行 89.41 秒，整個命令 460.81 秒；不得省略啟動代價。
ULog 摘要的 `duration_s` 是選取 estimator topic 的時間跨度，並非完整檔案跨度。

另一次使用同 hash MJB 的獨立固定懸停／LAND 驗證亦通過
（`artifacts/sitl-camera-cache-check/summary.json`）；不要求兩次非同步閉環飛行逐位元相同。
前兩次嘗試因應用程式的起飛／降落時間預算不足而 FAIL，失敗摘要與 ULog 保留；
改為分別計算解鎖→實際離地、離地→穩定時間，並把總預算由 45 增為 55 秒、
LAND 由 20 增為 30 秒。懸停門檻與 PX4 參數未放寬；這不代表降落變快。

此視角被原生機庫支柱部分遮擋；顯示 aircraft group 5 同時會顯示原本隱藏的碰撞代理。
它是相機資料鏈測試輸入，不代表實際鏡頭成像、安裝可視性或光學效果；碰撞物理未改變。
未執行視覺導航、硬體相機、RK3576 runtime 或實機驗收。

新增／受影響的安全範圍回歸：

```bash
MUJOCO_GL=egl PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_camera_recording.py tests/test_onboard_camera.py tests/test_px4_hover.py \
  tests/test_field_migration.py tests/test_sim_workspace.py -k 'not target and not approach'
```

64 passed、2 skipped、2 deselected；批次未給 `RM27_CURRENT_FIELD_SCENE`，跳過兩項完整場景檢查，
其中 MicroPlant rail 隔離另以此次真實 MJB 執行為 1 passed，完整場地初始姿態比較仍 NOT_RUN；
目標／接近案例排除。
通用 M0–M3／控制器／協定／UDP 回歸 104 passed，已安裝 tracking wheel 於 checkout 外
執行既有 62 tests passed。以上不等於完整倉庫或硬體全部通過；本輪沒有 commit／push。

### 實際 RGB → M3C 辨識 → PX4 航向與非接觸停距

本節保留 M3C 衍生 C++ 辨識器與 PX4 SITL 的歷史試驗；M3C 已停止開發與部署。
現行 RK3576 辨識入口在 [Tracking RK3576](../rm27_tracking_rk3576/README.md)，
以下結果不構成 RK3576 平台驗收。

`visual-heading` 重用上述相機／錄製／PX4 lifecycle。原始 `dart_rgb_stream`
處理同一份 RGB，只有新鮮、來源一致、已確認的當幀 `pixel_measurement` 可以更新航向。
相機是軟體設定的 640×480、70° vertical FOV、10 Hz；不是 OS04A10 標定。
PX4 負責姿態、角速度、混控與四顆馬達；Sim 只發位置／yaw setpoint。

#### 真機影片：離線航向指令診斷（2026-11-04）

2026-11-04（America/New_York）完成四段真機影片的**離線航向指令診斷 PASS**。
`replay-heading-commands` 消費已驗證的原始 C++ `pixel_measurement` JSONL，
重用本節 `pixel_heading` 與 `rate_limited_yaw`，逐幀寫入 `commands.jsonl`。
原片、辨識設定、23 個原程式／binary／header 雜湊及有序辨識摘要均核對；
沒有重新編碼、修改辨識器或重跑另一套 detector。

| 影片 | 指令紀錄 | 新鮮確認像素 | 忽略預測更新 | 無觀測／過期時保持 |
|---|---:|---:|---:|---:|
| clip01 | 5,505 | 3,604 | 126 | 1,096 |
| clip02 | 17,987 | 11,866 | 375 | 4,207 |
| clip03 | 10,079 | 8,852 | 167 | 495 |
| clip04 | 11,891 | 8,716 | 341 | 2,001 |

檢查全部 45,462 筆：有限且有界的 yaw、影格／名義時間順序、左右方向、
30°/s 限速、不得超越本次航向參考、確認像素以外不更新觀測、0.3 秒到期後保持。
未到期的上一筆參考可繼續限速收斂，因此「忽略預測更新」不代表該幀必然停止改變 yaw。
每片完整重跑，指令檔逐位元摘要一致。輸出只約 25.78 MB，逐行處理，不積存影片。
這項診斷不量測識別準確率；人工標註仍缺，三個具體可見漏識別案例見
[M3C 共享影片回歸](../../rm27/perception/vision/rm27_tracking_m3c/README.md#shared-real-camera-test-videos)。

設定 [real_video_heading_diagnostic.json](configs/real_video_heading_diagnostic.json) 明確宣告**數值測試假設**：
fx=fy=1344 px、中心主點、零畸變，沿用辨識測試的 normalization；
前向水平相機及固定單位參考姿態。對應 vertical FOV 約 31.575°，不是本節仿真 70°，
亦不是實體標定。每幀沿用相同參考姿態，絕不把輸出指令當作影片中飛機的實測姿態。
yaw 單位為 rad，在假設的 local NED 中順時針為正；右像素為正、左像素為負。
時間僅是 round(frame/FPS)，不能用它證明物理資料新鮮度或相機到飛控延遲。
所有輸出保留 `encoded_video`／`nominal_video` 來源與原始無效來源標記，
`diagnostic_only=true`、`safe_for_control=false`。**有條件的軟體計算通過，
實際飛機指令正確性 NOT_RUN**；缺少匹配標定／安裝姿態與同步飛機姿態。
本命令只寫檔案，沒有 PX4 transport、固件、硬體操作或閉環飛行。

單片可重現命令（輸出目錄必須不存在）：

```bash
python -m rm27_sim replay-heading-commands \
  --manifest data/shared_vision/real_camera_exposure/manifest.json --clip-id clip01 \
  --detections /home/shiuhou/Projects/rm27_drones/rm27/perception/vision/rm27_tracking_m3c/artifacts/shared-real-green-replay/clip01/detections.jsonl \
  --config configs/real_video_heading_diagnostic.json \
  --output artifacts/clip01-heading-new
```

[四片驗證摘要](artifacts/shared-real-heading-commands/summary.json) 保存四片驗證結果及完整
來源鏈（原 detector run/config/source、原片及 JSONL hash），各片目錄含指令及設定摘要。
指令檔：[clip01](artifacts/shared-real-heading-commands/clip01/commands.jsonl)、
[clip02](artifacts/shared-real-heading-commands/clip02/commands.jsonl)、
[clip03](artifacts/shared-real-heading-commands/clip03/commands.jsonl)、
[clip04](artifacts/shared-real-heading-commands/clip04/commands.jsonl)。
這些 artifacts 僅存在本機、未納入 Git；獨立 clone 需要原始資料及上述命令重新產生。
本機完整驗證入口為 `.agents/runs/sitl-camera/check_real_heading_commands.py`；
它實際執行上述 CLI、檢查來源鏈、以固定水平參考的獨立解析公式核對方向／限制，
並做第二次完整回放。再次執行前需選新的 `OUTPUT`，不覆蓋既有證據。

歷史 `artifacts/shared-real-command-admission/summary.json` 仍保留：
舊仿真來源接口拒絕全部真片及四張實際首幀的結果。該接口仍保持原契約，
未放寬來源檢查；當時沒有產生指令。現在的離線入口直接處理明確宣告來源的
辨識紀錄，因此不需要製造 `rgb_stream` 或把真片偽裝成仿真。

驗證：`tests/test_heading_commands.py` 與 `tests/test_visual_heading.py`
合計 110 passed；完整 Sim 回歸 428 passed、5 skipped（147.40 s，含既有 M0–M3
生產矩陣）。五項跳過屬未配置的選用場景／完整資產檢查，並非這次離線路徑。
新增測試涵蓋損毀／截斷／次序錯誤、容量與寫入失敗、6,000 行串流的有界記憶體、
未建立 transport；詳細命令及程式 hash 在既有
`.agents/runs/sitl-camera/affected-regression.json`。

#### 四段真片的追蹤／指令可視化

本機[播放頁](artifacts/shared-real-heading-visualization/index.html)包含
[clip01](artifacts/shared-real-heading-visualization/clip01/tracking_commands.mp4)、
[clip02](artifacts/shared-real-heading-visualization/clip02/tracking_commands.mp4)、
[clip03](artifacts/shared-real-heading-visualization/clip03/tracking_commands.mp4)、
[clip04](artifacts/shared-real-heading-visualization/clip04/tracking_commands.mp4)，
可原速／慢放。畫面疊加既有原生辨識及離線指令，不重新執行 detector 或 controller。
綠框表示當幀接受的確認觀測；琥珀表示沿用未過期觀測，仍可能限速改變航向；
虛線琥珀框是預測，不能當新觀測；灰色 HOLD 表示無有效參考，保持指令。
下方青線為假設相機／姿態下的目標方位參考，粉線為限速後航向輸出。
影片保留實際漏識別畫面，原片不按指令旋轉，曲線不是飛機實測響應。

四片完整時長約 30.600／99.933／56.000／66.067 秒。原始 45,462 筆
180 FPS 辨識／指令紀錄全部檢查對齊；展示每六幀取一幀，共 7,578 幀，
H.264、1280×800、30 FPS，末尾最多補足一個展示影格的時長。
原片及 JSONL 雜湊、12 張原生像素抽樣、展示狀態計數及四片完整媒體解碼 PASS；
來源／程式／編碼器身分及每片統計見
[可視化摘要](artifacts/shared-real-heading-visualization/summary.json)。
這次只新增可視化腳本與產物；上述 428 passed／5 skipped 是先前完整回歸，未重跑飛行。

重現時保留既有辨識／指令 artifacts，選擇新的輸出目錄；需要 Pillow、OpenCV
和支援 libx264 的 FFmpeg。此機使用獨立擷取的 imageio-ffmpeg 0.6.0／FFmpeg 7.0.2，
來源及 SHA-256 在 `artifacts/shared-real-heading-visualization-tools/source.json`，
未更動共用 Python 環境：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/shiuhou/venvs/mujoco/bin/python \
  .agents/runs/sitl-camera/render_real_heading_video.py \
  --ffmpeg artifacts/shared-real-heading-visualization-tools/ffmpeg \
  --output artifacts/shared-real-heading-visualization-new
```

#### MuJoCo RGB／PX4 SITL 執行

先在 RK3576 Tracking 元件建置 host tools。

```bash
cmake -S /home/shiuhou/Projects/rm27_drones/components/rm27_tracking_rk3576/detector/tools/video_replay \
  -B /home/shiuhou/Projects/rm27_drones/components/rm27_tracking_rk3576/detector/build/video-replay \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /home/shiuhou/Projects/rm27_drones/components/rm27_tracking_rk3576/detector/build/video-replay -j2
```

同一 Python 環境需要 `rm27-tracking==0.3.0`、`rm27-px4-sitl==0.1.0`
與上述依賴。PX4 wheel 使用本輪更新的 runtime；實際建置／hash 見 PX4 README。
本機保留 MuJoCo 3.12.0，未把共享環境升級至 requirements 中另列的 3.17.0；
MJB 必須使用相同 MuJoCo 版本。既有來源雜湊相符的快取可直接執行：

```bash
MUJOCO_GL=egl /home/shiuhou/venvs/mujoco/bin/python -m rm27_sim visual-heading \
  --config configs/visual_standoff_native.json \
  --scene-directory artifacts/visual-standoff-hangar-top-1p3m-001/scene \
  --firmware-source /home/shiuhou/Projects/rm27_drones/components/rm27_drone_px4/artifacts/deps/PX4-Autopilot \
  --detector /home/shiuhou/Projects/rm27_drones/components/rm27_tracking_rk3576/detector/build/video-replay/dart_rgb_stream \
  --detector-config /home/shiuhou/Projects/rm27_drones/components/rm27_tracking_rk3576/detector/tools/video_replay/simulation_green.conf \
  --output artifacts/visual-standoff-native-new --instance 81
```

沒有快取時省略 `--scene-directory`，會從 `scene.subset` 所選的已驗證抽取場景
建立私人 XML/MJB；獨立 clone 先依上節設定資產並建立抽取場景。輸出必須是新目錄。
`configs/visual_heading.json` 是近距離軟體測試燈的定點航向案例；native 設定選用
原始 `visual_116` 綠燈，初始化時只隱藏／停用額外測試燈，原生幾何不變。
原始場地、抽取場景和來源 map 都有 hash gate，原生路徑以 0.15 m 擴張碰撞 AABB
逐段檢查；這只涵蓋保留的抽取場景，沒有認證被省略的遠端地形。

目前 native 設定使用 `scene.start_mode=hangar_top`：以舊機庫 slot 1 上緣
世界 z=1.80 m 作起飛面。原格底為 1.76 m，上緣只有窄邊，故私人場景明確加入
142.5 × 142.5 × 40 mm 的仿真墊高塊，填到上緣；不把它稱為原生機庫零件。
機體初始 COM z=1.8235 m，目前設定正常初始化／解鎖後相對上升 1.3 m，目標 z=3.1235 m；
自由懸停五秒才開始視覺段；墊高塊保留，不在離地後移除或重設飛機狀態。
新機庫到位後需重新核對來源 hash、頂面、支撐、碰撞與起飛驗收。
歷史 native002 及近距離 profile 仍使用 `temporary_platform` 的高處支撐台，
其原始配置保存在各 run summary；不能用新配置搭配舊快取宣稱重新驗證。

**2026-11-08 的完整 1.3 m 視覺流程 PASS**：
`artifacts/visual-standoff-hangar-top-1p3m-001/summary.json`。
機庫承托面起飛 → 上升設定 1.3 m → 原始機載 RGB／既有辨識器 → PX4 航向修正與
地圖輔助接近 → 原生綠燈前約 1 m 懸停。沒有以固定航點替代視覺段，沒有更改辨識器、
速度、PX4 參數或驗收門檻。較低起點重新通過原 0.15 m 淨空檢查，原場地資產 hash 不變。

實測 101.712 s 仿真；最終法向停距 1.012175 m，連續合格 5.004 s，末端速度
0.001874 m/s、水平視線誤差 0.0381°。獨立最後五秒 250 個樣本停距為
0.997823–1.049331 m，無自由飛行接觸；75 項參數／ULog 核對 PASS。
初段五秒穩定視窗實際升高 1.22448–1.29106 m，沿用原 0.1 m 位置驗收，
1.3 m 是起飛位置參考，並非聲稱整個升高過程已精確停在 1.300 m。
1,018 幀原始 RGB、605 個採納觀測；1,001 個完成的辨識請求逐筆確定性重放 PASS。
兩次共用回放有序像素摘要一致；不同主機時鐘 epoch 的原始時間／像素保留 PASS。
完整回歸 439 PASS／5 環境 SKIP。驗收摘要見同目錄 `validation.json`；
原生燈的位置提供公尺停距，視覺提供航向，合成定位及非實機驗收界線仍不變。
該次瀏覽器驗證由 8081 的 mjviser 服務循環播放此完整錄製；`browser-check.json`／`viewer.png`
記錄原始 RGB 摘要、回退跳轉、標記與獨立儀表切換、播放及兩種視窗大小的實際瀏覽器核對。

開頭失視診斷：末端停距 PASS 不代表全程連續辨識。視覺段在 21.896 s 開始，
22.008 s 採納觀測；來源 23.3–30.0 s 的 68 幀均完成辨識，但沒有當幀確認像素。
23.504–30.060 s 的位置／yaw 參考保持不變；29.9、30.0、30.1 s 的連續候選於
第三幀恢復確認，30.104 s 恢復採納。抽查九張原始 RGB 並核對錄製／辨識 hash，
失視期間綠點仍在畫面，相機距離約 12.66 m、辨識框約 1–2 px；具體被拒門檻
尚未由紀錄定位。`early-loss-crops.png` 是原始像素的最近鄰放大；場景投影只用於
診斷裁切，不是辨識輸入。這段沒有掃描搜尋指令，預測位置也未當作新觀測。

歷史高起點結果（上升 2.5365 m、目標 z=4.36 m）：
`artifacts/visual-standoff-hangar-top-001/summary.json` **PASS**。
96.896 s 仿真／172.014 s 整體主機時間（含回放驗證）；12.280 s 實際離地，
19.156 s 通過離台及穩定門檻，24.160 s 開始視覺段。最終機體中心法向距離
1.0111 m，連續合格 5.004 s，無自由飛行碰撞；起飛前由墊高塊及同高原上緣承托。
969 幀原始 RGB、952 次原辨識器精確回放 PASS；兩次共享回放各 969 幀、
有序像素 SHA-256 相同，1609.13／1614.00 FPS（本機回放，不是相機或板端 FPS）。
75 項 PX4 參數讀回／ULog 相符；獨立 50 Hz／ULog 審核 PASS。
完整 Sim 回歸 **360 PASS、5 SKIP**，含直接執行的 M0–M3 基準矩陣。
本輪沒有更改辨識器、PX4 參數或視覺控制／停距／時效門檻。
場地來源 hash 不變；詳細記錄沿用 `.agents/runs/sitl-camera/formal-flight-audit.json`。
結束是仿真清理，沒有把它宣稱為 LAND。位置由合成 truth ODOMETRY 經 PX4 EKF2
估計；一公尺目標由已宣告固定地標 map 提供，**不是單目視覺測距或 VIO**。
COM 目標為原生燈中心加單位正面法向一公尺，另報相機距離與保守機體法向平面間距。

每個試驗保留原始 RGB3、PX4 ULog／參數讀回、全部已完成的辨識結果（包含暖機）、
有界最新影格／結果替換計數及獨立評分。新版結果亦保存實際採樣時的 PX4 quaternion
和來源時間，供像素到航向的離線重算。`replay-1/2` 必須具有相同影格數與有序像素
摘要；`detector-replay` 逐幀驗證輸入 RGB hash 與全部確定性辨識欄位，僅排除主機執行時間。
所有 publication event 是本地 UDP send 完成，不代表 PX4 已接收或磁碟持久化。
仿真時間、主機時間、PX4 來源時間分開，沒有跨時鐘相減聲稱相機延遲。

已證實的兩個修正：此仿真機體的舊 yaw 迴路會振盪，新增逐次執行限定的
`MC_YAW_P=1.0`、`MC_YAW_TQ_CUTOFF=10.0`，保留原 profile；相機／PX4 接收時間
統一到錄製格式的整數奈秒精度比較，拒絕真正未來資料，避免浮點累積誤拒絕同時刻量測。
原生長路徑另明確設定 `EKF2_RNG_CTRL=0`，以合成定位作高度融合來源，保留地形測距
訊息供原有接口使用。舊條件式測距融合會在跨越機庫地形時切換高度參考；該失敗保留，
不延伸高度安全邊界來掩蓋誤差。這些值均不是實機調參建議。

2026-11-03 本機 headless 實測（MuJoCo 3.12.0／PX4 v1.17.0／RTX 5060 Ti EGL）：

| 案例／產物 | 結果 |
|---|---|
| `visual-heading-positive / negative / center` | 均 PASS；±15°／0° 起始，分別用 8.364／8.280／5.016 秒達成含連續五秒的驗收 |
| `visual-heading-passive` | PASS 對照；停用視覺修正後仍約 15.31°，未把對照誤稱為追蹤成功 |
| `visual-standoff-fixture-002` | PASS；軟體測試燈前 COM 1.011 m，連續 5.000 秒，末端速度 0.00201 m/s |
| `visual-standoff-native-002` | PASS；原生燈前 COM 1.012 m，連續 5.004 秒，末端速度 0.00348 m/s，末端水平視線誤差 0.0526° |
| 原生完整流程 | 90.512 秒仿真／163.029 秒主機（使用快取）；正式視覺段 69.296 秒，906 幀／834,969,600 payload bytes，零漏槽 |
| 原生完整回放兩次 | 各 906 幀，端到端 1,633.11／1,635.04 FPS；queue drops 0、high-water 1／capacity 2，像素摘要相同 |
| 原辨識器精確回放 | 889 個原始請求（包括暖機），736 個確認量測，完整確定性估計摘要一致 |

原生流程 render P50/P95/P99 為 12.446／20.572／29.332 ms；原辨識器處理為
0.282／1.876／2.838 ms，含 pipes 的 request roundtrip 為 1.169／2.675／3.704 ms。
每個新採納來源的首次 render-complete→本地 send-complete 為
41.821／73.333／90.191 ms（624 個來源）；後續重用舊量測的發送另計，不能當成新影格延遲。
共用回放第一輪前處理＋通用處理為 0.100／0.181／0.186 ms；該數字不包含原辨識器，
也不是回放端到端 FPS。所有分位數由既有固定容量直方圖估計，並非 RK3576/M3C 效能。
主機同時執行回歸；正式視覺段父程序 CPU 約 100.50%（100% 為一核心），
RSS 866.918→867.137 MiB，增約 0.219 MiB；含載入的程序峰值 1081.691 MiB。
單次完整回放少於一秒的 RSS 樣本不能代表持續運行穩定性。

原生回放有序像素 SHA-256：
`63eed67b42207900168331dbae9360ce61951ca5d903aeba28fc8dfe1d262115`；
原辨識估計 SHA-256：`a4bc54c744f315c4349b01557e772a440aa2f057a15bc0595ff72a6a153debcc`。
詳細版本、所有程式／設定／來源 hash、完整讀回與失敗原因以各產物 `summary.json` 為準。

獨立原生最後 5.004 秒審核：250 筆物理樣本，COM 法向停距 0.9886–1.0671 m，
水平視線 −0.0049°..0.7215°，速度最大 0.1461 m/s；視覺段最小相機／機體法向平面
間距 0.9327／0.9285 m。PX4／物理高度最大差 1.104 mm（合成定位的仿真數字）。
75 項參數讀回／ULog 相符，沒有碰撞、failsafe 或 ULog dropout。
624 筆採納量測重建 1,647 個後續 yaw 指令，數值完全一致；首個指令用作初值，
67 個陳舊量測時刻保持既有位置／yaw。這也不把被替換的暖機結果算成錄製丟幀。

最終 Sim 全套 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -m pytest -q`：
**345 PASS、5 SKIP**（環境條件未提供，沒有隱藏失敗）；獨立 M0–M3／協定回歸 39 PASS，
PX4 backend／clock／flow 38 PASS，共用 tracking 62 PASS；M3C 原 CTest 13 PASS、
原影片 CLI 5 PASS、新 RGB 介面 7 PASS。失敗的舊 yaw、時間精度與地形高度融合試驗
保留必要原始證據。場地 145 項原檔 hash 不變，無 commit／push。

仍未驗證：實體 M3C/RK3576 相機與通信、實際光照／曝光／鏡頭、VIO／真實定位、
純視覺公尺尺度、硬體或實機飛行。原生場地燈照明狀態尚無物理建模；本次通過只適用於
宣告的仿真成像／固定場景與合成定位，不是實機部署完成。



### Tracking 動態閉環驗證

`configs/visual_tracking_stress.json` 沿用同一 `visual-heading`、原始 C++ 辨識器、
PX4 SITL 與錄製／回放。此為獨立的 **3 m 軟體測試綠燈** 案例；原生場地一公尺
停距與機庫頂面起飛記錄保持獨立。初始化正對綠燈，視覺段第 4 秒開始，飛機按
平滑包絡的左右 ±0.20 m 位置參考移動 12 秒，週期 6 秒；第 9–10 秒鏡頭全黑。
位置參考由測試軌跡提供，航向修正仍只用原辨識器的新鮮確認像素與 PX4 姿態。
沒有飛行中重設位姿；這是刻意的軟體測試激勵，不代表實測風場或機體模型。

黑畫面先進原始 RGB3 錄製，再送入原辨識器；重新播放會看到相同黑畫面。
影像過期時航向參考保持，左右測試軌跡繼續，避免以停止試驗動作掩蓋漏檢。
全部激勵結束後才允許原有五秒連續穩定驗收；原飛行安全邊界及 PX4 參數未放寬。
新增門檻／來源 hash 在設定與每次 `summary.json`；動態分數採有上限的 10 Hz 樣本，
另以 50 Hz 物理記錄獨立重算。遮擋段不納入正常可見段誤差，恢復單獨評分。

```bash
MUJOCO_GL=egl PYTHONPATH=packages/physics/src /home/shiuhou/venvs/mujoco/bin/python -m rm27_sim visual-heading \
  --config configs/visual_tracking_stress.json \
  --scene-directory artifacts/visual-heading-scene \
  --firmware-source /home/shiuhou/Projects/rm27_drones/components/rm27_drone_px4/artifacts/deps/PX4-Autopilot \
  --detector /home/shiuhou/Projects/rm27_drones/components/rm27_tracking_rk3576/detector/build/video-replay/dart_rgb_stream \
  --detector-config /home/shiuhou/Projects/rm27_drones/components/rm27_tracking_rk3576/detector/tools/video_replay/simulation_green.conf \
  --output artifacts/visual-tracking-stress-new --instance 85
```

無同版本且 hash 相符的快取時省略 `--scene-directory`。相機配置仍為
640×480／10 Hz，550 幀／512 MiB 上限。被動對照只把同一份設定的
`visual.mode` 改為 `passive`，使用新的輸出目錄及 instance；保留辨識與相同左右軌跡，
停用視覺航向修正。其 PASS 表示對照正確完成，並非 tracking 成功。

2026-11-04 本機實測（同一 PX4／辨識器 binary，MuJoCo 3.12.0）：

| 指標（產生端 10 Hz 評分） | 視覺修正開啟 | 被動對照 |
|---|---:|---:|
| 可見動態段 bearing RMS | 1.241° | 1.652° |
| 可見動態段絕對誤差 P95／最大值 | 2.585°／2.748° | 3.446°／3.568° |
| 實際左右移動範圍 | 0.356 m | 0.356 m |
| 實際航向變化範圍 | 5.397° | 0.252° |
| 黑畫面／採納的黑畫面量測 | 10／0 | 10／0 |
| 過期量測指令／航向改變 | 23／0 | 23／0 |
| 原始幀／精確辨識器回放請求 | 425／408 | 424／407 |

產物 `artifacts/visual-tracking-stress-active` 與 `-passive` 均完成原有最後五秒穩定驗收，
兩次共用回放分別保持各自幀數及像素摘要相同；兩個原辨識器精確回放均 PASS。
獨立從 50 Hz 物理姿態／相機 mount 重建視線，每組 550 個可見動態樣本：
主動 RMS／P95／最大值為 1.233°／2.601°／2.749°，被動為 1.649°／3.455°／3.568°。
RMS 降低 **25.22%**，通過事先設定的至少 20% 改善門檻；不是把最後懸停當成動態成功。
獨立 raw/BGR/hash、來源、過期指令、publication、75 項參數／ULog／飛行邊界審核均 PASS。
診斷沿用 `.agents/runs/sitl-camera/tracking-stress-audit.json`、`formal-flight-audit.json`；
`artifacts/visual-tracking-stress-active/tracking-comparison.png` 顯示實際橫向位置／航向與誤差，
也能看出修正延遲及過衝。圖的誤差曲線採產生端 10 Hz，物理位置／航向為 50 Hz。
主動案例黑畫面結束後 0.304 s 開始恢復新鮮且 ≤2° 的連續 0.5 s 視窗；此值為視窗
起點，確認在稍後完成。被動案例不能把自然回到中心稱為視覺恢復。
每個案例只保留一組原始錄製，沒有第二套處理管線。此短試驗主程序 RSS 分別增加
0.145／0.176 MiB；不作持續運行或板端效能承諾。完整 Sim 回歸 **371 PASS、5 SKIP**，
包括直接執行的 M0–M3 矩陣。動態最大誤差曾超過 2°，不能把此結果說成全程精準居中。
實機模型校準與實體相機驗收仍各自待辦。

### mjviser 瀏覽器回放

`replay-sitl-browser` 預設同時顯示 **3D 場景＋左上角浮動機載 FPV**。
FPV 保留原始比例、當幀辨識標記與已送出的飛控指令；可拖動／調整浮動視窗大小。
PX4 儀表預設隱藏，勾選「顯示獨立儀表面板」才顯示。提供 Play／Loop、時間拖曳、
0.25–4 倍速、跳至視覺段與標記切換；3D 滑鼠拖曳旋轉，滾輪縮放。
3D 按錄製姿態更新，FPV 選擇當下之前最近的原始相機影格，不把低頻影像插成新幀。
它不啟動 PX4、不執行物理步進，也不重跑飛行；非飛機物件維持初始狀態，
臨時支撐台依原始事件時間隱藏。這是錄製姿態回放，不是完整物理狀態重演。

本機已準備獨立入口環境，借用原環境 MuJoCo 3.12.0／NumPy 2.5.1／tracking 0.3.0
及已安裝的 mjviser 0.0.14／Viser 1.1.1，沒有升級共享環境：

```bash
artifacts/sitl-viewer-env/bin/python -m rm27_sim replay-sitl-browser \
  artifacts/visual-standoff-hangar-top-1p3m-001 --port 8081
```

先前的低高度、純起飛／懸停錄製為 `artifacts/passive-hover-half-height-001`：
從原機庫上緣承托面上升設定 1.26825 m，實測五秒懸停相對起點升高
1.193–1.260 m，219 幀原始相機錄製與共用回放一致。無辨識器或視覺導引；
懸停後只清理所屬 SITL 程序，降落與硬體驗證均 NOT_RUN。
`run_hover(..., finish_after_hover=True)` 使用既有固定位置控制與驗證，
不允許同時傳入視覺 experiment。展示此錄製：

```bash
MUJOCO_GL=egl PYTHONPATH=packages/physics/src \
artifacts/sitl-viewer-env/bin/python -m rm27_sim replay-sitl-browser \
  artifacts/passive-hover-half-height-001 --port 8081
```

另保留的固定航點基線為 `artifacts/fixed-waypoints-1p3m-001`（2026-11-08）：
原機庫上緣承托面起飛 → 相對起始機體位置上升 **1.3 m** → NED 北向 −0.8 m → 東向 +0.6 m
→ 五秒懸停。配置見 `configs/fixed_waypoints_half_height.json`；NED 原點沿用
原場景的 `slot_1`，起始機體高度為 0.0635 m，因此設定 D=−1.3635 m。
這是起始位置的相對升高量，不是世界座標高度；原承托面 world z=1.80 m。
`run_hover(..., finish_after_hover=True)` 讀取 `fixed_waypoints`，
同高度參考速度 0.25 m/s；與視覺 experiment 互斥，不載入辨識器或使用目標位置。
沿用原 PX4 韌體、實際 MuJoCo 動力學與有界相機錄製，不重設空中姿態。

本機結果：35.708 s、358 幀原始相機／共用回放、842 次本機指令送出完成。
最後五秒實測升高 1.29976–1.30014 m，水平航點誤差最大 0.03662 m，
零接觸、持續 ARMED/OFFBOARD。所有影像與來源雜湊核對通過；瀏覽器三張原始影像
逐像素摘要與錄製一致。UI 明示「固定航點／無影像回授」，保留 1 px 藍色航跡。
循環播放與實際時間推進檢查 PASS；相關測試 122 PASS，完整回歸 439 PASS／5 環境 SKIP。
實體飛行、降落與視覺導引均 NOT_RUN。先前 1.26825 m 的固定航點錄製
`artifacts/fixed-waypoints-half-height-001` 保留，沒有覆寫。
這項固定航線基線不能代替上文的完整視覺閉環；該次 8081 展示採用上文的視覺版本。

```bash
MUJOCO_GL=egl PYTHONPATH=packages/physics/src \
artifacts/sitl-viewer-env/bin/python -m rm27_sim replay-sitl-browser \
  artifacts/fixed-waypoints-1p3m-001 --port 8081
```

開啟 `http://127.0.0.1:8081`。Ctrl+C 停止服務。新機器可建立 venv，安裝
`requirements-sitl-viewer.txt`、錄製所用的**精確 MuJoCo 版本**及已驗證的
`rm27-tracking` wheel，再執行相同模組命令：

```bash
python3 -m venv .venv-sitl-viewer
.venv-sitl-viewer/bin/python -m pip install mujoco==3.12.0 \
  -r requirements-sitl-viewer.txt /path/to/rm27_tracking-0.3.0-py3-none-any.whl
```

本機供遠端瀏覽器使用的服務由暫時性 user systemd unit `rm27-sitl-viewer` 管理，
避免依附短期工具執行會話。這只提供錄製回放，不啟動飛行或設定開機自啟。
查看／停止服務：

```bash
systemctl --user status rm27-sitl-viewer.service
systemctl --user stop rm27-sitl-viewer.service
```

場景 MJB、run summary、姿態日誌及原始相機 recording 均須保留。
場景搬移時可加 `--scene /new/path/scene.mjb`，其 SHA-256 仍須匹配原記錄。
啟動會透過共用 RecordingSource 核對全部相機 payload／順序／來源，跳轉讀取時
再次核對當幀 hash。只保留有界 metadata 和當前影像，不把整段 RGB 放進記憶體。
3D 使用瀏覽器材質；FPV 是所選時刻之前最近的原始錄影，不是重新渲染。
影像以原始比例顯示，綠燈框／圓環與指令是獨立顯示層；取消標記可核對原始像素。
相機固定在機體上；方向／投影測試以實際渲染的四個不對稱色標，驗證左右、上下、
偏航、滾轉與接近時的透視比例。70° 垂直視角仍是軟體測試設定，未當成實體鏡頭標定。
此入口目前限定單次時間遞增的 simulation recording，不接受時鐘重置的拼接錄影。

儀表的來源與時序：

- 綠燈標記讀取 `vision/results.jsonl`，核對 stream epoch、影格序號、時間、尺寸與原始
  RGB SHA-256，只標出該幀已確認的量測。缺幀／未確認時不沿用上一個框。
  這是與原圖配對的事後辨識顯示，沒有重新執行辨識或以場景真值投影綠燈。
- 左上角的 N/E/D（D 向下，單位 m）與 yaw（°）是 `observations.jsonl` 中位置／航向
  設定值，必須配對 `setpoint_send_completed` 才顯示。它表示本機 UDP 送出完成，
  不代表 PX4 ACK；同時列出來源影格及距本幀的時間。早期初始化／起飛未保留這組
  送出事件，顯示缺少記錄，不從設定或軌跡反推指令。
- 姿態、速度、高度、模式與 armed 取自 `flight/frames.jsonl` 的 **PX4 遙測**。
  選擇曝光時刻之前的資料，保留時間精度；同刻指令還須先於原始 render-complete。
  姿態／位置超過 300 ms、心跳超過 1 s 顯示缺失，不使用 MuJoCo 真值填補。
  高度為 PX4 local NED 原點的相對高度，並非 AGL；M1–M4 是 SITL 歸一化輸出通道，非 RPM。

該次服務驗證播放 `visual-standoff-hangar-top-001` 的 969 幀與 1,726 筆完成送出的指令。
瀏覽器已驗證 3D／FPV 同時可見、獨立儀表開關、前後跳轉、播放／暫停，
以及 1440／1280 寬畫面中的原始比例和 RGB hash；無頁面錯誤。
證據在 `artifacts/sitl-viewer/browser-check.json` 的 `simultaneous_view`；
預覽為 `artifacts/sitl-viewer/dashboard.png`。舊 native002 的 906 幀和先前 `dashboard`
驗證仍獨立保留。此輪完整 Sim 360 PASS／5 SKIP 包含相機與顯示資料回歸。
測試命令：

```bash
MUJOCO_GL=egl PYTHONPATH=packages/physics/src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/shiuhou/venvs/mujoco/bin/python -m pytest -q \
  tests/test_onboard_camera.py tests/test_smoke.py tests/test_sim_workspace.py
```

本節驗證的是 **PX4 SITL 遙測回放**，尚未接上實機或即時 MAVLink 資料來源。
原格內起飛候選已依使用者更新的「先從停放格最高面起飛」要求停止，
其不完整錄製保留；目前頂面版本的結果需與歷史 native002 分別閱讀。
物理鏡頭與實機連線仍待驗證。

現階段 sim-to-real 的主要差距：

| 項目 | 目前實作 | 仍缺少的依據 |
| --- | --- | --- |
| 定位與尺度 | MuJoCo 真值生成 ODOMETRY，PX4 EKF2 融合；已知地圖提供公尺距離 | 相機／IMU 同步、標定與實際定位誤差／失效測量 |
| 成像 | 固定機載針孔鏡頭、70° 垂直視角、640×480／10 Hz | 實體內外參、畸變、曝光、rolling shutter、模糊及光照驗證 |
| 動力 | 150 g 為使用者提供；推力、慣量、40 ms 馬達時間常數為工程估計 | 實際推力曲線、重心、慣量、時延、電池與氣動測量 |
| 傳輸與環境 | 本機有界處理佇列、實測主機處理時間、剛體碰撞場景 | 板端延遲／丟包分布、外擾及新機庫實際幾何 |

目前結果用於檢查影像、軟體與 SITL 的資料流，不能推出實機精度或可靠性。
先用真實資料校準這些假設，再做有依據的擾動驗證；本輪沒有加入任意噪聲冒充真機模型。

## 鏢組交付與接入：完整場地的可動基地

主要交付物是 `CosmosMount/rm_mjcf` 中的
`rmuc2027_moving_base_mjcf/model.xml` **完整可動場地**及其整個目錄。
鏢組直接載入這份場地，接回自己的物體、相機和控制；不需要先跑場地生成器。
綠燈、上方裝甲與支架一起沿導軌移動，碰撞跟隨；下方斜裝甲、導軌、紅方基地固定。
目前以學長 `CosmosMount/rmuc2027_mjarena` 的 `ffd1eb7` 為底，保留小曲面修補、
封口與波紋路高度場；整合可動基地、綠燈閉合碰撞和局部裝甲精度修正。
來源與幾何接口以資產目錄 README、`assembly_manifest.json` 為準。

### 隊友下載後先跑展示

以下假設兩個倉庫放在同一父目錄，使用本功能的 `feat/moving-base-target` 分支。
Python 3.12 / MuJoCo 3.17.0 已驗證；Linux 有圖形桌面時可開啟展示視窗。

```bash
git clone --branch feat/moving-base-target https://github.com/CosmosMount/rm_mjcf.git
git clone --branch feat/moving-base-target https://github.com/shiuhou/rm27_sim.git
cd rm27_sim
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-base-rail.txt
python -m rm27_sim.simulation.base_rail \
  --scene ../rm_mjcf/rmuc2027_moving_base_mjcf/model.xml --speed 0.30
```

只需三個執行依賴，不必安裝完整 `requirements-simulation.txt`，也不需要
設定本機資產登記。發布內容不含大型 `.mjb` 快取；首次載入時間取決於主機。
點選獨立的 **Base rail control** 視窗：

- 按住 **← / →**：左右移動；鬆開停止。
- **R**：移到行程內一個隨機位置後保持；再次按 R 產生新目標。
- **Home**：回中央；**Space**：停止；**Esc**：關閉展示。
- 失焦或通訊逾時停止；重新聚焦後先鬆開方向鍵。

行程約 ±30.05 cm。`--speed` 單位 m/s，預設 `0.15`；`0.30` 為 30 cm/s，
套用到方向鍵、隨機移動與回中央。這是位置指令的速度限制，實際滑台仍受驅動動態影響。
`--seed 42` 可重現隨機目標序列。質量、慣量、馬達增益和推力上限仍是展示估計。

### mjviser 瀏覽器展示（選用）

mjviser 是基於 Viser 的 MuJoCo 網頁查看器：物理仍由 MuJoCo 計算，瀏覽器
負責顯示場地、物體姿態與可視化資訊，方便旋轉／縮放視角和檢查接觸、關節。
本專案的 `base_rail_browser` 額外接入滑台控制、暫停／重設和可選 FPV 畫面；
它不提供無人機飛控或導航，也不會因為換了查看器就提高物理精度或證明任務成功。

在相同環境安裝選用依賴後，以相同的完整場地開啟瀏覽器展示：

```bash
python -m pip install -r requirements-base-rail-browser.txt
python -m rm27_sim.simulation.base_rail_browser \
  --scene ../rm_mjcf/rmuc2027_moving_base_mjcf/model.xml \
  --target-speed 0.30 --target-seed 42 --target-random
```

開啟終端顯示的本機網址。← / → 移動、T 隨機、Home 回中、Space 停止；
P 暫停、R 重設整個模擬。這裡 R 的含義與 Pygame 展示不同。
方向鍵失焦會釋放；隨機目標是自主移動，直到到位，失焦不會取消。
`--target-random` 啟動時選一次隨機目標再保持；`--headless --steps 3000`
可無視窗執行。此入口使用同一個 `base_rail_control.RailMotion`，不含飛行鍵盤控制。

選用依賴鎖定學長公開倉庫 `ffd1eb7` 的場景組裝、mjviser 與 FPV API；
會另外安裝上游套件。省略 `--scene` 時讀取 `configs/field.json` 的目前場地；
也可明確指定已生成的場景，包含其中的飛行器與相機。
可加 `--model /path/to/dart.xml --prefix dart/ --position X Y Z` 組入鏢模型，
用 `--fpv-camera dart/camera_name --first-person` 顯示該模型相機。
這只是場景／顯示接入；鏢組的控制迴圈需按下一節自行整合。
上游程式授權見 `.agents/docs/mjarena_LICENSE.txt`。

### 接入自己的模擬迴圈

`rm27_sim/simulation/base_rail_control.py` 是唯一的標靶控制實作，只依賴 NumPy。
可以直接把這個檔案複製到自己的工程，用 `from base_rail_control import RailMotion`；
不需要引入本 repo 的無人機程式、Pygame、UDP 或場地轉換庫。
以下是完整的無視窗範例（在本 repo 內執行時用下列 import）：

```python
import mujoco
from rm27_sim.simulation.base_rail_control import RailMotion

model = mujoco.MjModel.from_xml_path(
    "../rm_mjcf/rmuc2027_moving_base_mjcf/model.xml")
data = mujoco.MjData(model)
rail = RailMotion(model, data, speed=0.30, seed=42)

# 只選一次目標：移動、到位後保持兩秒，再選下一個。
for trial in range(3):
    target = rail.random_goal()
    deadline = data.time + abs(target - rail.command) / rail.speed + 4.0
    while not rail.reached():
        if data.time >= deadline:
            raise RuntimeError("滑台未在預期時間內到位")
        rail.tick()  # 在自己的每個物理步 mj_step 前呼叫一次
        mujoco.mj_step(model, data)
    hold_until = data.time + 2.0
    while data.time < hold_until:
        rail.tick()
        mujoco.mj_step(model, data)
```

實際接入時，使用團隊已組合好的 `model` 和同一個 `data` 建立 `RailMotion`；
把 `rail.tick()` 放到既有 `mj_step` 前，不要再啟動第二個物理迴圈。
其他控制程式先完成自己的 `data.ctrl` 更新，再呼叫 `rail.tick()`，避免覆蓋滑台指令。
目標只在試驗切換時選取，不要每一幀都呼叫 `random_goal()`。
控制器不推進時間、不改 `qpos/qvel`，只寫入具名的 `blue_base_drive` 致動器。
它依名稱查找關節與致動器，允許場景同時含有其他動態物體和控制輸入。
若組合場景加了名稱前綴，可傳入 `joint=` 和 `actuator=`。

| 呼叫 | 功能 |
| --- | --- |
| `rail.random_goal()` | 回傳並設定一個行程內的隨機位置，單位 m |
| `rail.set_goal(0.10)` | 移到相對中央 +10 cm，超出範圍時限制到端點 |
| `rail.set_goal(0)` | 回中央 |
| `rail.speed = 0.30` | 修改移動速度，必須為有限正數 |
| `rail.stop()` | 以當前實際位置停止並保持 |
| `rail.reached()` | 位置誤差 <1 mm 且速度 <5 mm/s；僅供試驗排程 |
| `rail.reset(seed=42)` | 在宿主重設 `MjData` 後同步控制狀態並重設亂數 |

`q>0` 沿世界 −Y，並非任何相機的固定畫面右方。
到位判斷讀取 MuJoCo 狀態，不能當作視覺算法的估計輸出。
示範只提供標靶運動，不含團隊的視覺、飛行或尾翼算法。

### 驗證與維護者重建

```bash
python -m rm27_sim.simulation.base_rail \
  --scene ../rm_mjcf/rmuc2027_moving_base_mjcf/model.xml \
  --headless --speed 0.30 --seed 42
```

這會驗證左右端點、中央及五個隨機位置，輸出 `passed` 和實際到位狀態。
錄影另需 `opencv-python-headless`，加 `--video /path/to/demo.mp4`，
無桌面渲染可使用 `MUJOCO_GL=egl`。
整合版完整幾何／碰撞回歸需選用瀏覽器依賴與 pytest：

```bash
python -m pip install -r requirements-base-rail-browser.txt pytest
RM27_REPAIRED_ARENA=../rm_mjcf/rmuc2027_moving_base_mjcf \
  python -m pytest tests/test_repaired_arena.py -q
```

回歸覆蓋保留地形雜湊、修補面唯一歸屬、整組平移／下裝甲固定、端點與隨機到位保持、
三個位置的燈／裝甲射線、外部球接觸與無幽靈碰撞。1 m/s 球碰撞不代表高速飛鏢驗證。
`tests/test_base_rail.py` 仍驗證獨立控制器與原始可動零件生成器；其完整場地測試使用
原始生成結果（`RM27_BASE_RAIL_SCENE`），整合新場地則使用上述專用回歸。

只有修改模型的維護者才需重建。安裝 `requirements-simulation.txt`，先取得未修改的
學長場地 `ffd1eb7` 與原始可動零件場地 `rm_mjcf` commit `d86578e`，再執行：

```bash
python -m rm27_sim.integration.arena_base_rail \
  --arena /path/to/upstream/rmuc2027_mjarena/arena_mjcf \
  --carriage-source /path/to/rm_mjcf-at-d86578e/rmuc2027_moving_base_mjcf \
  --output /new/output/directory
```

輸出目錄必須尚未存在，輸入來源雜湊會驗證。不要把已整合的新場地當成原始滑台輸入。
`integration.base_rail` 與 `configs/base_rail.json` 保留供原始滑台來源重建；
隊友正常使用只需載入正式交付的完整場地，不需生成器或個人工作區資產。

## 歷史局部接觸、恢復與動力學敏感度

连续局部任务使用同一 Ver2 150 g 模型和 proxy 内环，实际飞完起飞、接近、底部球接触板面、
后退恢复、返回、着陆及停转；阶段之间不重置物理状态：

```bash
env -u PYTHONHOME -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/shiuhou/venvs/mujoco/bin/python -m rm27_sim impact-mission \
  --output artifacts/impact_recovery/my-mission --workers 8
```

默认软/硬接触各做 20 次名义重启及 50 个物理扰动种子，共 140 次。每次记录接触时的
速度、接触有效性、恢复时间、着陆与停转证据，以及可回放的姿态/电机轨迹；`passed`
要求每种接触下名义 20/20、扰动至少 48/50 完成全部阶段。名义重复是确定性重启检查，
不当作独立可靠性样本。该入口采用 truth 状态反馈和局部板面；带中央凹槽的起降试验台
为容纳突出底球而增加的工程假设，未验证竞赛机库、完整场地、视觉导航或固件 SITL。
任务数、工程门槛与假设均在 `configs/impact_recovery/mission.json` 中。
自由飞行段启用已有的、由速度变化与已发电机命令驱动的推力比例估计，接触期间冻结估计；
恢复段仍使用既有固定增益和沿板法向后退 0.3 m 的控制器。下降参考持续到实际触地，
不能仅因接近预设高度就报告着陆。

固定配置 `mission.json`、seed `20261025` 的本地验收结果：

| 接触 | 名义重启 | 物理扰动 | 扰动成功率 Wilson 95% 区间 | 最长恢复时间 | 最大高度损失 |
|---|---:|---:|---|---:|---:|
| 软 | 20/20 | 50/50 | 92.86–100% | 1.732 s | 22.52 mm |
| 硬 | 20/20 | 50/50 | 92.86–100% | 1.719 s | 0.072 mm |

软硬两组使用相同的 50 个扰动种子；不能把它们合并为 100 个独立样本。
初始停放姿态固定，不应用 scenario 的初始位置、速度与姿态扰动。
先前开发批次每种接触仅 22/50 扰动任务完成，暴露起飞高度偏差、下降悬空及接近姿态
跟踪问题；修正后使用新种子验收，未放宽门槛。该结果只适用于当前局部场景及工程假设。

```bash
# 理想末端撞击后的恢复；workers 只改变并行度，不改变样本、种子和输出顺序
env -u PYTHONHOME -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/shiuhou/venvs/mujoco/bin/python -m rm27_sim impact-recovery \
  --config configs/impact_recovery/s1c_drone_v2_rmuc2027.json \
  --output artifacts/impact_recovery/my-baseline --workers 8

# 无碰撞悬停/三轴阶跃 → 单因子 → 偏航系数与惯量组合
env -u PYTHONHOME -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/shiuhou/venvs/mujoco/bin/python -m rm27_sim impact-dynamics \
  --output artifacts/impact_recovery/my-dynamics --workers 8
```

默认扫描 14 个唯一动力学组合，包含推重比 2/2.5/3、惯量统一倍率
0.75/1/1.25、偏航反扭系数 0.009/0.012/0.018/0.024 m。
每组覆盖软/硬接触、proxy/近似 PX4 内环、六个速度/姿态单元各 100 次，
共 33,600 次撞击；所有组使用同一组初始样本和随机扰动。

`physical_values` 只改变物理惯量与执行器有效性，控制器仍使用名义惯量、混控、
推力上限及 hover-throttle 映射。推重比扫描通过物理 gear 增益作用于实际推力；
输出同时记录归一化命令的牛顿映射、物理推力上限和实际可达推重比。
近似 PX4 受既有归一化输出映射限制，不能直接把配置推重比当作可达推重比。

结果包含逐次试验、Wilson 95% 区间、相对名义值及软硬接触间的配对差异与配对 bootstrap
区间、失败分类、恢复时间、高度损失和饱和时间；`free_flight.json` 保留无碰撞检查。
总表 `passed: true` 表示整批运行完成，不代表每个条件均恢复成功。
输入配置内容、资产哈希、代码哈希与版本均保存在结果中。

检测和接触统计读取 `mj_step` 实际积分的区间求解，之后才调用 `mj_forward`
更新端点姿态；测量在区间结束时交付。旧版先刷新端点再采样的报告属于历史证据，
其重仿真可能与当前代码不同。底部球、接触和动力参数仍是工程假设，状态反馈使用
MuJoCo truth；这些实验不构成固件 SITL 或真机性能验证。

這是一個最小、可驗證的 MuJoCo 四旋翼 baseline。MuJoCo 物理模擬與 Pygame 飛行控制器是兩個獨立 process、兩個獨立視窗，透過 localhost UDP 傳送高層飛行命令與遙測。

Pygame 是唯一飛行輸入視窗。MuJoCo Viewer 只負責顯示模擬與相機操作，沒有註冊 WASD、Q/E、R/F、T、L 等飛行 callback。Pygame 不會修改 MuJoCo state，也不會發送四個馬達推力。

## 共用 Physics 套件與工作位置

`packages/physics/` 是獨立的 `rm27-contact-physics` Python 套件，接受呼叫者提供的
配置，只依賴 MuJoCo、NumPy 和 SciPy，不需要 RL、Gymnasium 或 Torch。
在 Python 3.12 的獨立環境中可安裝：

```bash
python -m pip install ./packages/physics
```

此套件從 RL repository 原樣移入，套件名稱、版本和算法保持不變。
共用的 `rm27_contact_physics.plant.RM27Plant` 接受明確配置與資產路徑；
RL adapter 只負責訓練配置解析，並保留既有 import 入口。
RL 的訓練環境、獎勵和策略留在 `rm27_RL`；完整場地、任務串接、回放和
SITL 整合由本 repo 的 `rm27_sim/` 負責。既有 M0–M3 執行入口保持原樣。
這次拆分不是新建完整 PX4/VIO 任務閉環，也不取代歷史實驗的物理實現。

### 完整場地非接觸進場檢查

`python -m rm27_sim.experiments.approach --help` 提供從 RMUC2027 機庫到移動
交接狀態的真值控制工程檢查。預設輸入為 `configs/field.json` 的完整新場地與已量測的 `base_target.json`；不載入 RL policy。
原碰撞生成實驗可明確傳入 collision-dir、collision-manifest 與 target-mapping 三個參數重現。
`configs/approach_v2.json` 定義候選速度、繞行路線、控制時鐘與驗收門檻。
輸出目錄必須尚未存在；失敗會保留於 `summary.json` 與各速度的 `result.json`。
起點的電機命令及內部推力狀態均為零，先在原生機庫上無動力沉降 0.5 秒。
確認底球承重、速度 ≤0.01 m/s、角速度 ≤0.05 rad/s、傾角 ≤1° 後才啟動起飛；
不合格記錄為 `GROUND_NOT_READY`。電機保留 40 ms 動態，不預載懸停推力，
沉降到交接之間不重設物理狀態。`launch` 記錄支承力與起飛前狀態；
`liftoff_time_s` 是機體超過初始化高度 3 cm 的離台確認時間。
高度參考從機庫外側繞行起點平順下降，到最後定速段前完成；水平路徑保持連續，
交接時繼續前飛。位置、速度與加速度在參考段接點連續，實際跟蹤誤差須獨立驗收。

```bash
python -m rm27_sim.experiments.approach \
  --output artifacts/approach_v2/new_run
```

依賴獨立 Physics 套件；使用尚未安裝該套件的 source-checkout 環境時，可在程序
啟動時明確設 `PYTHONPATH="$PWD/packages/physics/src"`，無需修改共用虛擬環境。
可重現工程證據應使用固定 Docker image ID，唯讀掛載程式、來源與輸入，並設
`CONTACT_RL_IMAGE_ID`。程式核對碰撞來源/輸出雜湊，記錄實際使用的檔案雜湊，
先檢查燈與板面，再執行真實電機與物理步進；不改寫姿態來跟隨路徑。

控制器的機體、free joint、馬達名稱和更新週期可明確指定；既有 M0–M3 呼叫仍
採原預設。交接檔保留完整積分狀態、電機、前一 CTBR、控制器積分與 seed，並以
相同閉迴路命令續飛檢查恢復一致性。此檢查沒有末端接觸動作、學習或硬體操作；
使用的底部球是已有接觸配置中的工程夾具，並非原生 CAD 零件。三個候選速度與
1 ms 取樣接觸檢查不代表連續掃掠空間證明或硬體可行速度範圍。停放依賴底球承重，
尚未驗證四腳支承、初始傾斜或擾動下的地面穩定性；零推力起飛亦不代表固件解鎖驗證。

## 實驗室脈絡（RM UAV Lab）

本 repo 是 RM UAV Lab 工作區中的 **MuJoCo 自主飛行堆疊子專案**。工作區
內還存在另一套模擬工作（刻意**不**收進本 repo）：

- **ArduPilot SITL**（`~/rm_uav_lab/ardupilot/`）：未修改的上游 checkout
  （6.6 GB，origin 為 ArduPilot/ardupilot.git），隨時可重新 clone，因此
  不複製進版控。
- **Gazebo 工作區**（`~/rm_uav_lab/gz_ws/`）：ArduPilot SITL 搭配的
  Gazebo 模擬環境。
- **pymavlink 任務腳本**（`~/rm_uav_lab/missions/`）：SITL 上的
  takeoff → forward → land 系列，演進到 **V5 軌跡腳本**
  （`takeoff_forward_land_v5_trajectory.py`）。這條 V5 軌跡是本專案的
  最終重現目標之一；M0 的原始目的就是在重現它之前先建立可信、可測的
  MuJoCo baseline。
- 其他：`reset_sim_v2.sh`、`params/`、`notes/`、`tools/`。

排除它們的原因：ardupilot/ 是公開上游程式碼且無本地修改；gz_ws 含有
大量第三方 vendored 套件；GitHub 單檔 100 MB 上限。這些 SITL/Gazebo
產物日後適合獨立成一個 `rm_uav_sitl` repo。

## 歷史通用機體 Milestone（M0–M3）

| Milestone | 內容 | 驗證 |
|---|---|---|
| M0 | 理想剛體 plant + 位置/SO(3) 控制器 baseline；物理 sanity tests（自由落體、懸停推力 m·g/4、mixer 方向）；1.5 m 起飛 + 5 s 懸停 benchmark | `m0_benchmark.py` PASS |
| M1 | 溫和 Sim-to-Real robustness：馬達一階延遲（40 ms）、流體阻力、質量/慣量 ±10%、馬達效率不一致、seeded 量測雜訊；z 軸小積分項 | `m1_benchmark.py` PASS（10 cases） |
| M2 | 自主任務：起飛 → 前進 5 m（相對起飛航向）→ 煞車 → 懸停 → 降落；**mission 只看 measured state，ground truth 只用於評分** | `m2_benchmark.py` PASS（12 cases） |
| M3 | GPS-denied 定位：IMU（250 Hz）+ optical-flow-like 速度（50 Hz）+ ToF 高度（50 Hz）→ complementary predict/correct estimator → EstimatedState 驅動 mission 與 controller；truth 結構性隔離 | `m3_benchmark.py` PASS（11 cases） |

該歷史版本的驗證紀錄：`python -m pytest -q` → **134 passed**；上述四個 benchmark
全部 PASS。Git 歷史即里程碑封存：M0 `5631a1f` → M1 `ad152a7` →
M2 `7789a81` → M3 `2be0029`。

該歷史 M0–M3 路線的後續提案（M4-A，不代表全 repo 最新進度）：把 1 kg 通用機換成 RM27 方向的 150–200 g / 120 mm
wheelbase 微型機 plant（質量/幾何/慣量/推力餘裕縮放），autonomy stack
維持不變。注意：1103 9500 KV + 2"/2.5" + 2S/3S 的推力/電流/轉速
**尚未經實測驗證**，M4-A 只用明確標註的工程估計值。

## 專案結構

```text
.
├── models/
│   ├── quadrotor.xml          # M0 理想模型：1 kg X 型四旋翼與四個 site actuators
│   └── quadrotor_m1.xml       # M1 模型：filterexact 馬達延遲 + MuJoCo 流體阻力
├── fly.py                     # 核心位置/SO(3)姿態控制器與相容 hover CLI
├── simulator.py               # MuJoCo、flight state machine、IPC server
├── pygame_controller.py       # 獨立 Pygame UI、鍵盤焦點與 IPC client
├── pygame_fly.py              # pygame_controller.py 的相容入口
├── ipc_protocol.py            # 封包、JSON encode/decode 與驗證
├── launch.py                  # 啟動並清理兩個子程序
├── m0_benchmark.py            # M0 起飛/懸停 headless benchmark（輸出報告與 JSON）
├── m1_realism.py              # M1 plant perturbation（質量/慣量/馬達效率/drag）與量測雜訊層
├── m1_benchmark.py            # M1 robustness 矩陣 benchmark（輸出 m1_robustness_report.json）
├── m2_mission.py              # M2 任務狀態機（READY→TAKEOFF→…→DONE/FAILED）與 heading-relative frame
├── m2_benchmark.py            # M2 自主任務 benchmark（輸出 m2_mission_report.json）
├── m3_sensors.py              # M3 感測器模型：IMU / optical-flow-like 速度 / ToF 高度（非 datasheet 數值）
├── m3_estimator.py            # M3 定位估計器：IMU 預測 + flow/ToF 修正（complementary，非 Kalman）
├── m3_benchmark.py            # M3 定位任務 benchmark（輸出 m3_localization_report.json）
├── requirements.txt
├── pytest.ini
└── tests/
    ├── test_protocol.py
    ├── test_flight_sequence.py
    ├── test_controller_safety.py
    ├── test_udp_integration.py
    ├── test_smoke.py
    ├── test_m0_physics.py     # 自由落體 / 懸停推力 / mixer 方向的物理 sanity tests
    ├── test_m0_benchmark.py   # M0 驗收：1.5 m 起飛 + 5 s 懸停
    ├── test_m1_motor_dynamics.py  # 一階馬達延遲步階響應
    ├── test_m1_measurements.py    # 量測雜訊：seed 重現性、零雜訊、合法旋轉
    ├── test_m1_robustness.py      # 質量/慣量/效率 perturbation、drag、不對稱暫態
    ├── test_m1_benchmark.py       # M1 驗收：10 個 case 的 robustness 矩陣
    ├── test_m2_mission.py         # M2 任務狀態機：phase 轉移、timeout、measured/truth 分離
    ├── test_m2_frames.py          # M2 heading-relative frame 投影
    ├── test_m2_benchmark.py       # M2 驗收：12 個 case 的任務矩陣 + heading 不變性
    ├── test_m3_sensors.py         # M3 感測器：符號慣例、body-frame 轉換、seed、rate、latency、dropout
    ├── test_m3_estimator.py       # M3 估計器：積分、scale/bias 漂移、dropout health、quaternion 合法性
    ├── test_m3_truth_isolation.py # M3 結構性 truth 隔離：stub 估計器證明 mission/controller 只吃估計值
    └── test_m3_benchmark.py       # M3 驗收：11 個 case + 長斷訊失敗測試
```

## 建議閱讀順序

如果你想從「模型如何產生推力」一路讀到「鍵盤如何讓飛機移動」，建議依下列順序查閱：

1. `models/quadrotor.xml`：先認識機體座標、質量/慣量、旋翼位置與 actuator。
2. `fly.py`：理解位置控制、SO(3) 姿態控制與四旋翼 mixer。
3. `ipc_protocol.py`：查看 Pygame 與 simulator 之間允許傳送的資料格式。
4. `simulator.py`：追蹤飛行狀態機、起降軌跡、手動 target 積分與 MuJoCo stepping。
5. `pygame_controller.py`：理解鍵盤焦點保護、按鍵映射、命令發送與遙測畫面。
6. `launch.py`：查看兩個獨立 process 如何一起啟動與結束。
7. `tests/`：用測試案例確認封包邊界、狀態轉移、安全條件與完整飛行流程。

一個持續按住 `W` 的命令會沿著這條資料流前進：

```text
pygame.key.get_pressed()
    → pressed_axes() 產生 normalized forward=1
    → ControllerLink.send() 編碼 CommandPacket
    → localhost UDP
    → LocalUdpTransport.receive_commands() 解碼與驗證
    → QuadrotorSimulation.accept_command() 過濾舊 sequence
    → FlightStateMachine.integrate_manual() 更新世界座標 target
    → QuadrotorController.step_controller() 計算四槳推力
    → MuJoCo mj_step()
    → TelemetryPacket 經 UDP 回到 Pygame 畫面
```

程式內的中文註解集中解釋「為什麼這樣做」、座標/符號約定與安全邊界；函式名稱與型別則保留英文，方便對照 MuJoCo 與控制理論文件。

## 系統需求與安裝

- Python 3.10+
- Linux、macOS 或 Windows
- MuJoCo Viewer 模式需要可用的 OpenGL/display
- `pygame-ce` distribution；module 名稱仍是 `import pygame`

Linux/macOS：

```bash
cd ~/rm_uav_lab/mujoco_uav
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell：

```powershell
cd path\to\rm_uav_lab\mujoco_uav
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

若同一環境曾安裝傳統 `pygame`，先執行 `python -m pip uninstall pygame`，避免它與 `pygame-ce` 覆蓋同一個 module。

## 一次啟動兩個視窗

```bash
cd ~/rm_uav_lab/mujoco_uav
source .venv/bin/activate
python launch.py
```

啟動後會看到：

```text
MuJoCo Viewer
    只顯示 3D 模擬並提供相機操作。

Pygame Controller
    唯一接收飛行鍵盤與按鈕輸入的視窗。
```

先點擊 Pygame Controller，使畫面右上方顯示 `CONTROL FOCUS ACTIVE`，再使用 WASD。若顯示 `NO CONTROL FOCUS`，所有連續命令均為零。

macOS 若 passive viewer 要求主執行緒 wrapper：

```bash
python launch.py --sim-python mjpython
```

也可以設定：

```bash
export MUJOCO_SIM_PYTHON=mjpython
python launch.py
```

`launch.py` 在任一子程序結束或收到 Ctrl+C 時會終止另一個子程序，避免留下孤兒 process。

## 分別啟動

終端 1：

```bash
python simulator.py
```

終端 2：

```bash
python pygame_controller.py
```

控制器可以先開；沒有 simulator 時顯示 `DISCONNECTED`，但不會崩潰。Simulator 也可以在沒有控制器時持續運作。

## IPC 設計

只接受 loopback address：

```text
Pygame → simulator commands:  127.0.0.1:14560，約 50 Hz
simulator → Pygame telemetry:  127.0.0.1:14561，約 25 Hz
```

兩個 UDP socket 都不阻塞 simulation/render loop。封包包含 `version`、單調遞增 `sequence` 與 monotonic `timestamp`；malformed JSON、NaN/Inf、未知 action、非 localhost 來源與超出 ±1 的 command 都會被拒絕。舊 sequence 會被丟棄，因此重複 UDP action 不會重複觸發。

命令是 normalized 高層輸入：

```json
{
  "version": 1,
  "sequence": 123,
  "timestamp": 12.345,
  "action": null,
  "forward": 0.0,
  "right": 0.0,
  "up": 0.0,
  "yaw": 0.0
}
```

`action` 只允許 `arm`、`disarm`、`takeoff`、`hover`、`land`、`reset`、`emergency_stop`。IPC 不包含單槳命令。

遙測包含 connection、flight state、位置、速度、roll/pitch/yaw、target、四槳推力與 command age。Pygame 會全部顯示。

## Pygame 按鍵

| 按鍵 | 功能 |
|---|---|
| W / S | 沿目前 yaw 前進 / 後退 |
| A / D | 沿目前 yaw 左移 / 右移 |
| R / F | 上升 / 下降 |
| Q / E | 左偏航 / 右偏航 |
| T | 平滑起飛；會自動 ARM |
| L | 受控降落 |
| H / Space | HOVER/BRAKE，捕捉並保持目前 pose target |
| M | ARM |
| N | DISARM；只允許低速地面狀態 |
| Backspace | RESET；只允許地面或 EMERGENCY_STOP |
| Shift + Escape | EMERGENCY STOP |
| Escape | 送出 neutral command 並關閉 Pygame，不會直接切馬達 |

Pygame 也提供 ARM、DISARM、TAKE OFF、HOVER、LAND、RESET、EMERGENCY STOP 按鈕。按鈕會依目前 state disabled；EMERGENCY STOP 必須在兩秒內點擊兩次確認。

## 焦點與卡鍵保護

每個 Pygame frame 都檢查 `pygame.key.get_focused()`，連續控制使用 `pygame.key.get_pressed()`，不依賴 OS key repeat，也不使用全域 keyboard hook。

發生失焦、最小化、切換到 MuJoCo Viewer 或退出時：

1. 本地 axes 立即清零。
2. 立即發出 neutral UDP command。
3. UI 顯示 `NO CONTROL FOCUS`。
4. 回到 Pygame 後，必須先完全鬆開 W/S/A/D/R/F/Q/E，才會重新顯示 `CONTROL FOCUS ACTIVE`。

這避免按住 W 切換視窗後命令卡住。

## 手動飛行語義

輸入由 simulator 依無人機當前 yaw 轉成 heading-relative 世界座標 target velocity，再以 simulation timestep 積分成位置 target：

```text
forward max speed:    1.0 m/s
vertical max speed:   0.6 m/s
yaw max rate:         60 deg/s
horizontal target:    ±10 m
altitude target:      0.15–5.0 m
yaw target:           [-π, π)
```

放開按鍵後停止積分並保留最後 target，原位置與 SO(3) 姿態控制器會在該處懸停。

## 飛行狀態機

```text
DISARMED
    ↓ ARM / TAKEOFF
ARMED_IDLE
    ↓ TAKEOFF
TAKING_OFF
    ↓ target reached and stable for 0.4 s
HOVERING
    ↔ MANUAL
    ↓ LAND
LANDING
    ↓ ground stable for 0.4 s
    ↓ motor ramp-down
LANDED
    ↓ automatic safe disarm
DISARMED
```

任何 powered state 都可以進入 `EMERGENCY_STOP`。只有在地面、低速且姿態合理時才能 RESET 回到 `DISARMED`。

### 起飛

- 驗證地面高度、線速度、角速度與姿態。
- 自動 ARM，捕捉目前 x/y/yaw。
- 以 3 秒 smoothstep 將高度 target 升到預設 1.2 m。
- profile 峰值上升速度受 duration 限制。
- `|z error| < 0.08 m` 且 `|vz| < 0.12 m/s` 持續 0.4 秒後進入 HOVERING。
- TAKING_OFF 期間忽略普通 manual axes，只接受 LAND 與 EMERGENCY STOP。

### HOVER / BRAKE

清除 manual axes、捕捉目前 x/y/z/yaw 並設成新 target，完全透過 controller 減速；不修改 MuJoCo pose 或 velocity。

### 降落

- 捕捉開始時的 x/y/yaw 並固定。
- smoothstep 峰值下降速度限制為約 0.32 m/s，接近地面自動減速。
- 綜合高度、垂直速度與 roll/pitch，接地條件需連續成立 0.4 秒。
- 接地後用 0.5 秒把現有 motor thrust 線性降到 0。
- 經 LANDED 自動轉成 DISARMED。
- 高度仍足夠時可按 H/Space 中止降落並懸停。

### ARM、DISARM 與 EMERGENCY

- ARM 只允許安全地面狀態。
- 飛行中普通 DISARM 會被 simulator 拒絕。
- EMERGENCY STOP 是唯一立即將馬達歸零的飛行 action；空中觸發會掉落。
- EMERGENCY_STOP 只能在確認落地後 RESET。

## 失聯保護

Simulator 使用本地 monotonic receive time，而不是相信封包 timestamp。

- 有效 command 超過 0.5 秒未收到：axes 歸零、捕捉目前位置與 yaw、進入 HOVERING。
- DISARMED/LANDED 失聯：保持 motor 0。
- LANDING 失聯：繼續已開始的受控降落。
- 最小版本不做自動降落；長時間失聯維持懸停。
- Pygame 關閉不會讓 simulator 崩潰或立即切馬達。

## CLI

Simulator：

```bash
python simulator.py
python simulator.py --headless
python simulator.py --headless --scenario takeoff_hover --duration 8
python simulator.py --headless --scenario takeoff_land --duration 14
python simulator.py --command-port 14560 --telemetry-port 14561
```

Controller：

```bash
python pygame_controller.py
python pygame_controller.py --host 127.0.0.1
python pygame_controller.py --command-port 14560 --telemetry-port 14561
```

Launcher：

```bash
python launch.py
python launch.py --headless
python launch.py --sim-python mjpython
python launch.py --command-port 14560 --telemetry-port 14561
```

舊的 `fly.py` 保留 core smoke/hover 相容性，但它的 viewer 沒有飛行 keyboard mode：

```bash
python fly.py --headless --trajectory hover --duration 6
python fly.py --trajectory hover
```

## 自動化驗收

```bash
python -m pytest tests/test_protocol.py -q
python -m pytest -q
python simulator.py --headless --scenario takeoff_hover --duration 8
python simulator.py --headless --scenario takeoff_land --duration 14
python m0_benchmark.py
python m1_benchmark.py
python m2_benchmark.py
python m3_benchmark.py
```

測試涵蓋：

- command/telemetry encode、decode 與 round-trip
- malformed JSON、NaN/Inf、out-of-range command
- 重複 action sequence 去重
- takeoff → hover 與 takeoff → land → disarm
- heading-relative forward command
- 飛行中 DISARM 拒絕與 EMERGENCY 零推力
- 0.5 秒 command timeout 回到 HOVERING
- Pygame focus loss、最小化與 key-release re-arm
- 真 localhost UDP command/telemetry round-trip
- 原始 mixer、位置、yaw 與 hover regression
- M0 物理 sanity tests：自由落體加速度、懸停推力 m·g/4、推力方向、
  roll/pitch/yaw mixer 產生的力矩符號
- M0 benchmark：起飛到 1.5 m 並懸停 5 秒的完整驗收門檻
- M2 任務狀態機單元測試：phase 轉移、連續穩定計時、timeout、
  measured-state 決策與 ground-truth 評分結構性分離、heading 投影
- M2 benchmark：起飛 → 前進 5 m → 煞車 → 懸停 → 降落的 12 case 驗收
- M3：IMU/flow/ToF 感測器模型、complementary 估計器、結構性 truth 隔離、
  11 case 定位任務驗收 + 長斷訊 loud-failure 測試

## M3 GPS-denied 定位：估計導航狀態

M0 驗證理想 plant/controller；M1 加入非理想物理與「truth+白噪聲」量測；
M2 用 measured state 完成自主任務；M3 則**移除直接位置/速度/姿態真值**，
改成一條最小可理解的 GPS-denied 定位鏈：

```text
MuJoCo truth ──→ IMU (gyro + specific force, 250 Hz)
             ──→ optical-flow-like body 速度 (50 Hz)
             ──→ ToF 高度 (50 Hz)
                     ↓
             LocalizationEstimator（IMU 預測 + flow/ToF 修正）
                     ↓
             EstimatedState → mission + flight controller

MuJoCo truth ──→ 評分 / 安全檢查 / 落地接觸判定（ONLY）
```

**M3 的感測器數值是工程測試值，不是 MicoAir MTF-02P 的 datasheet
性能。** 之後的 milestone 才會用量測過的硬體數據替換。

### 感測器模型（m3_sensors.py）

- **IMU**：ω_meas = ω_true_body + bias + 白噪聲（σ=0.002 rad/s）；
  specific force f = R_world→body · (a_world − g_world) + bias +
  白噪聲（σ=0.05 m/s²）。靜止水平時 accelerometer 讀到 body +Z 的
  +9.81 m/s²（量測的是支撐力而非重力本身），此符號慣例由測試鎖定。
  a_world 取自 free joint 的 qacc[0:3]（mj_objectAcceleration 在此模型
  不可用：沒有 force sensor 時 cacc 不會被計算，會靜默回傳零）。
- **Optical-flow-like**：輸出 body frame 水平速度 scale·v_body_xy +
  bias + 白噪聲（σ=0.03 m/s），不含任何絕對位置；**不是**影像級
  optical flow（無相機渲染、無 feature tracking）。支援 scale error、
  bias、dropout、固定 latency（timestamped queue，不用 sleep）。
- **ToF**：body 原點對地面（z=0 plane）的高度 + bias + 白噪聲
  （σ=0.01 m），有效範圍 0.05–8.0 m，範圍外 / dropout → invalid。
  注意落地後高度 < 0.05 m 時 ToF 合理失明，因此 estimator health 只在
  TAKEOFF..HOVER 階段作為 benchmark gate。

所有感測器以 physics step counter 決定取樣（IMU 每 2 步、flow/ToF
每 10 步，dt=0.002 s），seed 固定時 bit-identical 可重現。

### 估計器（m3_estimator.py）

刻意不用 Kalman filter；是可讀的 predict/correct：

```text
q ← q ⊗ exp(ω_meas·dt/2)                      # 姿態傳播（quaternion 正規化）
a_nav = R(q_est)·f_body + g_world             # 比力轉導航系
v += a_nav·dt ; p += v·dt + ½·a_nav·dt²       # 慣性預測
v_xy ← (1−α_f)·v_xy + α_f·(R(q_est)·v_flow_body)_xy   # α_f = 0.35
z   ← (1−α_t)·z + α_t·h_tof                            # α_t = 0.5
```

Estimator 有自己的 LOCAL navigation frame：啟動時 x=y=0、yaw=0
（local +X = 起飛時機頭方向），即使 MuJoCo world yaw 是 90°。沒有
磁力計 → gyro z bias 會造成真實 yaw drift；沒有水平位置感測器 →
x/y 只能靠積分估計速度得到，flow scale/bias 因此會累積成**真實的
位置誤差**。若任何時刻 x/y 與 truth bit-identical，代表 truth 洩漏，
M3 失敗。

Health：IMU 失效 > 0.05 s、flow > 0.5 s、ToF > 0.5 s 或內部狀態
NaN/Inf → healthy=False；benchmark 中止為 ESTIMATOR_UNHEALTHY，
**絕不 fallback 到 truth**。短斷訊（0.25 s）由慣性預測橋接。

### M2 與 M3 的差異

M2 的「measured state」本質仍是 truth + 白噪聲——每個通道都有真值
為中心。M3 的 EstimatedState 由感測器模型動態生成，**會漂移**：
estimator 以為的 5 m 與物理實際的 5 m 之差成為核心指標
（例：case2 flow scale +2% → est 5.099 m vs truth 5.011 m）。

### M3 benchmark

```bash
python m3_benchmark.py          # 11 個 case，輸出 m3_localization_report.json
```

Case 0 理想感測器（證明估計器架構本身正確）；case 1 nominal 噪聲；
case 2/3 flow scale/bias；case 4/5 flow/ToF 短斷訊 0.25 s；case 6
gyro z bias 0.1°/s；case 7 flow+ToF latency 20 ms；case 8 全部疊加
（含 M1 combined plant，seed 27）；case 9/10 初始 yaw=90°。

每個 case 的通過門檻（刻意容忍漂移，不要求完美 5.00 m）：
mission DONE、LAND 前 truth 前進位移 4.5–5.5 m、|truth 橫向|
< 0.30 m、est-vs-truth 高度 RMS < 0.15 m、最大傾角 < 15°、飽和
< 20%、無 NaN/Inf、無穿地、estimator 在主動飛行階段全程 healthy、
成功物理降落。

## M1 非理想 robustness

M0 是理想剛體/控制 baseline；M1 問的是：「當 plant 與量測不再完美時，
同一套控制器與任務架構是否仍然穩定？」M1 只加入溫和、可理解的非理想
因素，**不是**最終 RM 微型無人機的驗證物理模型，而是 ideal simulation
與日後 system identification / Sim-to-Real 之間的 robustness bridge。

### 非理想因素

- **馬達一階延遲**（`models/quadrotor_m1.xml`）：`<motor>` shortcut 換成
  等價 `<general dyntype="filterexact" dynprm="0.040 ...">`，實際推力遵循
  Ḟ=(u−F)/τ，τ=0.040 s（測試另覆蓋 0.020/0.080）。名稱、site、gear、
  ctrlrange、推力單位（牛頓）與 M0 完全相同。
- **空氣阻力**（M1 XML 內建，`density=1.2`、`viscosity=1.8e-5`）：
  MuJoCo 內建流體交互以等效橢球近似對機體 geom 施加與速度反向的
  阻力/黏性項；不含槳葉尾流、地面效應或升力。`PlantConfig(drag=...)`
  可在任一模型上開關。
- **質量/慣量不確定性**（`PlantConfig(mass_scale=, inertia_scale=)`）：
  ±10%。物理模型改變，但 controller 永遠使用 nominal 1.0 kg 與
  (0.018, 0.018, 0.030)——這正是「不確定性」的意義。
- **馬達效率不一致**（`PlantConfig(motor_effectiveness=)`，順序為
  FL/FR/RR/RL）：實際推力 = effectiveness × 指令推力，以 actuator
  fixed gain 實現。M1 nominal 不對稱 case 依馬達名稱明確定義為
  **FL=0.97、FR=1.00、RR=0.99、RL=1.02**（tuple `(0.97, 1.00, 0.99, 1.02)`
  對應 actuator 順序 FL/FR/RR/RL），會在起飛時產生可量測的 pitch/yaw
  擾動，由控制器回授吸收。tuple 順序由測試依 actuator 名稱鎖定，
  不可只依賴文字描述。
- **量測雜訊**（`NoiseConfig` + seeded `MeasurementModel`）：位置
  σ=0.010 m、速度 σ=0.020 m/s、姿態以小旋轉向量擾動 σ=0.2°
  （保證仍是合法旋轉，不直接對 quaternion 分量加噪）、角速度
  σ=0.01 rad/s。雜訊只進入控制器看到的 measured state；ground truth
  保留給狀態機、安全檢查與 metrics。相同 seed 完全可重現。
- **高度積分項**（M1 對控制器的唯一修改）：純 PD 在 ±10% 質量下有
  恆定誤差 e=Δm·g/kp_z=0.196 m（實測），導致永遠無法進入 HOVERING。
  因此在垂直通道加入小積分（ki_z=1.5，積分貢獻限幅 ±2.0 m/s²），
  消除恆定力偏差；M0 全部測試與 benchmark 維持通過。

### M1 benchmark

```bash
python m1_benchmark.py          # 10 個 case，輸出 m1_robustness_report.json
```

每個 case 固定一組 plant 參數跑完整 production path（action → 狀態機 →
控制器 → mixer → actuator → MuJoCo → measurement → 控制器），起飛到
1.5 m 後懸停 5 秒。Case 0 為 M0-like 參照；case 9 為全部非理想因素
疊加（seed 27，完全可重現）。

每個 case 的通過門檻：final altitude error < 0.15 m、hover RMS < 0.10 m、
水平漂移 < 0.15 m、起飛暫態後 roll/pitch < 7°、懸停水平速度 < 0.30 m/s、
懸停滿 5 s、無 NaN/Inf、無穿地、無持續 actuator 飽和（< 20%）。

## M2 自主任務：起飛 → 前進 5 m → 煞車 → 懸停 → 降落

M0 驗證理想 plant/controller，M1 驗證非理想 robustness；M2 問的是：
「同一條 production path 能否完成一段有限距離的自主任務？」任務圖：

```text
READY → TAKEOFF → SETTLE → FORWARD → BRAKE → HOVER → LAND → DONE
                          （任何階段 timeout / 異常 → FAILED，附明確原因）
```

### Measured-state 決策 vs ground-truth 評分

M2 的核心規則：**mission 狀態機只看 measured state**（含 M1 量測雜訊），
ground truth 只用於 benchmark 評分、安全檢查與 NaN/runaway 偵測。
起飛完成、前進 5 m 到達、煞車完成、懸停穩定都由量測值判定——
MissionStateMachine 的 API 結構上不接受 truth state。因此報表刻意分開
記錄「飛機以為的位置」與「實際位置」（例如 combined case 在 LAND 前：
measured 5.122 m vs truth 5.113 m）。這個差距是日後 estimator 工作的
核心指標，不可合併成單一「距離」。

### Heading-relative 任務座標

「前進 5 m」定義為**任務起始時機頭方向的 5 m**，不是世界 +X。任務開始
時由 measured state 記錄 p0_xy 與 yaw0，定義：

```text
h = [cos yaw0, sin yaw0]   # 起始航向單位向量
l = [-sin yaw0, cos yaw0]  # 橫向單位向量
forward_progress = dot(p_xy - p0_xy, h)
lateral_error    = dot(p_xy - p0_xy, l)
```

yaw0 = 0° 時世界軌跡沿 +X；yaw0 = 90°（case10/11）時沿 +Y，
兩者的 projected forward displacement 都 ≈ 5 m。

### 速度命令剖面

FORWARD 依 measured 剩餘距離產生距離感知的速度命令：
remaining > slowdown_distance（2.0 m）時巡航 0.8 m/s；進入減速段後
v = max_speed × remaining / slowdown_distance，並以 minimum_approach_speed
（0.05 m/s）做下限。到達門檻後命令歸零進入 BRAKE，要求 measured
水平速度 < 0.20 m/s 連續 0.4 s 才算煞車完成，之後懸停 1.0 s 再降落。

注意：本專案的高層介面是 position-mode（速度命令被積分成位置 target
再由控制器追蹤），target 會「領先」機身約 v × τ_cascade。因此減速段
必須在機身到達前足夠早開始（slowdown_distance 需大於巡航領先量
≈ 1.1 m，實測 1.0 m 會衝到 5.46 m），minimum_approach_speed 也不能
太大（0.15 m/s 時 target 凍結後機身仍多走約 0.44 m，實測超出
5.3 m 門檻）。這兩個參數是任務層修正，控制器本身維持 M1 驗證值。

### M2 benchmark 與通過門檻

```bash
python m2_benchmark.py          # 12 個 case，輸出 m2_mission_report.json
```

Case 0 為 nominal 參照；case 1–9 逐一疊加 M1 非理想因素（馬達延遲、
質量/慣量 ±10%、drag、量測雜訊、馬達 mismatch，case 9 為全部疊加、
seed 27）；case 10/11 驗證 yaw0 = 90° 的 heading 不變性。每個 case
的通過門檻：mission DONE、truth 起飛高度誤差 < 0.15 m、LAND 前
truth 前進位移 4.7–5.3 m、|truth 橫向位移| < 0.20 m、進入 HOVER 時
truth 水平速度 < 0.30 m/s、最大傾角 < 10°（robust case < 15°）、
飽和比例 < 20%、無 NaN/Inf、無穿地。

M2 仍然不是最終 RM 微型無人機的物理模型；它是 estimator / 定位層
（M3）之前的最後一個 ground-truth-scored 任務里程碑。

## M0 驗證

M0 的目的是在沒有任何學習演算法之前，先證明「模型物理 + 控制器 +
狀態機」是可信的 baseline。驗證分兩層：

1. `tests/test_m0_physics.py`：直接對 MuJoCo plant 施力，驗證自由落體
   加速度等於 −g、總推力 m·g（每槳 m·g/4 = 2.4525 N）時加速度為零、
   增大總推力向上加速、以及 roll/pitch/yaw 差動推力產生的角加速度
   符號與大小符合 allocation matrix 的解析預測（τ = I·α）。
2. `python m0_benchmark.py`：只透過 TAKEOFF action 與控制器閉迴路到達
   1.5 m，狀態機宣告 HOVERING 後量測 5 秒懸停，輸出報告與
   `m0_hover_report.json`。驗收門檻：final altitude error ≤ 0.10 m、
   hover RMS error ≤ 0.10 m、水平漂移 ≤ 0.10 m、roll/pitch ≤ ±5°、
   無墜毀、無 NaN/Inf、懸停滿 5 s。pytest 中的
   `tests/test_m0_benchmark.py` 會重跑同一個 benchmark 作為 milestone gate。

## 高層動作介面（vx, vy, vz, yaw_rate）

IPC 上的四個 normalized 軸 `forward / right / up / yaw` 刻意設計成與
「期望速度」一一對應，而不是馬達命令。換算（ψ 為當前 yaw，世界座標
+Z 向上）：

```text
vx       = 1.0 m/s  * (forward * cos ψ + right * sin ψ)
vy       = 1.0 m/s  * (forward * sin ψ - right * cos ψ)
vz       = 0.6 m/s  * up
yaw_rate = 60 deg/s * yaw          # 正號為逆時針（向左轉）
```

反向換算（例如未來的 trajectory controller 或 policy 輸出速度命令）：

```text
forward = (vx * cos ψ + vy * sin ψ) / 1.0
right   = (vx * sin ψ - vy * cos ψ) / 1.0
up      = vz / 0.6
yaw     = yaw_rate / (60 deg/s)
```

語義上這是 position-mode：simulator 把 vx/vy/vz/yaw_rate 以 simulation
timestep 積分成位置/航向 target，再交給位置 + SO(3) 姿態控制器追蹤；
放開輸入（全零）時 target 停在原地懸停。未來的軌跡控制器、神經網路
policy 或 companion computer 只需要輸出 (vx, vy, vz, yaw_rate)，經過
上表正規化後即可沿用同一條 IPC 與控制管線，永遠不需要直接碰四個馬達。

## 目前限制

- M3 已有最小定位估計器（IMU 積分 + flow/ToF 修正），但不是 EKF：
  沒有 bias 估計、沒有磁力計/航向觀測、感測器模型不含真實 optical
  flow 的紋理/光照依賴或 ToF 的表面材質依賴。
- 馬達以一階 lag 近似，沒有真實槳葉氣動、ground effect 或電池電壓
  衰退；drag 為 MuJoCo 等效橢球流體近似。
- UDP 僅供同一台機器的簡單控制，不是 MAVLink，也沒有加密或遠端網路支援。
- 失聯策略是懸停，不會自動返航或自動降落。
- 這是易懂、可擴充的 simulation baseline，不代表實機飛行安全性。
- 不依賴 ROS、ArduPilot、PX4 或其他大型飛控框架。

## 場地碰撞重建

```bash
python -m rm27_sim.simulation.field_collision /path/to/rmuc2027_battlefield_mjcf/model.xml artifacts/field-collision
```

輸出目錄必須尚不存在。工具從 `visual_*` mesh 的實際世界座標建立表面碰撞，
輸出 `collision_assets.xml`、`collision_geoms.xml` 和含來源雜湊的 `manifest.json`，
不直接寫入輸入場地。輸出 geoms 使用場地既有的 `collision` default class。
採用連通面、平面誤差檢查、保留凹形及孔洞的凸分區，避免整件 AABB 填實通道。
預設平面偏差上限 1 mm、薄殼厚 5 mm、輪廓簡化 2 mm；省略面積小於
0.001 m² 的平面片，填平無法容納直徑 10 mm 圓盤的緊固孔。
薄殼設定 `priority=1`、`solref=".004 1"`，防止與動態物體預設軟接觸混合後穿透；
這是 2 ms 步長下的工程接觸設定，並非實測材料參數。更高速度須另行驗證。
`shapely` 與 `mapbox-earcut` 列於 `requirements-simulation.txt`。

若場地旁有 `collision_details.json`，生成器會自動讀取以來源雜湊鎖定的細節設定；
也可用 `--detail-config FILE` 指定。RMUC2027 設定保留兩側基地綠燈的獨立凸形
碰撞，並讓正面裝甲板及前框薄殼向內延伸、外表面對齊可見模型。
凸形模式逐一處理連通部件並檢查每個來源三角面到凸包面的誤差，超限即失敗，
不會將分離部件連成一塊。來源雜湊變更、缺少來源或未命中裝甲板選取範圍也會失敗。

## PX4 first-flight integration

`python -m rm27_sim.autopilot.first_flight --help` describes the bounded fixture
for a separately owned mission running against a local PX4 SITL instance. Install
this package with `python -m pip install -e '.[sitl]'` and install the matching
`rm27_px4_sitl` backend from
[rm27_drone_px4](https://github.com/shiuhou/rm27_drone_px4). The backend must support
the actuator-recording callback. Its source hashes are recorded with each run;
an older installed wheel is not made current by editing its source checkout.

Supply explicit `--aircraft`, `--firmware`, `--mission`, `--config` and a new
`--output` directory. Aircraft registry/payload, compiled PX4 firmware, mission
entry and reviewed mission configuration are external inputs, not downloads or
assets bundled with this component. In the integration workspace, see
[`onboard/README.md`](https://github.com/shiuhou/rm27_drones/blob/main/onboard/README.md)
for the complete command and the mission's lifecycle/admission requirements.
`--external-mission` publishes configuration for a separately launched mission;
its fixture and mission IPv4 endpoints must be explicit.

The fixture checks ASM2 1.0.0 / 142 g / collision proxy 0.1.0 and the registered
MuJoCo version (retained checks use 3.12.0). It preserves geometry, full inertia
and actuator dynamics, selecting the registered 1 ms free-flight step. It keeps
the established single-step integration path; no batch-step or engine patch is
included. The 0.1 ms contact profile is a different model condition.

`--profile flow`, `mtf`, `flow_no_mag` and `mtf_no_mag` select the PX4 backend's
numerical flow/range sensor profiles. Their EKF2 aiding is separate from GPS/EV
and from the simulator truth used for independent scoring. These profiles are
not image-derived optical flow, sensor calibration or hardware qualification.
`--scene flat` uses the bounded flat fixture; `--scene native` retains the
registered native field corridor, including crossing geometry and its ground
reference. The native route's full-flight performance remains unresolved; the
existing failed result must not be replaced by passing geometry/unit checks.

Optional rendered bearings use `--visual-detector` and `--vision-config`, the
separately installed `rm27_tracking` recording package and its compiled
`dart_rgb_stream` host detector. `--marker-light` changes only the declared
rendering emission, retaining source geometry and collision. The three
`configs/visual_*.json` profiles support the retained helper checks and require
their pinned external scene. `visual_heading` and `px4_hover` are included for
their measurement/navigation helpers; their legacy experiment runners are
outside this first-flight entry's supported scope. Those runners also need the
unpublished MicroPlant MJB/normalized-actuator integration, which is not included
here. Passing helper checks does not qualify those entry points.

Each output retains model/config/source identities, numerical sensor settings,
mission evidence, PX4 logs, independent truth and `actuator_commands.jsonl`.
The journal covers startup zeros and each completed HIL command application,
with FC timestamps, simulation intervals, host boundaries and motor mapping.
Fresh zero rotor activation is a declared initial condition, not measured rotor
state. Missing, incomplete or changed evidence cannot qualify a run.
`--assess-output` reassesses saved evidence without launching a flight.
Saved-reference and rate-response missions retain their own endpoint/hold and
response assessments; they do not establish full-curve or contact qualification.

`SceneClearance` also accepts a compiled model with explicit aircraft body,
private static-scene data and a query-frame transform. It preserves nonaircraft
joints and queries geometry without mutating or integrating the live model.
Frozen obstacle poses are not future-motion predictions.

The focused component checks below do not launch PX4 or a flight. External-asset
checks accept `RM27_INTEGRATION_ROOT` to locate the existing shared aircraft,
detector and configuration; if absent, those checks report skips. The variable
does not add the integration workspace to Python imports.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl \
  python -m pytest -q tests/test_first_flight_plant.py tests/test_first_flight_recording.py \
  tests/test_visual_sensor.py tests/test_scene_clearance.py tests/test_vision_observer.py \
  tests/test_visual_heading.py tests/test_vision_validation.py tests/test_onboard_camera.py \
  tests/test_px4_hover.py tests/test_field_migration.py
```

Report headless component checks, headless closed-loop SITL, live-view simulation
and hardware results separately. Passing these tests does not authorize or
qualify firmware changes, device operations or real flight.

## Shared real-camera test videos

[Shared video catalog](data/shared_vision/README.md) provides four user-supplied
real drone-camera MP4 fixtures, hashes, reported capture settings, decoding checks
and replay instructions. `data/shared_vision/` is a relative link to the shared
RM27 dataset, with one physical copy; videos are local data, not included in a
standalone clone. Keep derived test outputs separate from these inputs. See the
catalog for exposure-mapping and synchronized-IMU/timestamp limitations.

## Shared M3C and MaixCAM2 board references

[Shared board catalog](data/shared_m3c_board/README.md) provides the user-supplied
M3C/MaixCAM2 schematics and 3D/mechanical files, with a SHA-256 manifest.
Use `data/shared_m3c_board/raw/` from this checkout; all local aliases share one
physical collection. Match the document to the actual board revision. Raw files
are local references supplied separately from Git clones; see the catalog for paths.

## Shared RM27 aircraft model

The current shared simulation aircraft is **ASM2 v1.0.0 (142 g)**.
For new MuJoCo work, use the **v0.1.0 collision proxy** from the
[shared aircraft catalog](data/shared_aircraft/README.md).
Existing experiments retain their pinned model and configuration.

## ASM2 非 RL 接觸與恢復工程對照

研究流程為視覺辨識定位目標裝甲板、以指定姿態用機腹接觸片受控接觸、分離並恢復穩定飛行與估測。此入口先評估真值與合成估測兩種工程條件，使用同一組交接、控制、物理與評分條件比較固定參考和線上重規劃。見 [規格](.agents/docs/SPEC.md)、[設計](.agents/docs/DESIGN.md) 與 [路線圖](.agents/docs/ROADMAP.md)。

從模擬器根目錄、已配置 MuJoCo 3.12 和共用資產的位置執行：

```bash
env -u PYTHONHOME PYTHONPATH="$PWD/packages/physics/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/shiuhou/venvs/mujoco/bin/python -m rm27_sim.experiments.asm2_contact \
  --output artifacts/asm2_contact_recovery/new_run
```

預設保留目標附近的原生場地幾何及全部 ASM2 碰撞體。`--full-field` 選擇完整場地，`--prepare-scene` 只組裝場景，`--compiled-scene` 重用已核對雜湊的組裝結果。可重複傳入 `--case`，每個選定案例都跑固定和線上兩個模式。每次使用新目錄。比較結果為 `summary.json`，其中 `first_contact` 為實際求解器事件，`contact_preview` 為規劃投影，`APPLIED` 表示新參考已生效。未通過的工程驗收退出碼為 1。每條軌跡可使用既有 MuJoCo 播放入口。

```bash
env -u PYTHONHOME -u PYTHONPATH /home/shiuhou/venvs/mujoco/bin/python -m rm27_sim replay \
  artifacts/asm2_contact_recovery/new_run/nominal_online --camera follow --speed 0.5
```

回放讀取記錄狀態。這組基線的接觸事件來自 MuJoCo 求解器，視覺閉環、估測恢復及 PX4 仍須獨立驗證。


## ASM2 連續感測接觸／恢復與估測重放

連續物理整合入口使用同一 M3 感測估測、現有線上規劃、native scorer 及 BNR。從有激勵的 preflight 歷史初始化，不從真值姿態開始；配置在 `configs/asm2_integrated.json`。需本機已登記 ASM2 資產及凍結 `artifacts/asm2_contact_recovery/scene_base_01` 場景。每次使用新輸出目錄：

```bash
env -u PYTHONHOME PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$PWD:$PWD/packages/physics/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl \
  /home/shiuhou/venvs/mujoco/bin/python -m rm27_sim.experiments.asm2_integrated \
  --output artifacts/asm2_integrated/manual_online --method online
```

`--method fixed` 做相同起點固定參考對照，`--case <case.json>` 指定 seed／起點／模型擾動。結果含完整 `trajectory.npz`、`model.mjb`、取得／送達時刻、估測與離線真值、接觸對及命令。可用 `python -m rm27_sim replay <輸出目錄> --camera follow --speed 0.5` 重播同一物理軌跡。這是合成感測閉環研究：靜態目標地圖不是視覺辨識，`usable` 不是已校準信心；合格首觸也不代表分離或恢復成功。預設不採用實驗性的排程分離或短時平面間隙排序。

可選 R3 工程候選使用同一命令加上 `--config configs/asm2_recovery_planning.json`。它從當前估測搜尋板面offset候選，檢查有限接觸片的短時投影餘量，沿預測接觸窗口排程既有分離動作；排程不是IMU已觀測接觸。0.5°姿態／3mm位置等數字是名義stress假設，沒有校準誤差保證；7° stress另作拒絕試驗。候選預設不取代原baseline，正式結果以native scorer、完整接觸歷史和1s保持判定。候選每次主機上限180s，研究批次另有總預算，不自動擴展。

本機R3證據在 `artifacts/asm2_r3/`：`comparison.json`分列四方法與完整結果，`handover_map.json`只表示採樣參考可行性，`forecast_*`是從估測初值／命令motor模型開始的離線原生預測，不是sensor閉環驗收或30ms線上運算。`forecast_sources.json`及每案source copies保存實際版本；`.agents/runs/asm2_r3/batch.py`接受一次性jobs JSON，輸出目錄已存在時拒絕覆寫。以同一環境執行`.agents/runs/asm2_r3/evaluate.py`重建離線統計；原失敗與舊留出保留。成功／失敗回放仍用上方既有replay入口。

以下獨立估測重放重用 M3 IMU predict，以取得時刻的外部 p/v 互補更新；該重放入口不讀 MuJoCo 真值、不發送恢復命令。需先存在本機生成的合成 sensor 錄製，每次指定新輸出目錄：

```bash
env -u PYTHONHOME PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$PWD:$PWD/packages/physics/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/shiuhou/venvs/mujoco/bin/python -m rm27_sim.experiments.asm2_estimation_replay \
  --sensors artifacts/asm2_r22b/sensor_recordings_02/development_01__aided_oracle_event/sensors.jsonl.gz \
  --output artifacts/asm2_r22b/manual_sensor_replay --mode external_aided
```

改用 `--mode imu_only` 可移除外部輔助。`--config configs/asm2_state_estimation.json` 可明示配置。輸出包含各通道估測、取得／送達／代表狀態時刻、generation、validity、covariance 狀態及被動 supervisor；未取得初始姿態對準時數值保持 invalid。當前結論為 R2.3 NO-GO；合成外部 p/v 不是 VIO，局部 yaw gauge 不是世界航向觀測。詳見 `.agents/docs/ASM2_ESTIMATION_MODES.md` 和本機 `artifacts/asm2_r22b/analysis_01.md`。
## sysid.tools original browser workflow

`node rm27_sim/experiments/sysid_tools_browser.mjs MANIFEST.json --out NEW_DIRECTORY`
automates the original sysid.tools page and pinned WASM through model input,
file parsing, thrust selection/time-constant scan, inertia and yaw coefficient.
It preserves raw website sources, settings, screenshots and output JSON without
substituting the Python fitter. Requires Playwright and Chromium; set
`PLAYWRIGHT_MODULE` and `CHROMIUM_PATH` for an external installation.
The parent workspace's `data/flight_logs/quad-132p6g-sysid-tools.json` is the
example manifest. Completion is separate from physical validity: negative
inertia and its downstream yaw result remain explicitly unqualified.

### Run the accepted motor fit in MuJoCo

For the current 142 g batch, use `python -m rm27_sim.experiments.sysid_log_validation
MANIFEST.json --sysid-run ORIGINAL_WEBSITE_OUTPUT --out NEW_DIRECTORY` instead.
It consumes the exact frozen website result, checks source hashes/mass/CAD motor mapping,
and compares the supplied CAD full inertia with physically admissible website diagonal inertia.
Both cases use the same website motor fit and yaw coefficient; no Python refit or default-model edits.
Native acceleration timestamps determine thrust scores. Low-rate acceleration is disclosed as a
BLOCKED result under the existing 25 ms gate; its optional exploratory plots/replay do not qualify
the model. Motor, gyro and attitude gap checks remain 25 ms. This headless entry also saves a
four-second airborne pulse demo. The parent workspace's current manifests are
`data/flight_logs/asm2-142g-1115_2-{identification,sysid-tools}.json`; its flight-log README
contains the complete commands and batch-specific limitations. Inputs are external to this package.

The following independent 132.6 g profile and its results are historical:

From the parent workspace root, use its explicit independent profile and the
original website result:

```bash
/home/shiuhou/venvs/mujoco/bin/python -m rm27_sim.experiments.sysid_motor_demo \
  --profile data/aircraft_models/quad-132p6g/models/v0.1.0/plant.py \
  --sysid-result artifacts/quad-132p6g/2026-11-18_sysid-tools-complete-verified/raw-result.json \
  --view
```

This four-second **open-loop** demo begins at airborne hover (35 cm), commands
+8% trim thrust during 1.0–1.4 s, −8% during 1.4–1.8 s, then returns to trim.
It uses the exact website thrust polynomial and motor lag through the profile's
existing `QuadPlant.step()`. `--mode hover` holds trim instead; omit `--view` for
headless execution. There is no flight controller or takeoff sequence. Small
drift is expected without feedback. Standalone users supply their own explicit
profile and result paths; the parent data/artifacts are not bundled here.

Each run creates a new timestamped directory under `artifacts/quad-132p6g/`
(or a new `--output` directory) with `trajectory.csv`, `summary.json` and a copy
of the input result. The summary distinguishes accepted fits, retained provisional
inertia/COM/yaw and unused website inertia/yaw, and checks source file hashes.
Only runtime motor parameters are replaced: v0.1.0 and the 142 g default are
unchanged. `passed` means execution/integrity checks, not model accuracy.
The viewer is passive; it does not add flight controls. Viewing only a generated
MJCF through `rm27_sim view` bypasses this normalized-command motor-lag loop.

## PX4 ULog offline workflow (auxiliary, not sysid.tools)

`python -m rm27_sim.experiments.ulog_identification inspect LOG.ulg` inventories
an original PX4 log. `run MANIFEST.json --out NEW_DIRECTORY` fits only declared
training intervals, freezes candidate parameters, and performs headless held-out
MuJoCo replay with per-motor ESC comparisons, CSV, plots and an error report.
Install optional analysis dependencies with `pip install -e '.[ulog]'`.
For intake without fitting or simulation, use
`python -m rm27_sim.experiments.ulog_identification quality LOG.ulg OTHER.ulg --out NEW_REPORT.json`.
This hashes inputs, counts duplicate content once, reports missing topics/fields,
logger dropouts, timestamp gaps and candidate continuous intervals, then applies
the existing `FlightLog.sample` data gate to 0.5 s analysis windows with 0.3 s
warmup. The named `px4-native-identification-25ms-v1` profile keeps the existing
25 ms high-rate coverage limit, including acceleration and per-motor ESC data;
battery/land telemetry retains its existing separate rules. Window selection is
conservative, not exhaustive. `parse_status=PASS` does not imply suitable data:
`identification_data.status=PASS` only means at least one inspected window passed
this data gate; excitation, fit/held-out selection, parameter identifiability and
model accuracy remain untested. Exit code 2 means a source was unreadable or
blocked for this profile; the JSON still records every input. Existing reports
are never overwritten. Complete packet boundaries cannot prove that an entire
flight was recorded. Original logs remain unchanged.
The manifest must pin the original logs and explicit external ASM2 profile/assets;
the parent workspace keeps its example in `data/flight_logs/quad-132p6g-identification.json`.
This entry does not write vehicle/model defaults, export hardware parameters or
qualify model accuracy. It requires the selected four-rotor `QuadPlant` profile,
not Non-RL/RL code or historical artifacts. See the parent flight-log README for
the batch selection procedure. Existing simulator interfaces remain unchanged.

### Local first-flight integration

`python -m rm27_sim.autopilot.first_flight --help` runs the existing parent first-flight
mission in a separate process against a loopback-only PX4 instance. Supply explicit
`--aircraft`, `--firmware`, `--mission`, `--config` and a new `--output` directory.
The parent [first-flight usage](../../onboard/README.md#pc-asm2-光流測距首飛驗證) gives the complete command.
Standalone Sim users must provide those external inputs; this entry does not download them.

It verifies ASM2 1.0.0 / 142 g / proxy 0.1.0 assets, retains geometry and full inertia,
and selects the registered 1 ms free-flight step. The simulated EKF2_MIN_RNG uses
the geometry-derived resting range rounded to MAVLink centimetres (0.02 m), not
the 0.01 m sensor minimum; this is no measured mounting calibration. The historical 0.1 ms contact
profile is distinct. Existing PX4 numerical flow/range sensors feed EKF2 without
GPS/EV; simulator truth is recorded independently and never sent to the mission.
`summary.json` requires mission completion, complete sampled physics evidence,
continuous logged aiding throughout the armed interval, and unchanged source identity.
Missing evidence is BLOCKED. This is no contact, real optical-flow, calibration,
hardware, or full-mission qualification. Offline checks are
`tests/test_first_flight_plant.py` and `tests/test_first_flight_recording.py`.

The fixture also saves `actuator_commands.jsonl` through the optional callback
in the current PX4 backend; rebuild that backend into a new isolated wheel first.
The journal covers startup zeros and every completed HIL application from t=0,
with original FC timestamps, actual simulation intervals, host boundaries and
the compiled motor-order/normalized-to-force-target mapping. Declared fresh
zero activation is an initial condition, not sampled rotor truth. Successful
capture requires a contiguous prefix and disk contents matching the bytes
written; incomplete or modified capture cannot qualify the fixture. The journal
does not manufacture G0 authority or turn a PX4 rate request into direct-motor
history. The parent's [reference-04 capture](../../artifacts/autonomy-reference-04/report.html)
passes the unchanged 1 cm / 2 s sampled hold with recording enabled: 16,727
contiguous application intervals, including eight startup zeros, cover 66.908 s.
This verifies that named headless closed loop and the complete capture; the
recorder's causal timing overhead has not been separately measured.

The shared `SceneClearance` query helper accepts either its existing MJB path
or an already compiled model. The latter supports explicit `aircraft_body`,
private `static_scene_data`, and `query_world_from_source=(R, t)` bindings, so a
PX4 scene with a preceding carriage joint and a body named `drone` need not be
renamed or reset. Queries copy only scene poses, preserve aircraft-local geometry,
and never mutate or integrate the physical model. Frozen obstacles are not
future-motion predictions. The parent PX4 scene adapter separately binds the
actual same-capture target plate and geometry provenance.

The same fixture accepts the parent's explicit `reference_mission.py` entry for
a saved Non-RL reference through PX4 body rates and collective thrust. Sim does
not import its planner or tracker. It independently decodes the pinned saved
polynomial endpoint and checks the original 1 cm tolerance throughout the
recorded 2 s terminal hold, before the ordinary position SETTLE stage. This
sampled hold is separate from the first-flight tolerances, full-curve tracking,
and contact/recovery qualification. See the [reference usage and current
result](../../onboard/README.md#保存參考的-px4-追蹤候選).
The explicit roll-reference adapter declares its model identity as data. Before
launch, the fixture checks the local PX4 binary and commit, actual aircraft
registry/metadata, and physics/control periods. It merges the declared model
parameter expectations into the existing read-only admission; mismatches fail
without tuning PX4. The resulting 81-parameter profile and all source hashes
are saved with the run. This local binary check does not attest a remote device.

An explicit `rate_response_mission.py` / `rate_response` configuration selects
the parent's fixed 2.6 s, ±0.1 rad/s roll diagnostic. It uses the same aircraft,
takeoff, health, controller-release admission, SETTLE and LAND lifecycle. The
fixture binds the diagnostic's model hashes to the simulated aircraft and scores
the preceding and final position holds separately from rate response. Its PASS
is lifecycle/physical/fusion evidence; the independent ULog response assessment
has a separate result. See [the diagnostic command and measured
result](../../onboard/README.md#小幅角速度響應診斷). No saved-reference or contact
qualification transfers from this single-axis diagnostic.
