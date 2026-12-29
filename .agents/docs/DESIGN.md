# RM27 模擬器設計

## 現行 ASM2 · 從模型身分追到評分輸入

下圖沿 [asm2.py](../../rm27_sim/simulation/asm2.py) 追蹤仿真和記錄端。箭頭表示資料依賴。控制端可讀的感測資料另由各任務入口決定。

```mermaid
flowchart TD
    A["aircraft.json 的預設 XML"] --> B{"compose_scene 核對 SHA-256"}
    B -->|不符| E["拒絕建場"]
    B -->|相符| C["組合機體與場地"]
    F["機體資料和場地配置"] --> C
    C --> D["仿真步進"]
    D --> G["ContactScorer.active 取得接觸紀錄"]
    P["ContactOutcomePolicy 選擇禁用分類"] --> H
    G --> H["interval_stream_row 建立區間紀錄"]
    D -->|步前與步後狀態| H
    H --> I["保留幾何、事件及所啟用的淨空資料"]
```

[評分測試](../../tests/test_asm2_scoring.py) 覆蓋原預設、具名策略和缺少幾何距離的區間。

## Current component boundary (2026-11-13)

Shared native execution/scoring lives in `rm27_sim.simulation.asm2`, geometry
queries in `rm27_sim.simulation.clearance`, and sensor/replay code remains here.
Canonical planning, guidance, M3 estimation, recovery adaptation and ASM2
orchestration live in `../rm27_non_rl/rm27_non_rl`. The historical APIs described
below forward to that component; shared native/sensor imports do not depend on
it. Historical evidence and original scorer/physics semantics remain frozen.

## 連續感測飛行整合

`asm2_recoverability.footprint_reserve` 為可選reference預檢：各頂點位置與瞬時材料點速度投影至板面，檢查宣告coast窗口內二次座標的端點及內部極值；加入位置／速度／姿態stress與固定角速線性化餘項。所有候選先通過既有力、速率、馬達與接觸順序檢查，再以有限餘量排序。`release_profiles`重用原候選架構，允許各候選duration與surface-alignment offset；預設未開啟時保留舊路徑。初始交接可複製tracker檢查首拍姿態回授及限幅，不將當前tracker狀態誤當成未來線上splice狀態。

`native_forecast`是有界離線候選模型工具，從明示估測初值、命令推算activation和tracker history開始，連續原生積分跨過首觸，保存全部integration state；不在接觸時reset。其模型狀態回授與假設event延遲不代表可部署感測器。實際完整候選評估仍使用`asm2_integrated`的SensorRecorder→M3→FlightRuntime；模型預測和實際閉環輸出分開，不能以模型無碰撞保證真實或感測仿真成功。

既有排程分離可選`earliest_window_s`參考時鐘及非負`scheduled_release_offset_s`，預設仍使用原`time_s`且不啟用排程。排程與IMU事件分開記錄，首觸phase gate、馬達、BNR及安全判據保持。實驗trace另存實際採用的reference preview、tracker預測motor activation及換軌拒絕原因；summary分列runtime更新與原生步進／感測／評分合計耗時。

`asm2_flight_alignment` 只讀已送達的 IMU 與外部速度，對齊連續慣性比力積分與外部速度加重力積分。去均值消去未知初始速度，正交 SVD 解出局部慣性框架到 external world 的旋轉；不讀機體真實姿態。這要求非共線激勵與已定義的外部世界垂直軸，殘差不是校準 covariance。`SensorOnlyEstimator.initialize_flight_history` 在最後可用 external acquisition 時刻插入對準及 p/v 更新，再沿原量測時間重放至當下，後續沿用 M3 predict 與互補修正。

`asm2_integrated.FlightRuntime` 只擁有量測佇列、估測器、supervisor、登記地圖和原控制／規劃器。外層 `run` 擁有 Plant、SensorRecorder、scorer 和離線評分，完整狀態始終原生積分。handover 重用 Septic／ApproachTracker；可選 measured-start 的接觸參考及已有 blend 機制接續同一軌跡。換軌在登記 lead time 後真正採用，拒絕與未採用候選不算成功。

正式 supervisor 的 trusted 判定不變；合成實驗另開 `simulation_execution`，保持 capability.trusted=False，允許健康、frame、epoch、時鐘通過的 synthetic 通道測試控制。BNR 保留原 feedback、25 ms normal hold／65 ms blend 與有限參考初值。排程分離實驗另記 trigger kind，不重寫感測事件；缺平移時顯式取消平移回授，僅保留模型法向動作或姿態控制。位置保持目標由可用估測建立，不讀真值。所有實驗分支保留初始來源快照、配置、完整integration狀態及命令。

## ASM2 非 RL 接觸與恢復

入口為 `python -m rm27_sim.experiments.asm2_contact`。實驗模組組合共用 ASM2 v1.0.0 與來源可核對的場地，控制模組只讀取有時間戳的自機與板面估測。首輪局部場景重用現有場地擷取工具，保留所選區域內的原生板面、鄰近幾何和所有 ASM2 碰撞體。

固定參考從同一名義交接規格生成。七階參考的末端條件來自原生接觸片的支撐點與已登記板面。規劃器以整機碰撞網格在估測板面上的投影檢查接觸順序，並在可能提前接觸的區間，以平移速度加上角速度與接觸臂的叉積檢查材料點速度、姿態與板面區域。這個平面預檢只涵蓋已登記板面。周邊場地幾何及實際首觸由完整 MuJoCo 場景中的求解器與獨立評分器確認。

實驗配置可在 `contact_planning.surface_alignment` 指定同軸末端條件。以機體中心軸和兩組共面底面的交點作為接觸基準，從板中心反推機體位置。在目前 ASM2 資產中，質心與機體座標原點一致。期望推力方向由 `a + g` 決定，`normal_accel_m_s2` 調整其沿板面法線的標量。位置與速度從理想觸板時刻的相對狀態連續外推至參考末端。此基準的板面固定。

指定 `full_surface_lead_s` 時，在該提前窗口檢查原生共面底面全部頂點的有效區覆蓋、法向間隙差與材料點速度。位置及剛體材料點速度在每一三角面上是仿射的，頂點涵蓋面內極值。既有馬達與角速檢查仍涵蓋整條參考。原生首觸回放另行記錄前後組承載與角衝量，幾何近板面積由底面三角片裁切取得。

線上模式將自機估測預測到命令生效時刻，使用七階權重在有限候選時間內找出位置至 jerk 皆連續的換軌。候選在整段控制採樣格檢查速度、傾角、角速度、角加速度與旋翼指令。馬達需求使用提交時的歷史指令激活預測、既有一階響應與控制器馬達前置補償，第一個週期另考慮估測機體角速度。單一工作執行緒在期限內回傳首個可行候選。每次只允許一段換軌，失視或接觸窗口結束時退出接近。找不到新解時沿用仍有效的參考並記錄拒絕。

接觸後淨空試驗可在執行配置加入 `release_profiles`，每項提供 `id`、`normal_speed_m_s`、`depth_m`，也可指定對齊時間或板面內的末端條件。各組先通過原參考預檢。接近窗口內擷取俯仰和橫滾力臂的極值，在一個控制週期內投影自由延續與瞬時法向衝量兩種模型的機身間隙。選擇兩種預測中較小間隙最大的可行組。此排序忽略接觸柔順性、摩擦、周邊幾何和馬達在該區間的加速度，只做候選比較。實際二次接觸必須由原生求解區間確認。預設配置維持原搜索，供實驗配對。

進場回授從參考加速度和 jerk 推導姿態、角速度與角加速度前饋，並用位置、速度與姿態估測修正誤差。馬達指令使用歷史命令預測原生一階致動器的激活，在三個控制週期的預測窗口補償時滯，按原旋翼推力上限截斷。控制器保留機體慣量對角近似，MuJoCo 使用完整 CAD 慣量和原生馬達動態。

接觸後及中止時仍使用既有 CTBR 代理，從估測速度、姿態與先前收到的板面法向分離和減速。恢復初期不建立新的位置錨點。可從有求解器接觸紀錄的下一控制採樣保存完整積分狀態，單獨執行同一恢復邏輯。若自機估測不可用，試驗報告明確終止原因。獨立恢復結果與端到端接觸成功分列。

獨立評分讀取剛完成的求解區間。實驗保存每個控制週期的完整 MuJoCo 積分狀態、實際命令、分類與模型雜湊。現有 `rm27_sim replay` 以儲存的狀態播放；播放不執行控制器。合成估測使用有明確噪聲、固定偏差、更新率、傳輸延遲和失視區間的受控樣本。

## R2 合成恢復估測的資料路徑

`rm27_sim/experiments/asm2_recovery_sensors.py` 在每個已完成的原生物理區間接收前後狀態，用 COM 速度差分生成比力，再經既有 BMI088／PX4 感測模型濾波。接觸偵測使用濾波加速度相對已知初始保持推力的殘差。這個推力假設由案例輸入提供，偵測器沒有讀取即時電機激活真值。接觸訊號的取樣、濾波及事件傳輸均與控制更新分開計時。

姿態在初始化時由真值旋轉加一次合成對準擾動建立。其後只積分濾波陀螺和固定合成偏差，在控制查詢時外推到當下。陀螺裁剪、過期或長時間缺訊使姿態通道無效。缺訊導致對準丟失後，即使陀螺恢復也不會自動重新對準。此流程沒有視覺姿態校正或接觸後的姿態重建。

外部位置和速度在設定的取樣時刻分別加噪聲，連同原取得時間進入延遲佇列。只有送達後才能使用，資料年齡保留原取得時間。控制查詢使用最近送達的速度，以及以該速度線性外推到查詢時刻的位置。這是合成外部定位輸入，沒有實作影像處理或平移慣性估測。量測雖由物理真值生成，控制端只接收帶噪聲、延遲且受有效期限制的樣本。

`estimate()` 只有在姿態與平移通道各自有效時才建立 `VehicleEstimate`，來源標籤為 `SYNTHETIC_GYRO_AND_DELAYED_EXTERNAL_TRANSLATION`。否則回傳空估測及各通道的時間戳、年齡和原因。IMU-only 明確缺少平移。試驗執行器在事件可用後先檢查估測，有缺失就以 `ESTIMATOR_UNAVAILABLE` 結束，再往後才可能呼叫恢復回授及電機命令。評分與誤差分析仍可讀取真值，這條讀取路徑不提供控制輸入。接觸歷史中的更早禁止接觸另行保留，與執行器終止原因分列。


`rm27_sim/experiments/asm2_recovery_initialization.py` 提供可選的 `EventAwareRecovery` 參考。呼叫端逐個控制更新提供有效估測、平移取得／送達時間及來源，並保留原有姿態和平移有效性閘門。類別只讀取這些輸入，不讀物理真值。固定傳輸時程推得的送達時間須標為模型假設，不能冒充實測時間。

初始化前令位置和速度參考等於當下估測，以取消平移誤差項，保留既有法向分離加速度。量測只在嚴格晚於事件區間、已送達且有效時被採為速度初值。速度初始化的平滑時鐘從實際採用時刻開始，法向加速度的混合從原 hold 結束與採用時刻兩者較晚者開始；退避目標保留原事件時鐘。後續量測照原回授使用，不反覆重設初值或延長初始化。初值只在有限的既有平滑窗口內影響參考。

採用當下的混合權重為零，因此對相同估測輸入，初始化前後的平移誤差和加速度需求連續。此保證只涵蓋新增初始化轉換；後續帶噪聲量測送達時，原離散回授仍可能改變命令。速度初值是延遲的事件後量測，沒有被宣稱已傳播成當下真實速度。參考模組沿用既有零 jerk 介面，沒有新增姿態前饋或修改回授與電機代理。


合成恢復輸入目前不提供 covariance 或置信評分。姿態通道用陀螺是否裁剪、缺訊／過期和數值有限性判斷可用；平移通道用來源、有限值、原取得時刻和有效期判斷可用。這些閘門不估計衝擊造成的偏差、外部定位完整性或延遲模型誤差。離線記錄的真值誤差只用於驗證，不回送控制，也不隱式調整上述有效旗標。

原始 R2 `trajectory.npz` 的估測欄位只保存每個控制週期的標量姿態／速度／位置誤差、年齡和有效性。後續初始化 trace 另存採用速度和控制所用速度，但沒有完整估測旋轉與陀螺向量序列時，初始對準誤差、積分漂移、濾波時滯與固定偏差的貢獻不能單靠這些標量分解。以取得時刻和年齡重建的樣本時鐘、按固定傳輸時程推得的送達時刻，均應保留重建／模型標記。已觀察到零裁剪只描述該批合成序列，不能替代衝擊飽和和重新取得有效估測的驗證。


## R2.1 離線接觸訊號診斷

`asm2_recovery_diagnostics.command_specific_force` 只讀已發命令、宣告的初始總推力及登記的質量／電機時間常數，生成預期COM比力並通過同階段internal與PX4濾波；不修改 `RecoverySensors` 或生產偵測器。COM、同軸body +Z推力且無其他外力的模型中，世界加速度為 `R e_z T/m - g_up`，轉回比力後為 `R.T (a_world + g_up) = e_z T/m`，因此不能再扣一次重力，也不需輸入真值姿態。移位IMU、氣動力、推力軸誤差或電機模型誤差不由此式覆蓋。

原生區間差分的感測生成與連續一階模型的區間平均並非逐位等價。模型預期訊號是重建的無噪聲預測，不是實際推力量測。所有時間序列必須保留初始狀態時刻，拒絕早於它的命令歷史及短於一個物理區間的重疊取樣窗口。已保存真實motor activation僅作獨立診斷，不進入可執行候選輸入；只有CTBR collective而缺rotor allocation時需明示總推力保持假設。

離線門檻crossing只有在不是接觸前誤報、位於登記事件窗口且送達／控制網格早於安全期限時，才可列為候選時序機會；仍不等於已有有效估測、足夠致動響應或成功恢復。已分析過的歷史留出不再具備本方法prospective unseen驗證資格。


可選 supervisor 依 [ASM2_ESTIMATION_MODES.md](https://github.com/shiuhou/rm27_drones/blob/6edecde12dd11aa03b073afffd690b99234ae95a/components/rm27_non_rl/.agents/docs/ASM2_ESTIMATION_MODES.md) 分開輸出 estimator 和 recovery 的允許集合、選中模式、能力缺口及轉換原因，不輸出 CTBR。來源／frame／時間／epoch 屬逐通道契約；重力方向、世界姿態和表面法向不互相替代。模式可跳過或重疊，實際執行仍須通過原控制器的完整輸入、安全與截止閘門。Supervisor 不清除舊故障或接觸歷史，也不自行選新等待時長。

## 感測驅動狀態重放

`asm2_sensor_recording`重用封存held controls與完整integration snapshots作原生重放，逐endpoint驗證一致性；感測封包、命令／motor trace及offline truth分檔。`asm2_sensor_estimator`組合未修改的M3慣性predict與固定gain外部p/v修正，按acquisition time作有界history replay，delivery只決定當下可知資料；未知初始姿態保留未對準，local yaw gauge不當作世界航向觀測。`asm2_estimation_replay`只讀sensor檔，將實際估測輸出交給既有passive supervisor；frame不因adapter改名而取得世界對準，synthetic不因數值有限而成trusted。舊M3 flow／ToF benchmark與ASM2 planner／scorer／controller入口不改。
