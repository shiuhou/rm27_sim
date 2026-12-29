# RM27 模擬器研究路線

## ASM2 區間證據 · dacc670

發布既有選配接觸策略與 interval_stream_row。釘選版本的三項評分測試通過。只有模型載入及軟體回歸結果，未新增閉環成功案例。

自2026-11-13起，傳統規劃、引導、估測與恢復研究正式稱為 **RM27 Non-RL**，
由`../rm27_non_rl`承接；現行路線見該component的`.agents/docs/ROADMAP.md`，
唯一活動進度在其`plan_asm2_autonomous_handover_01.md` §0。
本component提供共用物理、場景、感測、評分與回放。以下保留歷史研究路線及證據，
不作現行Non-RL工作清單；搬移不新增任何飛行資格。

| 階段 | 交付與證據 |
|---|---|
| R3 有限板面與連續恢復 | 可選有限pad餘量／offset搜尋、估測初值native模型診斷及參考排程分離。兩個開發起點已按原scorer完成合格首觸→無禁碰→分離→1s保持；三獨立起點四方法仍各0/3完整成功，穩健性NO-GO。IMU未觀測成功案首觸，不能冒充感測觸發。配置configs/asm2_recovery_planning.json；完整native預測尚未接入30ms online gate。 |
| 連續感測非 RL 整合 | 已有飛行歷史感測對準、實際線上換軌與名義合格首觸；一個不安全接觸後達分離及1.465s運動學保持。四獨立起點0/4合格首觸、0/4乾淨恢復；有限板邊／估測完整性仍未驗收。配置 `configs/asm2_integrated.json`，合成研究結果不能外推硬體。 |
| ASM2 模型與板面 | 共用模型、接觸片與板面登記的來源核對；檢查起點和相鄰幾何 |
| 非 RL 工程閉環 | 真值與合成估測、相同交接案例的固定參考／線上重規劃對照、有效接觸與恢復分列、失敗回放 |
| R1 接觸穩健性 | 原生接觸參數診斷、A／B 凍結配對與獨立完整恢復。物理結果支持後再驗證延遲估測和實際採用的換軌。C 雙組承載保留為接觸物理研究 |
| R2 獨立恢復驗證 | 獨立低能量試驗台、凍結 Brief Normal Release、留出案例的安全分離和穩定保持。分別驗證事件時序、姿態和平移輸入 |
| R2.1 接觸資訊與時序 | 命令感知IMU殘差的離線診斷、事件前後量測適用性、估測健康與統一時序；保留生產偵測器及控制器，另行決定R2.2驗證條件 |
| R2.2 狀態完整性與模式契約 | 同步取得／送達／epoch、誤差及完整性審計，能力門控的估測／恢復雙狀態機；不實作新恢復控制器 |
| 完整場地驗證 | 核對局部與完整場地的幾何、淨空和求解結果；量測主機耗時 |
| 視覺閉環 | 接入具時間戳、健康與相對位姿的視覺估測；驗證遮擋、目標識別、過期處理和接觸後重新取得觀測 |
| 估測與飛控整合 | 逐步替換 oracle 接觸事件和理想自機估測；以 PX4 SITL 與授權的平台測試分別驗收 |

R1 歷史進度在 `.agents/plans/plan_asm2_r1_robust_contact_recovery_01.md` §0；A／B／C 基線的歷史證據保留在 `.agents/plans/plan_impact_recovery_01.md`。

R2.1 歷史進度在 `.agents/plans/plan_asm2_r21_impact_observability_01.md` §0；該階段原授權不自動開始R2.2。

R2.2歷史進度與交接在 `.agents/plans/plan_asm2_r22_state_integrity_01.md` §0；原授權不自動啟動R2.3。

R2.2-B感測驅動估測與被動mode integration歷史由`.agents/plans/plan_asm2_r22b_non_gt_estimation_01.md` §0保存；現行N1進度由Non-RL維護。

共享Sim的新入口另見[README](../../README.md)：原始相機錄製、既有PX4 SITL
及[PC ASM2光流／測距首飛整合](../../README.md#local-first-flight-integration)
各自記錄來源、模型與驗證。非接觸首飛軟體結果不改寫上表的接觸／恢復歷史結論。

2026-11-30 保存參考末端保持：總倉 `artifacts/autonomy-reference-03` **PASS**，51.681 s
完整 headless 閉環，原 2 s 保持的 39 個樣本最大三維誤差 7.939863 mm < 原 10 mm，
物理時長 2.008224 s；全 armed 融合與落地停槳 PASS、ULog 0 dropout。Sim 對明示
controller model 核對實際 binary／registry／metadata／執行週期，沿用唯讀參數准入，
不匯入 Non-RL controller。Sim recording／plant 53 PASS；未改模型、physics 或評分門檻。
原 reference-02 FAIL 保留，新增結果只限此參考的取樣末端保持，非接觸、原場地或硬體資格。

2026-11-30 率響應接點：同 first-flight fixture 支援顯式 `rate_response` 入口，綁定相同
ASM2 模型身份，物理端點與 ULog 率響應分開。`artifacts/autonomy-rate-response-01` 完整
headless 閉環 52.123 s，生命週期／融合／落地與獨立小幅 roll 響應皆 PASS；物理峰傾角 2.330°。
相關 recording 43 PASS；沒有修改物理、幾何、模型或感測 profile，也未重跑 Non-RL。
該小幅診斷不替代保存參考評價；來源及完整數值見總倉 Onboard README。

2026-11-30 保存參考接入：既有 first-flight fixture 支援 Onboard 的明確 reference route，
獨立核對原多項式端點與 1 cm／2 s 取樣保持，Sim 不匯入 Non-RL tracker。評分相關 41 PASS；
總倉 `artifacts/autonomy-reference-02` 實際 64 筆 CTBR 後因傾角超限中止，整趟 FAIL、保持
評分 BLOCKED，融合 PASS／ULog 0 dropout。此平面診斷結果與原場地、原首飛和接觸歷史分列。
