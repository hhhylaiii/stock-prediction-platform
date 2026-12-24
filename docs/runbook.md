# 每日排程 runbook

排程機器是個人 Mac（規格 §5「執行環境」）。`worker` 容器裡的 Celery beat 依 `config/settings/base.py` 的 `CELERY_BEAT_SCHEDULE` 觸發工作；時間一律 `Asia/Taipei`，每個時間都可以用 `.env` 的 `ETL_AT_<名稱>=HH:MM` 覆寫。

## 上線前

第一次開排程前做一次：

```bash
uv run python manage.py catchup --since $(date -v-14d +%F) --dry-run
uv run python manage.py refresh_stock_master
```

- 第一次 15:10 的 `prepare_day` 會補抓前 14 天缺的日子；靠 `etl_run` 判斷缺日的 dataset（股數、注意、處置、全額交割）在排程前沒有每日紀錄，會整段補抓，股數還會重建之後的日子，每個補到的日子都跑一次品質檢查並告警。先看 `--dry-run` 的清單，太長就先在 ETL 時段外手動跑 `catchup`。
- `refresh_stock_master` 先手動跑一次，確認第一次新增與下市的代號合理，再交給 16:00 的排程。
- 排名模型的已知缺口與硬性前提（2026-11-11 凍結時記下，SPEC 第 6 節特徵表）：`fund_days_to_ex_date` 的線上來源是 plan 2.7b（證交所 TWT48U 與櫃買的除權除息預告表）。
  - 2.7b 上線前，2026-10-31 起這一欄線上全是 NaN，模型把所有股票當成沒有已公告的除息日。淡季影響很小（universe 列裡有值的比例：2025-11 是 0.4%），旺季大（2026-06 是 18.1%、2026-07 是 14.4%）。
  - 2.7b 必須在 2027-04-30 前上線，並核對新來源的公告提前天數和 FinMind 的歷史分布相近（中位數 15–17 天、5% 分位 13 天）。4 月底是最後期限，不是計畫日期。
  - 排名 holdout 的數字代表「有這個來源時」的表現；2.7b 上線前的除息旺季不適用。
- 兩個集保週變化欄位（`chip_big_holder_pct_chg_1w`、`chip_holder_count_chg_1w`）在正式評估前固定為空：研究期與 holdout 期這兩欄全空、沒有驗證過，所以特徵建置一律寫空值，訓練與推論讀分區時也一律當成空值（`apps/research/features/registry.py` 的 `DORMANT`）；`weekly_holding` 照常每週累積。
  - 這版程式要在 2027-01 的每月重訓之前上線；手動跑 `build_run` 而 as_of 在 2026-12-14（含）以後時，也要先上線。原因：訓練終點是 as_of 往前 20 個交易日，這兩欄從 11-16 起算得出值。
  - 上線之後，訓練與推論就讀不到值，不用等資料被重寫。上線前已經寫進 `feature_daily` 與分區的值（2026-11-16 起），由每晚的 60 日重算改回空值；上線時離 11-16 超過 60 個交易日的話，手動跑 `build_features --start 2026-11-16 --end <最近交易日>`。
  - 啟用（開始回傳值）要和重訓同一次生效，不能先有值、下個月才重訓：線性 baseline 替每個特徵帶一個缺值旗標，這兩欄全空時旗標恆為 1，logistic 把一部分截距記在這兩個旗標上（2026-11-12 驗 47 個模型，係數各約 −0.42 到 −0.51）；旗標變 0 而模型沒重訓時，logistic 的機率會整體上升 0.12 到 0.20，每月門檻拿來比 Brier 的 baseline 就偏了。LightGBM 與 Ridge 不受影響。
  - 啟用要先經使用者決定評估方式（SPEC 第 6 節特徵表那一列），不是把名字從 `DORMANT` 拿掉就好。真的要啟用或回復時，同一次上線要跑 `build_features --start 2026-11-16 --end <最近交易日>`：這段期間存進去的是空值，每晚的重算只會補回最近 60 個交易日，不重建的話這兩欄又會只有最後幾週有值。

啟動 worker 之後，確認排程真的載入了：

```bash
docker compose up -d --build --no-deps worker
docker compose exec -T worker python manage.py shell -c "from django.conf import settings; print(len(settings.CELERY_BEAT_SCHEDULE), sorted(settings.CELERY_BEAT_SCHEDULE))"
```

- 要列出下方排程表的 17 個項目（15 個 ETL 加 `research-evening`、`research-morning`）。舊映像的排程可能是空的：2026-11-01 起的 worker 用舊映像帶著空排程跑了 4 天，什麼都沒抓，直到 11/05 重建才上線。
- 第一個時段過後再看 `docker compose logs worker | grep "Sending due task"`，確認排程有送出任務。

worker 只掛主機 `artifacts/` 底下的 `features`、`models`、`predictions` 三個子目錄（研究指令在主機上跑，worker 讀寫同一份；`reports/` 不掛）。換掉 worker 容器之後，確認三個路徑都在掛載點下、讀得到主機的特徵分區：

```bash
docker compose exec -T worker python manage.py shell -c "from django.conf import settings as s; import os; print(s.FEATURE_PARQUET_DIR, s.MODEL_DIR, s.RESEARCH_CACHE_DIR, sorted(os.listdir(s.FEATURE_PARQUET_DIR))[:3])"
```

- 三個路徑都要是 `/app/artifacts/...`。worker 的這三個變數寫死在 `docker-compose.yml`，`.env` 裡的同名變數只影響主機上跑的指令。
- 不要刪 `artifacts/features`、`artifacts/models`、`artifacts/predictions` 這三個目錄本身（或整個 `artifacts/`），只清裡面的檔案：分開掛的目錄被刪掉再建，worker 看到的還是舊的空目錄，讀的時候會報「run build_features first」。刪了就跑 `docker compose up -d --force-recreate --no-deps worker`。
- 拉到這個 compose 之後，下一次碰到 worker 的 `docker compose up -d` 就會換掉 worker 容器（映像不重建），挑排程表上沒有任務的時段。

## 啟動

```bash
docker compose up -d --build
docker compose logs -f worker
```

- worker 一次只跑一個 task（`CELERY_WORKER_CONCURRENCY=1`），同一來源的請求不會並行；`RateLimiter` 只在單一行程內保證間隔。
- 主機與所有容器都要 `TZ=Asia/Taipei`，否則排程會偏 8 小時。

## 排程表

每日工作每天都會觸發，非交易日自己略過（週末補行交易日照跑）。Mac 睡過排程時間、醒來後 beat 會補觸發一次：當日各批、`refresh_master`、`check_quality`、`us_close` 若還沒到當天的排定時間就略過並寫 warning `etl skipped …`（交給隔天 15:10 的補抓），其他工作照跑。

| 時間 | 工作 | 內容 | 備註 |
| --- | --- | --- | --- |
| 15:10 | `etl.prepare_day` | 先做日曆維護（延伸嘗試與 `calendar_reach`，見下方「交易日曆延伸」；失敗只寫 log）；`refresh_calendar` 更正交易日曆（失敗寫 log，當晚 22:50 的 `etl_runs` 列出），再 `catch_up` 補抓前 14 天到前一交易日漏掉的日子；排程開始後沒跑過品質檢查的交易日（至少前一交易日）補跑，跑過但還有告警的重新判斷 | 先補抓再跑當日 |
| 15:30 | `etl.run_batch prices` | 證交所、櫃買日價量與指數；證交所加權股價報酬指數，見下方「加權股價報酬指數」；當天的除權息、減資、面額變更，見下方「每日除權息、減資、面額變更」 | 除權息、恢復買賣的結果表在當天開盤前就公布 |
| 16:00 | `etl.refresh_master` | 用當天行情更新 `stock_master` 與 `market_history`（見下方「市場歷史」） | — |
| 16:30 | `etl.run_batch afternoon` | 三大法人、本益比與淨值比、注意、處置、全額交割 | 借券、當沖、證交所外資持股與發行股數在 21:30；櫃買外資持股與發行股數在 18:30 |
| 18:30 | `etl.run_batch qfii` | 櫃買外資持股與發行股數 | 櫃買每日 18:00、22:00 更新 |
| 19:00 | `etl.statement_scan STATEMENTS` | MOPS 財報彙總表（綜合損益、資產負債、現金流量，上市、上櫃），正在申報的季別與前一季，見下方「財報每日掃描」 | 季底隔天到保守截止日後 45 天 |
| 19:00 | `etl.revenue_scan REVENUE` | MOPS 月營收彙總頁（上市、上櫃，國內與國外公司），正在申報的月份，見下方「月營收每日掃描」 | 次月 1 日到截止日後 20 天 |
| 21:30 | `etl.run_batch night` | 融資融券、借券；當沖抓當天與前兩個交易日；證交所外資持股與發行股數；兩個交易所的除權除息預告表，見下方「除權除息預告表」 | 借券約 20:30、22:30 更新；當沖晚間才公布、T+2 才定案；證交所 MI_QFIIS 2026-11-09 在 20:30 到 21:00 之間公布，排 16:30 時 30 分鐘重試 6 次到 19:33 都等不到 |
| 22:40 | `etl.run_batch notices` | 注意、處置再抓一次 | 名單可能晚於 16:30 公布，23:00 研究任務前補齊 |
| 22:40 | `etl.statement_scan STATEMENTS_LATE` | 財報彙總表再掃一次；時間固定等於 `FILING_VISIBLE_BEFORE` | — |
| 22:40 | `etl.revenue_scan REVENUE_LATE` | 月營收彙總頁再掃一次，時間和財報的最後一次相同 | — |
| 22:50 | `etl.check_quality` | 五項品質檢查，另寫一列 `etl_runs`，列出當天沒完成的 dataset，以及這晚負責的排程工作哪些沒有成功的 run，一起送告警（見下方研究閘門） | — |
| 23:00 | `research.evening` | 研究閘門通過後依序重算最近 60 個交易日的特徵、最近 81 個交易日的 label，見下方「研究排程」 | `RESEARCH_SCHEDULE_ENABLED` 打開才跑 |
| 05:30 | `etl.us_close` | 前一個台股交易日的費半、TSM ADR、美元台幣，每個交易日只跑一次，寫一列 `data_quality_log`（`us_close`）：費半、TSM 早於那天、或美元台幣早於再前一個交易日，就是 warning | 美元台幣在倫敦 23:59 才收盤，05:30 本來就只有前一天 |
| 06:00 | `research.morning` | 前一個交易日 D：等 D 的 `us_close`，再依序重算 D 的特徵、`predict`、`monitor`，最後記影子帳本，見下方「研究排程」「影子帳本」 | 同上 |
| 週六 10:00 | `etl.weekly_holding` | 集保股權分散表，抓最近一個已結束的週（週一才醒來也是抓上週），日期用那週最後一個交易日；漏跑時由週六之後第一個交易日（週六本身是交易日就是當天）的 `etl_runs` 列出 | — |
| 每月 15 日 10:00 | `etl.business_signal` | data.gov.tw 景氣燈號；晚跑時 run 記在當月的排程日；漏跑時由排程日當天或之後第一個交易日的 `etl_runs` 列出 | M 月的資料在 M+2 月 15 日寫入，並以那天為 announce_date；國發會約每月 27 日發布上月，年假會延後 |

表上都是 worker 裡的排程。主機的 launchd 另外每天 03:00 備份資料庫，見下方「例行備份」。

### 研究閘門

研究層 23:00、06:00 的任務要先確認 `apps.etl.tasks.ready_for_research(day)`：`etl_complete(day)` 且 `should_run_prediction(day)`。06:00 的早上排程不把 `monitor_feature_coverage` 的 error 算進去（`besides`），chain 裡的 `predict` 重算特徵、重跑覆蓋率之後自己再判一次，見「線上特徵覆蓋率檢查」。

- `etl_complete`：當日快照都有成功的 `etl_run`，也就是兩個交易所的日價量、指數、三大法人、融資融券、借券、外資持股、本益比與淨值比，加上除權息事件（`GATE_DATASETS`）。前面幾項缺一天，當天的特徵就是空的；除權息事件缺了，除權息日的還原價會錯。
- 注意、處置、全額交割、股數變動、當沖、加權股價報酬指數不擋：前四個是事件或變動紀錄，漏一天只是晚一天反映，隔天 catchup 補；當沖是規格的第二批特徵，T+2 才定案；報酬指數只給第 7 節相對大盤的機率 label 用，停止更新時由指數新鮮度檢查告警（見下方「加權股價報酬指數」）。
- `etl_runs` 那一列跟閘門一致：缺快照是 error（規格「error 不執行當日預測」），只缺其他 dataset 是 warning，都到了是 info；`detail` 的 `missing` 列出全部缺的，`blocking` 列出擋閘門的。
- 品質檢查之後才補進來的資料：那天的 `etl_runs` 不是 info 就重算；五項檢查有 error 就重跑。重算只送之前沒送過的告警（同一個檢查、同一個 severity 不重送）。
- 排程工作（交易日曆更新、`refresh_master`、週持股、景氣燈號）只由負責那晚的 22:50 檢查列入：交易日曆更新與 `refresh_master` 是每個交易日，週持股與景氣燈號是到期日之後第一個交易日。補審沒審過的交易日時不列；已經列出的，之後重算時會保留，直到補上：
  - 交易日曆更新、週持股：要有 run 涵蓋那一天。週持股的檔案只放最新一週，下一週出來後就補不回來，那一列會一直是 warning，只能接受。
  - `refresh_master`、景氣燈號：之後任何一次成功的 run 都算補上，因為它們會把之前的變動一起帶進來。
  - MOPS 掃描照舊只在當晚列，重算時不列（掃描補不回來）。

### 研究排程

`.env` 設 `RESEARCH_SCHEDULE_ENABLED=true` 才跑；預設關閉，`research.evening`、`research.morning`、`research.retrain` 觸發了也直接結束（正式 run 上線後再打開）。

- 23:00（`RESEARCH_AT_EVENING`，要晚於 22:50 的品質檢查）：當天是交易日、`ready_for_research` 通過時，用一條 Celery chain 依序跑 `build_features --end D --recent 60`、`build_labels --end D --recent 81`（SPEC §6 步驟 6：每天重算最近 60 個交易日，catch-up 回補、來源更正與還原因子改寫都由這裡補上；label 多 21 天，涵蓋前看窗口跨進這 60 天的那些）。閘門沒過就 30 分鐘後重試，最多 6 次（同 ETL），用完寫 warning；重試帶著 D，過了午夜仍是 D 的工作。
- 06:00（`RESEARCH_AT_MORNING`，要晚於 05:30 的 `us_close`）：D 是今天之前最後一個交易日，閘門沒過就不預測、寫 warning。D 的 `us_close` 還沒寫就 5 分鐘後再看，最多 6 次（`RESEARCH_US_CLOSE_COUNTDOWN`、`RESEARCH_US_CLOSE_RETRIES`）；等不到照跑，市場特徵沿用前一個美股收盤，完成紀錄記 warning。chain 依序跑：`build_features --date D`（只算 D）→ 特徵覆蓋率檢查（見「線上特徵覆蓋率檢查」）→ `predict` → `monitor` →（有待換模的 build 時）`promote` → `shadow`（見「影子帳本」），前一步成功才跑下一步；D 的 23:00 沒有成功時，改成補上 23:00 的兩步：先跑 81 天 label，`monitor` 之後再跑 60 天特徵（預測不用等它，也不受它失敗影響）。
- 每條 chain 跑完寫一列 `data_quality_log`（`research_evening`、`research_morning`，`date` 是 D）：成功是 info，`detail.steps` 依序列出每一步的輸出；有一步失敗是 warning，`detail` 寫哪一步、錯誤與已完成的步驟，後面的步驟不跑，並送告警。D 已經有 info 那列就不重跑，所以週六早上跑過週五後，週日、週一早上不會重複；失敗的 D 會在下一個早上（還是同一個 D 時，例如週末）重跑。
- 每月重訓：每月前 5 個交易日裡，第一條在 06:00 到 09:00（`RESEARCH_AT_MORNING` 到 `RESEARCH_RETRAIN_BEFORE`）之間跑完的早上 chain（D，info 或缺美股收盤的 warning 都算）之後排一個 `research.retrain(D)`；不在這段時間跑完的（例如中午補跑、深夜才醒來補觸發）留給下一個早上，以免重訓壓到 15:10 的 ETL 或隔天 06:00 的預測。`retrain` 每次開始（含記憶體不足後的重試）也只在這段時間內動工，否則不寫 `research_retrain` 列直接結束（因記憶體延後的另寫一列，見下一條），留給下一個早上重排。每月一次：那個月已有 `research_retrain` 列就不排，排重了也不會重跑。前 5 個交易日都沒排成時，第 6 個交易日起第一條跑完的 chain 寫一列 warning（三個 scope 都是 `no morning chain finished before the cutoff ...`）並告警，當月不再自動重訓，要的話手動 `build_run` 再 `promote`。月中第一次打開開關時也會記這一列。
  - 開始前看可用記憶體（worker 容器讀 `/proc/meminfo`）：低於 `RESEARCH_RETRAIN_MIN_FREE`（程式預設 50%，正式環境的 `.env` 設 70%）就 30 分鐘後再看，最多 6 次（`RESEARCH_RETRAIN_COUNTDOWN`、`RESEARCH_RETRAIN_RETRIES`），用完記 warning、全部拒建（預設 6 次 × 30 分鐘剛好是整段時間，所以實際上多半先走到 09:00）；因記憶體延後的重試落到 09:00 之後時照上一條停下、不寫 `research_retrain`，改寫一列 `research_retrain_deferred`（warning 並告警，`date` 是 D；`detail` 的 `free_percent` 是最後一次讀到的可用記憶體 %、`min_free` 是當時的門檻、`tries` 是當天讀了幾次都不足），這列不算當月的重訓，下一個早上照常再排。由 broker 重新投遞的那則（`delivery_info.redelivered`）不寫這列，照上一條直接結束：例如建模到一半 worker 死掉、12 小時後才回來，或在延後重試等待中重啟 worker（正常重啟也會讓等待中的訊息重新投遞，所以 08:30 到 09:30 之間重啟 worker，那天就不會有這列）。拒建原因裡的可用記憶體 % 捨去到一位小數，不會印成剛好等於門檻。前 5 個交易日都沒排成而寫的那列 warning，`free_percent` 帶當月最後一列 `research_retrain_deferred` 的值，當月沒延後過就是 null。讀不到就照跑。
  - 每個 scope 各自處理：`production.DESIGNS[scope].research_run_key` 是 None（設計還沒凍結）就拒建（2026-11-11 凍結後三個 scope 都有值，這一條不再發生；凍結後、holdout 的 claim 與報告出來之前，`build_run` 會以 `HoldoutError` 被擋，重訓把那個 scope 記在 `failed`）；`label_daily` 還沒建到 D 就全部拒建；那個月已經手動建過（當月建立、`<scope>-` 開頭的正式 build，重訓自己的 `<scope>-YYYY-MM` 與它的 shadow 不算）就拒建（`already built this month`）；否則 `build_run`，run_key 是 `<scope>-YYYY-MM`。上次重訓中斷留下的 `<scope>-YYYY-MM` 會被重建。
  - 結果寫一列 `research_retrain`（`date` 是 D）：全部建好是 info，有拒建或失敗是 warning 並告警。`detail` 有 `built`、`refused`、`failed`、`free_percent`（開始時的可用記憶體 %；前 5 個交易日都沒排成的那列是當月最後一列 `research_retrain_deferred` 的讀數，見上一條）與 `runs`（每個 scope 的 `elapsed_s`，以及建完那個 scope 時 worker 行程到當時為止的最高 RSS `peak_rss_mb`，會跨 scope 累積）。
  - 重訓不取研究鎖，但會佔住唯一的 worker 好幾個小時（真資料上的時間還沒量過）。那段時間不要手動重建特徵或 label、不要停 worker（`acks_late`：中斷的重訓要等 12 小時的 `CELERY_VISIBILITY_TIMEOUT` 才重新投遞，那時已不在動工時段，會直接結束；下一個早上若還在前 5 個交易日內會重排、從頭重建），並讓 Mac 醒到這列寫完：清晨的 caffeinate 只到 08:00，重訓那天手動再跑一次 `caffeinate -i -t 36000`，或確認能源選項的「顯示器關閉時避免自動進入睡眠」已開。
- 換模：下一個早上起，06:00 的 chain 在 monitor 之後多一步 `promote`，把當月 `research_retrain` 建好、還沒試過的 run_key 一個個 `promote`，`--date` 取 D 與預設日（線上已有預測列的最新一天，或 slot 已有列的最後一天，取較晚者）較晚的一天，所以第一次上線的 scope 也從 D 起服務。門檻按 horizon 分開判定：通過的 horizon 換上，沒過的那個 horizon 舊模型續用並告警（`model_promotion` warning），之後由人決定要不要對它 `--force`。`promote` 報錯時其他 scope 照跑，chain 照常完成，另寫一列 `research_promote` warning（`detail.failed` 是 run_key 對錯誤、`detail.done` 是其他 scope 的結果）並告警；報錯的 run_key 不再自動重試，修好後先看它的每個模型是不是已經 active（`model_run.status`，或 `model_promotion` 最新一列的 `promoted_slots` 有沒有列到；`promoted: true` 只表示至少換上一個），還沒上的再手動 `promote`。有 `model_promotion` 或 `research_promote` 列的 run_key 都算試過。設計凍結的那支 PR 要在 `DESIGNS` 填 `research_run_key`（不放環境變數）；填了之後，`build_run` 拒絕其他研究 run。
- 漏跑告警：beat 觸發的 06:00 若發現前一個交易日沒有任何 `research_morning` 列，而再往前 5 個交易日內有過（排程在跑），就替那天記一列 warning（`reason: missed`）並告警，不自動補跑。關掉開關不到 5 個交易日又打開時，第一個早上也會記這一列。
- 研究鎖：`build_features`、`build_labels`、`feature_coverage`、`predict`、`monitor`、`promote`、`restore_run` 與研究排程的每一步共用一把 Postgres advisory lock，同時只會有一個在跑（同一個工作內可重入，例如 `promote` 內部的 `predict`、排程步驟裡的 `build_features`）。排程的步驟拿不到就 10 分鐘後重試，最多 6 次（`RESEARCH_LOCK_COUNTDOWN`、`RESEARCH_LOCK_RETRIES`），用完算失敗。手動指令拿不到會直接報錯，寫出持有者，例如 `the research lock is held by 'research 10-29 06:01 predict 2026-10-28' (pid 123)`（取得時間在前；Postgres 只留標籤前 63 個字元，太長的 run_id 尾巴會被截掉）；等它跑完再重跑。行程中斷時鎖隨連線釋放，不會卡住。
  - 手動的 `build_features`、`build_labels` 先檢查參數，再取鎖，整段重建都持鎖，標籤帶日期範圍（例如 `build_features 2010-01-04..2026-11-13`）；拿不到鎖就立刻報錯，不等待，也不寫任何列。
  - 全量重建特徵約 30 分鐘。這段時間其他取鎖的手動指令（`feature_coverage`、`predict`、`monitor`、`promote`、`restore_run`、另一支重建）會立刻報錯；排程的步驟每 10 分鐘重試一次，6 次（1 小時）內等得到就照跑，等不到算失敗。
  - 訓練不取鎖：`build_run` 與每月重訓不會被擋，重建期間照樣會讀到正在改寫的分區（讀到一半分區變了會報錯要求重跑）。照上面重訓那一條，兩者不要同時進行。
  - 反過來也一樣：worker 正在跑研究排程的步驟時，主機上的手動重建會立刻被擋，等那一步跑完再重跑。
  - 鎖只護住單一指令。特徵與 label 兩支互相擋，要一支跑完再跑下一支；兩支之間排程的步驟仍可能插進來。
- 看狀態：

  ```bash
  docker compose logs worker | grep -E "research (skipped|.* failed)"
  docker compose exec db psql -U twp -d twp -c \
    "select date, check_name, severity, detail from data_quality_log where check_name like 'research_%' or check_name = 'adj_factor_changed' order by date desc limit 10"
  ```

- Mac 在 06:00 睡著、同一天晚一點醒來時，beat 會補觸發 `research.morning` 照跑（可能已經開盤）；睡過午夜才醒的那次早於排定時間，會略過。平日的 D 沒跑成（閘門沒過、睡過午夜）不會自動補：隔天早上的 D 已經是新的一天。閘門沒過會記 warning 並告警；睡過午夜而被略過的那次，隔天早上會補記一列 `missed` warning（見上）。等 D 的 ETL 補齊（15:10 的補抓）後手動跑 `build_features --date D`、`feature_coverage --date D`、`predict --date D`、`monitor --date D`。
- 手動長時間重建特徵或 label 時先關掉開關，或避開 23:00–02:30 與 06:00–08:00：`build_features`、`build_labels` 取研究鎖，不會和排程的步驟同時寫同一批列，但重建超過 1 小時的話，排程那一步等不到鎖會失敗（記 warning）。會改還原因子的手動操作（`fetch --dataset dividend_event`、`recompute_adj_factor`、FinMind 股利或價格回補）不取鎖，照樣避開這兩段：chain 開始之後才寫進來的改動，可能被那條 chain 記成已處理卻沒算到，事後照那天 `adj_factor_changed` 的 E 手動跑下面重建用的兩個指令。
- 排程的正確性假設 worker 只有一個（`CELERY_WORKER_CONCURRENCY=1`）：重訓和每日的 chain 靠排隊錯開，重訓本身不取研究鎖。`research.evening`、`research.morning`、`research.retrain` 開始時會讀 Celery 的 `worker_concurrency`，不是 1（包括設定成空值；環境變數沒設時預設是 1）就不跑，寫一列 warning（`reason` 寫明、`concurrency` 是讀到的值；重訓那列是每個 scope 都拒建，和記憶體不足一樣算用掉當月的重訓）並告警。只看設定值：`celery worker -c` 從指令列改的、`docker compose up --scale worker=2`、或在主機上另開一個連到同一個 redis 的 worker 都讀不到，不要那樣啟動。
- 還原因子改寫後的重建：`refresh_adj_factor` 改寫了某檔的歷史因子時，在當天的 `adj_factor_changed`（info，資料層的列，研究層只讀）記下那檔第一個「新舊因子的倍數和前一個價格列不同」的交易日 E（單一事件就是除權息日；多個事件一起改取最早的）。只是整段等比例縮放（例如公布未來的除權息）不記，那些日子的比值不變；新價格列取得因子（`upsert_daily_prices`、FinMind 價格回補）也不記。同一天合成一列，超過 200 檔時 `detail` 只留最早的 E 與 `count`（收合時是檔數，之後每記一次加 1，同一檔再記會多算）。
  - 23:00 與 06:00 的 chain 在有還沒處理的列時，最後多一步：E 在最近 60 個交易日內（D 與之前 59 個，同 `--recent 60`）時，23:00 那條（以及補跑 23:00 的 06:00）的 60 天特徵與 81 天 label 已經涵蓋，只記下來；一般的 06:00 那條只算 D 的特徵，所以另外跑 `build_features --start E --end <D 前一個交易日>` 與 `build_labels --start <E 前 21 個交易日> --end D`（前一晚之後才出現的改動不等到下一晚，當天排的重訓才吃得到）。E 晚於 D 的列留給之後的 chain。
  - 處理過的列記在研究層自己的 `research_rebuild`：成功是 info（`handled` 是 `covered` 或 `rebuilt`），`detail.notes` 是這次處理的列（E ≤ D 的那些，pk 對當時的內容）。E 在這 60 個交易日之前的列不自動重建，另寫一列 warning（`earliest`、`stocks`、`notes`、`limit_days`，`handled` 是 `by_hand`）並告警，照 E 手動跑上面兩個指令；同一批裡較新的列照樣自動重建。之後那天的 `adj_factor_changed` 又併進新股票時，內容和任何一次記下的都不同，會再處理一次。只看最近 90 天（`NOTE_WINDOW`）的列。
  - 重建這一步裡任何錯誤都只寫 `research_rebuild` warning（`error`、`limit_days`，`handled` 是 `failed`，沒有 `notes`）並告警，chain 照常完成（當天的預測與重訓排程不受影響），沒處理完的列留到下一條 chain 再試（同一條 chain 先寫了 `by_hand` 時，那批已處理，只有 60 個交易日內的留下）；一直失敗會每條 chain 告警一次，E 看 `adj_factor_changed`。
  - 開關關著時這些列照樣累積；打開後第一條 chain 可能對 90 天內較舊的改動告警一次（在最近 60 個交易日之前的）。告警的 `notes` 裡每一列的日期都早於開開關前那次手動重建時，才可略過；有較晚的列就照 `earliest` 再重建一次。
  - 早上的重建排在完成紀錄之前，所以算進重訓「06:00 到 09:00 之間跑完」的時間：重建拖過 09:00 時，那天不排重訓，月初 5 個交易日內的下一個早上再排（重訓因此一定吃到重建後的特徵）。
  - 特徵只用比值，沒有直接用還原價水準的（市值、本益比用原始收盤價），所以 E 之前的列不用重算。
- 打開開關前，先在真資料上手動跑一次 `build_run`、一次 `build_features --recent 60`，量時間與記憶體（上面手動操作要避開的時段照量到的時間調整：23:00 的閘門重試到 02:00 才開 chain 時，60 天特徵可能跑過 02:30）；重訓一旦跑過午夜，23:00 的 chain 與 ETL 的批次會因為早於排定時間被略過。
- 打開開關時延長 `ops/launchd` 的 caffeinate：傍晚那次（15:00 起 `-t 39600`，到 02:00）改成 `-t 46800`（到 04:00），清晨那次（05:15 起 `-t 5400`）改成 `-t 9900`（到 08:00）。23:00 的閘門最晚重試到 02:00 才開始 chain，06:00 的 chain 最多等美股收盤 30 分鐘，每一步搶不到鎖還能再等 60 分鐘。
- 上線前的日子要用 `predict --date D` 回填時（Phase 5 demo、驗收），先照「每日除權息、減資、面額變更」用 `fetch --source twse|tpex --dataset dividend_event` 補那段日子，否則研究閘門不會過。

### 影子帳本

這是研究紀錄，不是投資建議；規則見 `docs/reports/phase4/holding-shadow-prereg.md`。頁面與 API 只讀主紀錄 `H70N30-C0` 那一本的名單與帳本（`/api/holding`，今日頁 5 日的名單區塊，見 `docs/api.md`）；候選帳本的名單、成交、分數（預先登錄 §7 第 3 條）與淨值，以及配對帳本的名單、成交與淨值，都不經頁面與 API。

- 06:00 的 chain 最後跑 `shadow`，排在換模之後、還原因子重建之前。每本帳依序先結算前一個訊號日的成交（`holding_book_day`、`holding_book_action` 的 `fill`），再寫 D 的名單（`list`）。固定的帳本列在 `apps/research/shadow.py` 的 `BOOKS`，目前只有 `H70N30-C0`，從 2026-11-16 起；候選凍結之後，另外自動多兩本：`H70N30-C1`（或 `-C2`）讀那個候選的分數，`H70N30-C0-YYYYMMDD` 讀 C0 的分數、和候選同一天從零開始，給 H0 §8.3 成對比較用（兩個候選同一天開始時共用一本）。兩本的起點都是候選第一個 artifact 的 `first_signal`。成交要等成交日的價格到齊、訊號日的 5 日 `untradable_t1` 也都結算；等不到就停在那天，下一天的名單也不寫，由下一個早上接著補。補跑漏掉的日子時，會另外檢查那個成交日的行情（見下面的 `prices_incomplete`）；準時跑的早上，行情由當天的閘門檢查過，不再查一次。
- 兩張表只新增：同一天重跑不會多寫，也不會改已記的列。名單在成交日 09:00 之後才寫的、成交在成交日的下一個交易日 09:00 之後才寫的，都標 `backfilled`；所以一次補好幾天時，09:00 前跑完的早上寫的最新一份名單和最新一筆成交不標。fill 的 `status` 是 `traded` 代表照名單結算（當天有分數），不代表一定有買賣；有沒有成交看 `paid`、`traded` 兩欄。
- 每天寫一列 `research_shadow`（`date` 是 D）。成功是 info，`detail.books` 列出各帳本這次寫了哪些名單、哪些成交、停在哪天；有候選時多一個 `detail.scores`，列出每個候選這次打了哪些訊號日、用了哪個 artifact（`<serving_run> g<代數>`）。遇到下列情況時記在 `detail.notes`，那天改記 warning 並告警：
  - `predictions_rewritten`：名單寫好之後、成交之前，那天的預測被改過；成交照原名單算。成交之後才改的（例如手動 `predict --date` 或從較早日期 `promote`）不會記，用 `holding_sim --source prediction` 對帳時以名單列為準。
  - `in_universe_without_score`：universe 裡有股票沒有分數（正常不會發生）；名單照寫。
  - `trade_date_moved`：名單寫好之後，原本的成交日被日曆改成休市；成交記在日曆上實際的下一個交易日。
  - `no_taiex_tr`：成交日或前一天的 `TAIEX_TR` 收盤還沒進來，那天的 `index_return` 記成 NULL。整理報表時，大盤報酬直接從 `index_daily` 重算，帳本列不回頭補。
  - `prices_incomplete`：補跑的成交日（`trade_date`）行情沒到齊，`missing` 列出缺什麼：`twse`、`tpex` 的 `daily_price`、`dividend_event`，或 `missing_values.daily_price`（價格缺太多）。這本帳停在 `signal_date`，那天的成交和之後的日子都不寫；之前補好的照常提交。預測、換模與重訓不受影響。要接回和準時寫的相同的紀錄，由使用者在下一個 06:00 之前依序做完下面幾步；接著寫的列只差 `backfilled` 與寫入時間。
    1. 補齊 `trade_date` 的行情：條件與指令和技術選股的 `prices_incomplete` 相同（見「技術面短線清單」的補跑）。
    2. 補 `trade_date` 的特徵與預測：行情沒到齊的那天，自己的早上也沒過閘門，所以沒有預測，而且不會自動補。照「研究排程」裡平日的 D 沒跑成那條，手動跑 `build_features`、`feature_coverage`、`predict`、`monitor`（`predict` 要那天的 ETL 全部到齊，不只行情）。
    3. 行情是在最近一次 23:00 的 chain 之後才手動補到的（夜裡或週末），再跑一次 `build_labels --end <最近的交易日> --recent 81`，不然成交會用到舊的 `untradable_t1`，把那天補到價格的股票當成買不到。
    - 只補了行情、來不及補預測時，帳本照樣接著寫，但 `trade_date` 那天的名單會永久記成「當天無預測」，不賣不買；之後再補預測也不回頭改。因為別的原因漏跑、行情齊全的日子也一樣，差別是帳本不會停下來等。
  - `book_failed`：那本帳這次出錯或沒輪到（`skipped: ...`），這次一列都不寫，也不列在 `detail.books`；`signal_date` 是卡住的訊號日，`role` 是 `main`（`BOOKS` 裡的主紀錄，目前是 `H70N30-C0`）、`paired`（和候選同一天開始的 C0 帳本）或 `candidate`。一筆只記一件事。
  - `scores_failed`：那個候選這次打分出錯，或 60 秒預算在打完之前用完（`stopped: ...`）；`signal_date` 是停下的那天。打分一天一個 transaction，已打完的日子留著，出錯的那天回滾；只要有一天沒打完，它的帳本這次就跳過（另記一筆 `book_failed`），不會拿缺分數的日子往前寫。下一個早上接著打，名單補寫時標 `backfilled`；積了很多天時，每個早上都會往前推進幾天，直到補齊。
  - `artifact_invalid`：候選最新一代的模型檔不見或 sha256 對不上。那些訊號日不打分、一列分數都不寫，候選帳本那幾天記「當天無預測」（不賣不買），C0 的帳本照常。帳本已經記過的訊號日以後永遠不打分，所以分數和名單不會對不上。處理：照「影子候選模型的凍結」用 `--replace` 寫下一代；換代之後，舊檔那幾天不再打分、也不再告警。原檔找回來（例如 compose 從別的目錄起、`artifacts/models` 暫時掛錯）也可以，sha256 對得上就從帳本還沒記的那天接著打，記過的那幾天維持「當天無預測」。
- 每本帳、每個候選的打分各自一個 transaction：先跑讀 C0 分數的帳本（`H70N30-C0` 最先、最先提交），再一個候選接一個候選：先打它的分數，接著寫它的帳本，所以一個候選把預算用完，不會拖住已經跑過的另一個候選。某一本出錯只回滾那一本（記 `book_failed`），其他照寫。整步共用 60 秒預算：用完之後還沒跑的都跳過，已提交的留著；跳過的那本由下一個早上補寫，名單與成交照上面那條標 `backfilled`。chain 照常收尾，當天的預測與重訓不受影響。帳本之外的錯誤（例如讀不到交易日曆，或一開始預算就用完）才整步一列都不寫，`detail` 帶出 `error`。下一個早上從同一天重試，直到修好；問題沒解決前，每天告警一次。
- 研究鎖被別的指令佔住時，`shadow` 不等也不重試：直接跳過，記一列 `research_shadow` warning（`ResearchBusyError`），chain 照常收尾。跳過那天的名單由下一個早上補寫，會標 `backfilled`。
- 已記的列有錯時不改、不刪：把 `BOOKS` 裡舊的代號換成新的代號（例如 `H70N30-C0` 換成 `H70N30-C0.2`），部署後由下一個早上從起點重新補記，除了當天寫的最新名單與最新成交，其餘都標 `backfilled`。舊帳本的列留在表裡，不再推進；不要讓兩個代號同時留在 `BOOKS`：卡住的舊帳本每天都會告警。候選帳本（`H70N30-C1`、`-C2`）與對照帳本（`H70N30-C0-YYYYMMDD`）的名字由 `all_books()` 推出，不在 `BOOKS` 裡：它們卡住或寫錯時，要在 `all_books()` 的名字後面加代號（例如 `H70N30-C1.2`）改程式再部署，從同一個起點重新補記；這等於重開那個候選的樣本，先問使用者。日曆把兩個已結算日子之間的某天改成開市時，帳本會停在那天並告警（`the calendar opened a day under the book`），同樣照這條處理。
- `shadow` 排在完成紀錄之前，所以算進重訓「06:00 到 09:00 之間跑完」的時間；最壞情況會多約 65 秒（60 秒預算加上最後一筆計算，不等研究鎖；候選打分每天開始前看一次預算）。

### 影子候選模型的凍結

候選 C1（Ridge 與 C0 的排名平均）、C2（5 日相對 `TAIEX_TR` 報酬）的定義見 `docs/reports/phase4/holding-shadow-prereg.md` 第 7 節；配方在 `apps/research/candidates.py`。

- `shadow_train --candidate C1`（或 `C2`）在所屬 slot 上線中的 run（C1 跟排名 5 日、C2 跟報酬 5 日）記下的 production 摺上訓練，模型檔寫到 `MODEL_DIR/shadow/<c1|c2>/<run_key>/g<代數>.pkl`，再寫一列 `shadow_artifact`（模型檔 sha256、訓練窗、配方、`first_signal`）。寫進這一列就算凍結。
- `first_signal` 取兩者較晚的一天：凍結當下還沒有那個 slot 預測的第一個交易日（而且晚於 run 的 `as_of`），以及凍結當天或之後的第一個交易日。所以凍結一定早於它第一次打分的預測寫入；研究鏈之前漏跑、事後才補寫預測的那幾天，在凍結日之前的不打分。凍結當天本身是交易日、當天的預測又還沒寫（例如晚上凍結，隔天 06:00 才寫）時，`first_signal` 就是凍結當天。
- 整段持研究鎖（和 chain 的每一步、`predict`、`build_features`、`build_labels` 同一把），鎖被佔住時立刻報錯、不寫任何東西。每月重訓不取研究鎖（見「研究排程」），擋不住它：手動凍結不要和重訓同時跑，當月 `research_retrain` 那列寫進來之前都當作重訓還在跑。是寫 twp 的重工作，時段和 holdout 一樣避開 15:30 的價格批次、23:00 起的研究 chain（等 `research_evening` 那列寫進來）、06:00 到 08:00 的早上 chain。
- 手動凍結前的兩個唯讀檢查，兩個都過才跑：
  1. 當月的重訓已經寫完，或今天不會有重訓：下面查得到當月的 `research_retrain` 列；查不到的話，今天要在當月前 5 個交易日之外，或已經過了 09:00（重訓只在 06:00 到 09:00 之間開始）。
  2. worker 沒有進行中、已領取、排定時間（重試倒數中）的工作，佇列也是空的：前三行都印 `empty`，最後一行是 `0`（broker 不是 redis 的 db 0 時改 `-n`）。

  ```bash
  docker compose exec db psql -U twp -d twp -c \
    "select date, severity from data_quality_log where check_name = 'research_retrain' and date >= date_trunc('month', current_date) order by id desc limit 1"
  docker compose exec -T worker celery -A config inspect active
  docker compose exec -T worker celery -A config inspect reserved
  docker compose exec -T worker celery -A config inspect scheduled
  docker compose exec -T redis redis-cli -n 0 llen celery
  ```
- 同一個上線 run 已經凍結過時拒跑。`--replace` 只在最新一代的模型檔不見或 sha256 對不上時才寫下一代；檔案完好時照樣拒跑，凍結之後不能換一個重訓的版本。舊的列和模型檔留著，已記的分數不改。`drop_run shadow` 會被拒絕，不會刪到這個資料夾。
- `--output <資料夾>` 只訓練、把模型檔寫成那個資料夾裡的 `c1.pkl`／`c2.pkl`，並印出秒數、峰值記憶體與 sha256，不取鎖、不寫資料庫，可以在主機上用唯讀連線量測。不取鎖，所以時段照研究鎖那一條避開：讀到一半特徵或 label 被重寫時會報「changed while reading」或「labels changed while fitting」，量到的秒數與記憶體也會被同時跑的工作干擾。
- 每月跟著換：06:00 的 chain 每一步都完成（`research_morning` 是 info）之後，如果某個已凍結過的候選，所屬 slot 現在上線的 run 還沒有它的 artifact（例如當月重訓換模之後），就排一個 `research.shadow_train`，在同一個 worker 上依序凍結這些候選，各寫第 1 代。開始前檢查三項：06:00 到 `RESEARCH_RETRAIN_BEFORE`（09:00）之間才開始、worker 只有一個，這兩項和重訓相同；可用記憶體不低於 `RESEARCH_SHADOW_TRAIN_MIN_FREE`（預設 70%），這項是另一個設定，不沿用重訓的 `RESEARCH_RETRAIN_MIN_FREE`（程式預設 50%）：凍結的峰值約 7.3 GiB，是 11.67 GiB 的 63%。檢查沒過時不像重訓那樣隔 30 分鐘重試，直接記 warning；下一個 `research_morning` 是 info 的早上會再排，不用手動補跑。軟上限 `RESEARCH_SHADOW_TRAIN_SOFT_SECONDS`（預設 1,800 秒）、硬上限 `RESEARCH_SHADOW_TRAIN_HARD_SECONDS`（預設 2,100 秒）；2026-11-17 在主機上用唯讀連線各量兩次，C1 約 40 秒、C2 約 135 秒，峰值記憶體最高約 7.3 GiB，同樣的資料兩次得到同一個 sha256，預設約是兩個合計的 10 倍，容器裡沒量過，軟上限要小於硬上限，否則設定載入時就報錯；排進佇列時帶的是當時的設定值。到軟上限時正在凍結的那個候選丟例外、什麼都不留；到硬上限時 worker 直接殺掉子行程，還沒提交的 `shadow_artifact` 列跟著連線回滾。模型檔先寫成同目錄的暫存檔、fsync、算 sha256，列寫進去之後才改名到正式路徑，最後才提交：被殺時最多留下沒有列的暫存檔或正式路徑上的檔案，下一次凍結會清掉暫存檔、覆寫那個檔案，代數仍是同一代。`shadow_artifact.recipe` 與 `detail` 裡的 `peak_mb` 是 worker 行程到那時為止的最高 RSS，會含早上 chain、重訓與前一個候選，和重訓的 `peak_rss_mb` 一樣跨工作累積；手動 `shadow_train` 是新行程，量到的只有那次訓練。結果寫一列 `research_shadow_train`：全部凍結是 info；不能開始（含列不出落後的候選）、出錯、到軟上限都是 warning 並告警，不影響 `research_morning`。到硬上限時子行程直接被殺，不會寫 `research_shadow_train`，改由 Celery 的 `task_failure` 記一列 `task_failure` 並告警（`apps/etl/task_alerts.py`）。凍結之前，舊的 artifact 照常打分；沒凍結成功的，下一個早上再排一次。重訓當天，重訓排在前面，`shadow_train` 等它跑完時通常已過 09:00，會記一筆 warning，隔天早上再試。
- 模型檔不在每日資料庫備份裡。同樣的資料重訓會得到同一個 sha256，但每晚重算最近 60 個交易日的特徵、還原因子重建都會改到訓練窗裡的資料，所以檔案遺失後重訓通常得不到原來的 sha256，只能用 `--replace` 寫下一代。

### 技術面短線清單

研究紀錄，不是投資建議。規則在 `docs/reports/technical/prereg.md`；資料在 `technical_model`、`technical_signal`、`technical_trade`、`technical_book_day` 四張表。

- 第一次啟用：部署並跑完 migration 後，由使用者跑一次 `technical_fit --date D`（D 是最近一個已收盤的交易日；`daily_price` 已有更晚的日子就拒絕）。寫一個 `MODEL_DIR/technical/` 的模型檔與一列 `technical_model`；`first_signal` 是 D 的下一個交易日，兩本影子帳本從那天開始，不回補更早的日子。還沒有模型時，下面的任務什麼都不做、也不寫列。
- 每天：06:00 的 chain 跑完後排 `research.technical(D)`，先用 D 的價格成交前一個訊號日的名單，再寫 D 的名單，一個訊號日一個交易，同一天重跑不會多寫。順序是清單 → 技術模型重訓 → 每月重訓 → `shadow_train`，同一個 worker 依序跑；前兩個失敗或排不進佇列都不影響後面。
- 補跑：漏掉的日子由下一次清單任務從最後一筆接著，依日期一天一天補。早上流程當天已經完成（週末）時，只要那個訊號日還沒有名單就再排一次清單，平台的步驟不重跑。名單在成交日 09:00 之後才寫的，`backfilled` 是 true。補寫時價格已除權息的，`adx`、`di` 可能和準時算的略有不同；寫過的列一律不重算。補的那天，兩個市場的 `daily_price` 與 `dividend_event` 都要抓到（`etl_run` 成功，或 checkpoint 已過那天），`missing_values` 的 `daily_price` 也不能是 error；否則停在那天（`prices_incomplete`，`failed` 是那天，`missing` 列出沒到齊的來源與資料集，例如 `tpex.daily_price`），後面的日子一起等，補好資料後的下一個早上接著補。綜合分數要用平台 5 日排名的預測，而漏掉的預測不會自動補：同一個 06:00 之前也要照「影子帳本」`prices_incomplete` 的第 2 步手動補那天的特徵與預測。來不及的話，那天的候選池照列，但永久沒有綜合分數（`no_prediction`）；隔天不買、不做到期檢查（延到下一個有分數的訊號日），停損與滿 20 日照常。因為別的原因漏跑、行情齊全的日子也一樣，差別是清單不會停下來等。行情要補的，這幾種情況不會自己好，由使用者手動處理：(1) 價格已寫入、但那次抓取在記完成之前中斷，`catchup` 會當成已有而不再抓：`fetch --source <twse 或 tpex> --dataset daily_price --date <那天>`；(2) 那天早於 14 天的回看期：`catchup --since <那天>`，補到的日子會自己重跑品質檢查；(3) `missing` 有 `missing_values.daily_price`（抓取成功、但某個市場過半股票沒有價格）：看那天 `missing_values` 列的 `markets` 是哪個市場，重抓之後跑 `check_quality --date <那天>`。手動 `fetch` 之後舊的 error 也用 `check_quality` 清掉，不然要等下一個交易日 15:10 重審。
- 不開始的情況：worker 不是剛好一個（`concurrent`）；成交日 08:45（`RESEARCH_TECHNICAL_BEFORE`）之後（`late`，當天已有別的失敗代碼就保留原本那個）。拿不到研究鎖就放棄（`lock_busy`），不重試。
- 結果在 `data_quality_log` 的 `research_technical`，`date` 是訊號日：完成是 info（`listed`、`filled` 是這次寫的日子，`backfilled`，`notes` 是每天的候選檔數與有分數的檔數，`seconds`、`free_percent`、`peak_mb`）；失敗是 warning 並告警（`reason` 是代碼，`failed` 是卡住的訊號日，`error` 是原始錯誤）。代碼另有 `timeout`、`model_missing`、`model_changed`、`not_queued`、`prices_incomplete`、`error`。
- `reason` 是 `started`：跑到一半。過了 `ends_by` 還是 `started` 就是 worker 被砍掉，不會自己完成；下一次任務開始時補發一次告警（`detail` 加上 `alerted`），補好那天之後換成 info；那天其實已經寫完、只差記錄的，由下一次任務直接換成 info（`seconds` 是 null）。下一次任務是下一個訊號日的早上，所以週六寫完才中斷的，要到週二早上才會換。
- 每月重訓：每月前 5 個交易日裡，當月還沒有新模型就排 `research.technical_fit(D)`，06:00 到 08:30（`RESEARCH_TECHNICAL_FIT_BEFORE`）之間才開始，訓練到 D、下一個訊號日起使用，D 自己的清單仍用舊模型。只做機械檢查，不看績效；沒過（`refused`）當月不再試，其他失敗下一個早上再試，都沿用舊模型。結果在 `research_technical_fit`；前 5 個交易日都沒完成時記一列 `skipped`，要的話手動跑 `technical_fit`。
- 兩個任務的軟、硬上限各是 480、600 秒（`RESEARCH_TECHNICAL_*`、`RESEARCH_TECHNICAL_FIT_*`）。
- 看結果：頁面 `#technical`，API 是 `/api/technical/signals`、`/api/technical/performance`、`/api/stocks/<代號>/technical`。頁面寫「沒有寫成」時照上面的代碼查 `data_quality_log`，原始錯誤只在那裡，API 不回傳。成交日 08:45 加硬上限（預設 08:55）過後還沒有任何紀錄，頁面會顯示過期。
- 和 H70/N30 比：`uv run python manage.py technical_report`，唯讀，在資料庫端就擋寫入，沒有任何選項。技術帳本讀已存的成交列；H70/N30 用 `prediction` 現存的排名分數，從同一個訊號日的現金 1.0 重新模擬，不是首頁那本 11/16 起的影子帳本。`H70N30-C0` 記成「當天無預測」的訊號日，這裡也當作沒有分數、不買不賣，並印出日期；之後補寫的預測不用（`holding-shadow-prereg.md` 第 4 節）。`H70N30-C0` 某個訊號日還沒有名單（帳本卡住）時，報表只算到那天收盤並印出原因，等帳本補上再跑。兩種成本口徑都印，折扣加滑價是主要的，滑價是買賣各差一個升降單位。
  - 每個口徑列出累積報酬、年化、最大回撤、年換手（倍／年，一年都算 245 天；其餘比率是 %）、賣出筆數、勝率、停損次數，和同期 `TAIEX_TR`；下面一行是每日淨報酬的差（技術減 H70/N30）的合計、平均、Newey-West t（lag 5）；再下一行是技術帳本對 `TAIEX_TR` 的累積差，同樣是每日報酬差的合計，不是 `return` 那欄兩個複利累積報酬相減（網頁的淨值是複利，和 `return` 對）；prereg 沒寫這個差怎麼算，這是 2026-12-23 實作時、第一份清單出來之前補的定義。`TAIEX_TR` 在那一段的第一天或最後一天沒有收盤時整列不印並寫出日期（隔天 15:10 的 catchup 補上後再跑），中間缺的沿用前一天並寫出日期。
  - 不滿 60 個成交日時不印年化、年換手、t，只寫有幾天；60 是 prereg 第 6 節事先寫死的樣本長度。超過 60 天後先印前 60 天，再印到最近一天。
  - 最後一段是技術分數與綜合分數的每日 rank IC（prereg 第 6 節第 3 點）。對照的報酬用技術模型自己的訓練目標（prereg 第 2 節第 2 點）：t+1 還原開盤買，t+6 起第一個能賣的還原開盤賣，最晚 t+11，仍賣不掉用那天收盤；只在當天已存的候選池裡、t+1 買得到的股票之間排名。prereg 沒寫對照哪個報酬，這是 2026-12-23 實作時、第一份清單出來之前補的定義，不是 prereg 原文。
  - rank IC 只算 t+11 已經過了的訊號日，並印出天數；不滿 60 個這樣的訊號日不印平均值，滿了先印前 60 個，再印全部，所以比帳本晚 10 個交易日才有數字。當天有分數又買得到的股票少於 30 檔就沒有 IC，「days with an IC」是實際算進平均的天數。
  - 印「`untradable_t1` … is not settled」時，等當晚的 label 重建完再跑。全額口徑的 H70/N30 和 `holding_sim --source prediction --start <第一個訊號日> --end <最後成交日>` 是同一次模擬；但「當天無預測」的日子事後補了預測時，`holding_sim` 會用、這裡不用，兩邊就不再相同。`holding_sim` 一年算 252 天，年化與換手要換算才會相同。
- 回測檔 `apps/api/technical_backtest.json` 不手改。來源資料夾有變才用 `uv run python scripts/technical_backtest.py <第一次> <第二次>` 重建；雜湊不符、兩次的標籤統計不同或讀到 2025 年以後都會拒絕。
- 上線後第一次每月重訓的早上要看記憶體：兩個任務和平台重訓共用同一個 worker 行程。2026-12-23 在正式 worker 旁另開容器量，可用記憶體在清單後是 76.3%、技術重訓後是 73.2%，離平台重訓的 70% 門檻只有約 3 個百分點，正式 worker 裡沒量過。看 `research_technical_fit` 之後那一列 `research_retrain` 的 `free_percent`（平台重訓開始時的實際數字）；如果當天只有 `research_retrain_deferred`，就是低於門檻而延後；worker log 有 `research retrain <D> deferred` 的，表示開始前曾低於門檻、重試才過。兩種都先回報，再改成在子行程裡跑技術重訓。平台重訓因此延後時，先用 `docker top stock-prediction-platform-worker-1 -o pid,rss,comm` 看 worker 行程占了多少（RSS 是 KB）：技術重訓會讓行程變大，之後幾個早上可能還占著。需要重啟 worker 時，由使用者決定並執行。

### 線上特徵覆蓋率檢查

06:00 的 chain 在重算特徵之後、`predict` 之前，檢查凍結設計讀的每個特徵在 D 的 universe 裡有值的比例，和前 5 年同月份比（定義與門檻見 SPEC 第 5 節「資料品質檢查」的「結果寫入」那一條）。結果是 `data_quality_log` 的 `monitor_feature_coverage`，每天一列；頁面「模型輸出檢查」的「線上特徵覆蓋率」顯示最近一天的這一列，崩落的特徵排在偏低的前面。

- 啟用前先補跑（第一次打開研究排程前，以及排程停過之後）：被這個檢查標過的（特徵、日期）不進之後的參考值，但只認 `data_quality_log` 裡有的列；沒跑過的缺口日會被當成正常日留在參考裡，隔年同月份的下緣可能被拉到 0，那個月就不判了。
  - 第一次：`feature_coverage --start 2022-10-03 --end <最近一個交易日> --quiet`。2022-10-25 是回放裡第一個被標的日子，更早沒有。約 1,000 個交易日，主機上每天約 0.2 秒；worker 容器裡 2026-11-13 實跑 995 個交易日花 392 秒。`--quiet` 只寫列、不發告警。
  - 預期結果：warning 只出現在 `fund_days_to_ex_date`（2022-10、2024-09、2024-11、2025-10），沒有 error。2026-11-13 實跑到 2026-11-12：995 列，warning 10 列（2022-10 有 5 天、2024-09 有 3 天、2024-11-07、2025-10-28）。2026-10-29 起原本也會被標，除權除息預告表上線並重建最近 60 個交易日之後就不會了。出現 error 先看輸出，不要留著不管：error 列會算進每月重訓的上線門檻 (4)。
  - 排程停過：從停的那天補到最近一個交易日，再打開開關。
  - 一定要一次給一段連續的範圍、由指令依日期順序跑；後面日子的參考值會用到前面日子的結果。
- 看結果：

  ```bash
  docker compose exec db psql -U twp -d twp -c \
    "select date, severity, detail->'flagged' as flagged, detail->'unjudged' as unjudged, detail->'appeared' as appeared from data_quality_log where check_name = 'monitor_feature_coverage' order by date desc limit 5"
  ```

- info：沒有特徵被標。`unjudged` 是這個月無法判的特徵與原因，這些特徵當天沒有這道保護：`masked_month`（當天的月份被 mask）、`short_reference`（參考不到 40 個交易日）、`empty_reference`（參考整段全空）、`zero_low`（參考的第 5 百分位是 0，那個月份本來就常常全空）。`appeared` 是參考期整段全空、線上卻有值的特徵，代表訓練窗沒看過這一欄的值，回報給負責模型的人。
- warning：`flagged` 列出低於門檻的特徵（`share` 是線上比例、`count` 是有值的檔數、`median` 與 `low` 是參考的中位數與第 5 百分位、`bound` 是門檻）。預測照常產出。先查那個特徵的來源當天有沒有抓到（`etl_run`、來源表的當日列數）；補好來源後照下面「解除」的步驟做。告警只在被標的名單和前一個交易日不同時才發，所以同一個缺口持續時只有第一天有告警，列還是每天寫。
- error：平常大多有值的特徵（`low` ≥ 0.5）掉到 `low` 的一半以下，那筆的 `collapsed` 是 true。當天的 `predict` 會被研究閘門擋下（`research_morning` 記 `failed: predict`、`PredictionGateError`），之後的 `monitor` 也不跑；每天都會告警。同一個 D 再有早上排程時（週末、連假的早上，或手動 `morning`），只要當天的 error 只有這個檢查寫的，chain 照樣啟動：重算 D 的特徵、重跑這個檢查，`predict` 依新結果放行或擋下；`research_morning` 的 `steps` 第一筆是 `gate`，寫明閘門原本被覆蓋率 error 關住。平日的 D 隔天早上就換成下一個交易日、不會再判；當天還有別的檢查的 error 時照舊記 `research gate shut`。這兩種不會自己解除，要照下面「解除」手動做。這一列留著的期間，訓練窗涵蓋 D 的正式 run 過不了每月重訓的上線門檻 (4)（訓練窗內 `data_quality_log` 無 error）。例外是讀當沖、集保的 3 個特徵（`chip_day_trade_ratio_5d`、`chip_big_holder_pct_chg_1w`、`chip_holder_count_chg_1w`）：這兩項來源研究閘門不擋，缺一天特徵就沒有值，所以崩落只給 warning（`collapsed` 是 false），預測照出。判準與每個特徵的來源見 SPEC 第 5 節與 `feature_coverage.SOURCES`。
- 解除（warning 與 error 相同，error 另外要補預測）：
  - 暫時規則（每月換模門檻 (4) 不再受重訓之後改寫的列影響之前）：每月重訓跑完到換模判定之間，不要手動解除覆蓋率 error 列，也不要對訓練窗內的舊日子手動跑 `morning`；要做，先告知協調，並在換模判定的紀錄裡寫明那一天。換模判定在下一個新的 D 的早上 chain 裡，平日重訓的通常是隔天早上，週六早上重訓的通常要到下週二早上。門檻 (4) 在換模時才讀 `data_quality_log`，這段時間改寫的列會讓用有缺資料訓的模型過關。
  1. 修好來源，補抓缺的那幾天。
  2. `build_features --date D`。
  3. 先確認特徵真的補回來了，再重跑檢查。把 `<feature>` 換成被標的欄位，`filled / universe` 要回到那一列 `bound` 以上：

     ```bash
     docker compose exec db psql -U twp -d twp -c \
       "select count(*) as universe, count(<feature>) as filled from feature_daily where date = 'D' and in_universe"
     ```

  4. `feature_coverage --date D`，這一列變回 info（或只剩別的特徵的 warning）才算解除。severity 或被標的特徵改變時，被取代的那次留在這一列的 `detail.previous`（severity、被標與崩落的特徵、改寫時間，舊的在前；檢查沒跑成的那次另帶 `error`）；兩者都相同就不多記。
  5. 原本是 error 的日子再跑 `predict --date D`、`monitor --date D`。
- 來源補不回來時：這一列不要刪、也不要手改，先回報，由使用者決定怎麼處理（例如確認是來源缺口後把那個月份列入 `MASKED_MONTHS` 並重建，之後那個特徵在那個月份就不判）。
- 檢查自己跑不起來時（例如某一年的分區不在），這一列是 warning，`detail.error` 寫原因（不含主機路徑；沒有預期到的例外只寫例外類別，完整訊息在 worker 的 log），預測照常產出。排除原因後重跑 `feature_coverage --date D`，把這一列換成真正的結果。當天已經有 error 列時不會被這種失敗蓋掉；當天先前被標的名單也會留在這一列的 `flagged`。
- 手動跑：`feature_coverage --date D`，或 `--start S --end E`（範圍內每個交易日各寫一列）；不給日期時跑今天之前最後一個交易日。這個指令取研究鎖，排程的步驟在跑時會報錯，等它跑完再跑。
- 缺口期間的列要留著，不要刪；缺口那幾天後來補好了，就照「解除」重跑那幾天，讓它們回到參考裡。
- 限制：只看有沒有值，看不到值是否過期（例如新一季財報沒抓到時特徵照樣有值）；0／1 旗標型的特徵（`tech_attention_t`、漲跌停的幾欄）永遠有值，來源漏抓時讀成 0，這個檢查看不到；`unjudged` 裡的特徵不判（參考的下緣是 0 或參考不到 40 個交易日）。

## 重試與失敗

- 每個「來源／dataset／日期」是獨立的 task，一個失敗不擋其他。
- 來源還沒公布、或 limiter 自己退避完仍連不上（逾時、斷線、5xx）：30 分鐘後重試，最多 6 次（`ETL_NOT_READY_COUNTDOWN`、`ETL_NOT_READY_RETRIES`）。用完寫 error log `etl gave up …`。22:40 那次財報、月營收掃描的重試過了午夜會被略過（`etl skipped`）；那天新上傳的申報，下一個交易日 19:00 的掃描記同一個公告日（22:50 以後寫入的本來就算下一個交易日），只有掃描期間的最後一天會漏。
- 格式改變、4xx 等其他錯誤不重試，寫 error log `etl failed …`；`etl_run` 記 failed，隔天 15:10 的 catchup 會再補。
- 被限流（429）時 limiter 會在同一個請求上冷卻 15 分鐘、最多 4 次，最壞讓唯一的 worker 卡住 1 小時，後面的 task 跟著延後；冷卻完仍被限流就當天放棄、不再重試（再打只會延長封鎖），隔天 catchup 補。22:40 之後才被限流，22:50 的檢查可能拖過午夜而被略過（`etl skipped`），由隔天 15:10 補跑。
- Redis 的 `visibility_timeout` 是 12 小時（`CELERY_VISIBILITY_TIMEOUT`），要大於最長的 task（補抓日加倍）與重試間隔，否則 `acks_late` 的 task 會被重送。

看失敗：

```bash
docker compose logs worker | grep -E "etl (failed|gave up|skipped)|catchup failed"
docker compose exec db psql -U twp -d twp -c \
  "select run_id, source, dataset, start_date, status, error from etl_run where status <> 'success' order by run_id desc limit 20"
```

## 手動補抓與重建

手動指令是另一個行程，限速不和 worker 共用；在 ETL 時段（15:10 到 02:00）以外跑，或先 `docker compose stop worker`。

```bash
uv run python manage.py catchup --since 2026-10-20 --dry-run
uv run python manage.py catchup --since 2026-10-20
uv run python manage.py reprocess --source twse --dataset daily_price --start 2026-10-27 --end 2026-10-28
uv run python manage.py check_quality --date 2026-10-28
```

- `catchup` 預設補到前一交易日；`--dry-run` 只列出每個 dataset 要抓的日子（`to fetch`：缺的日子，加上當沖要重抓的日子），不發請求。
- 當沖 T+2 才定案，每晚的批次會重抓前兩個交易日。所以 `catchup` 補當沖時，每個缺的日子連同它前兩個交易日一起重抓，不管那兩天有沒有列。例如連漏兩晚，漏掉之前的那個交易日只抓過初值，要靠這一步換成定案值。`--dry-run` 的清單也包含這些日子。
- `reprocess` 只用 raw 表重建，不發請求；只支援證交所、櫃買。
- 手動補完（`catchup`、`fetch`、`reprocess`）後，那天 22:50 稽核寫的 `etl_runs` error 不會自己清：`check_quality` 只重寫五項品質檢查，`catchup` 指令也不重審。要等下一次 15:10 的 `prepare_day` 在回看期（`ETL_CATCHUP_LOOKBACK_DAYS`）內重審；超出回看期或等不及，就手動重審那天：

  ```bash
  uv run python manage.py shell -c "from datetime import date; from apps.etl.tasks import _reaudit; _reaudit(date(2026, 10, 28))"
  ```

### 補一根缺的 K 棒（櫃買、第一頁行情存檔之前的日子）

FinMind 回補偶爾會少一根：2026-11-13 拿已存的官方個股月成交頁全部對過，2,180 檔普通股、63,119 個股票日只缺兩根，都是上櫃掛牌首日（`7825` 2026-09-10、`7856` 2026-09-22），FinMind 的回應本身沒有那一天。

這種日子**不要**用 `fetch --source tpex --dataset daily_price --date <那天>` 補。那會把那天的行情原始頁存成 `daily_price`，「第一頁行情存檔」就從 2026-10-22 往前移到那天；之後到 10-21 之間的日子沒有存行情頁，當沖的重放或補抓會全部 `SourceNotReadyError`（見「當沖歷史回補」）。改用：

```bash
uv run python manage.py fill_price_bars --source tpex --date 2026-09-10 --stock 7825 --dry-run
uv run python manage.py fill_price_bars --source tpex --date 2026-09-10 --stock 7825
```

- 抓那一天的兩張行情頁，只把指定代號那天的 K 棒新增進 `daily_price`（`--stock` 可重複）；頁上其他代號不寫，已有的列不改。之後有除權息事件的，還原因子照既有規則補上。
- 原始頁存在 dataset `daily_price_fill`，不算那天的行情頁，所以「第一頁行情存檔」不會動。`etl_run` 也記在 `daily_price_fill`，checkpoint 的 `stocks` 是補的代號。
- 整次全有或全無。發請求之前就拒絕的：那天不是交易日；那天在第一頁行情存檔當天或之後（改用 `fetch`）；代號不在 `stock_master`、那天早於 `list_date` 或不早於 `delist_date`；代號那天已經有 K 棒。抓到頁才知道的：代號不在那天的行情頁上，這時留下 raw 與一列 failed 的 `etl_run`，`daily_price` 不寫。
- 每新增一列印一行 `insert 代號 日期 open … turnover …`，最後印 `daily_price: N bars added for 日期`。`--dry-run` 印同樣的列，總結行是 `N bars to add`，再印 `nothing was written`，raw 與 `etl_run` 也不留。
- 只支援櫃買。證交所目前沒有這種缺口。
- 補完之後還有三件事：
  - 當沖量要對同一天重放一次（`reprocess --source tpex --dataset day_trade --start <那天> --end <那天>`），理由同「當沖歷史回補」倒數第二條。
  - 對同一天重跑 `fill_from_exchange --source tpex --fill margin --start <那天> --end <那天>` 與同樣區間的 `--fill sbl`（兩者都冪等），理由見「交易所逐日表補缺」：那兩個補缺只替當天有價的代號寫列。剛掛牌的股票通常還不在融資券與借券表上，這一步多半不會新增任何列，照跑即可。
  - 特徵與 label：每晚只重算最近 60 個交易日的特徵與 81 個交易日的 label，新增價格列也不會記 `adj_factor_changed`。補的那天在這個範圍內時當晚就會算進去；在範圍以外時，照下一節「補進一檔股票的歷史之後」整段重建特徵與 label 並比對。`list_date` 是空的股票，第一根 K 棒往前移，上市天數也會跟著改。

### 補進一檔股票的歷史之後

適用的情況：一檔股票在 60 個交易日以前的 `daily_price`、`stock_master` 的產業或掛牌日、`market_history` 的區間被補進來或改掉。例子是 2026-11 查出 4207、5355、8176、1589、4804 五檔普通股整段歷史不在庫裡。這個流程預定 2026-11 下旬第一次在正式資料上做，下面的順序是依程式推出來的，做完回來更新這一節。「市場歷史」「交易所產業補缺」「FinMind 外資持股 0 的覆寫」各自只寫了重建的指令；同一段時間做完的規則與比對以這一節為準。

- 每晚的重算不夠：23:00 的 chain 只重算最近 60 個交易日的特徵、81 個交易日的 label。補進來的股票只要某天在 universe，那一天就會改到別的股票：
  - 同產業股票的四個欄位（`ind_sector_ret_20d`、`ind_rel_ret_20d`、`ind_mom_neutral`、`ind_ep_neutral`），以及沒有產業、或當天該產業沒有 universe 股票有值而改用全 universe 平均或中位數的列。
  - 所有 universe 股票的 `fwd_rank_pct`。
  - 訓練與推論時每天的 winsorize 與 z-score（不存在表裡，讀的時候才算）。
  - 只靠每晚的重算，分區會變成 60 個交易日以前沒有這檔、之後有。
- 規則：從留備份（第 2 步）到第二次重建做完（第 4 步）要在同一段時間內，中間不能有 23:00 或 06:00 的 chain、每月重訓，也不能有 ETL 批次在寫；兩次重建用同一個 `--end`。研究排程可以先關掉 `RESEARCH_SCHEDULE_ENABLED`（見「研究排程」手動長時間重建那一條），ETL 批次不受這個開關管，要另外避開。排不下就整個不開始。
  - 原因：中間只要多一天的價量或一條 chain，最近 60 個交易日的特徵、81 個交易日的 label 就和備份不同，第 4 步會把無關的差異當成問題。
  - 這檔股票要補的資料一次補齊：主檔、掛牌區間、價量、除權息與減資事件、股數、籌碼、估值、財報與營收（FinMind 財報、月營收回補的 `--to` 到了每日掃描自己定公告日的季別或月份，指令會拒絕並印出最晚能到哪天，見「財報實際公告日回補」的「2026-Q3 的例外」最後一條）。掃描接手之後的期別（財報 2026-Q3、月營收 2026-10 起）只有每日掃描會寫，而掃描只讀上市、上櫃的彙總頁：申報當時不在這兩種頁上的期別（例如那時還在興櫃），FinMind 和 K17 都不補，會一直是缺值。價量補進來之後，當沖要照「當沖歷史回補」對同一段日期重放，否則當沖量被當成 0。60 個交易日以前的任何一項晚補，都要再整段重建一次。
  - 只缺某一天的 K 棒、而且那天在第一頁行情存檔（2026-10-22）之前時，用上一節「補一根缺的 K 棒」的 `fill_price_bars`，不要用 `fetch` 抓那天的交易所行情：原始頁一存成 `daily_price`，之後到 10-21 之間的當沖重放會全部失敗。
  - repo 裡沒有比對分區或 `label_daily` 的指令。比對用的查詢或腳本先寫好，先拿第 1 步前後的兩份備份跑過，再開始第 3 步。
- 順序，一步做完再做下一步：
  1. 補資料之前，先整段重建一次特徵與 label 當基準。上一次整段重建之後改到舊日期的資料（還原因子、當沖定案值、財報與營收掃描、主檔異動）會在這一步進來，和要補的股票無關；重建前先把 `artifacts/features` 複製一份，重建後逐年比，把這些差異看過。
  2. 留備份，分兩種用途：
     - 拿來比的：`artifacts/features` 整個目錄再複製一份；`label_daily` 匯出成可以直接比的檔（例如 psql 的 `\copy (select * from label_daily order by stock_id, date, horizon) to ...`）。
     - 要退回時用的：`feature_daily`、`label_daily`、`stock_master`、`market_history` 用 `pg_dump` 匯出。分區是從 `feature_daily` 重新匯出的，只有分區的備份退不回去。
  3. 補資料，逐項做下面的「重建前先確認」。有跑 `rebuild_market_history` 的話，記下它印的 `stored spans that changed` 與 `market_history_rebuilt` 那一列的 `changed`、`start_shifted`：它整張表重寫，補進來的代號以外也可能變，第 4 步別的股票的 `in_universe` 差異要對著這份清單看。
  4. 再整段重建一次特徵與 label，照下面的判準和第 2 步的備份比。
  5. 照「線上特徵覆蓋率檢查」把覆蓋率整段重跑一次：universe 的檔數變了，每天的比例跟著變。

  ```bash
  uv run python manage.py build_features --start 2010-01-01 --end <最新價日>
  uv run python manage.py build_labels --start 2010-01-01 --end <最新價日>
  ```

  - 在主機上跑，不在 worker 容器裡：特徵整段重建約 26 到 34 分鐘、峰值記憶體約 4.6 GB，label 約 6 到 10 分鐘、不到 3 GB（2026-11 的兩次整段重建）；容器和資料庫共用同一個 VM 的記憶體。整個流程要重建兩次，每次特徵加 label 約 32 到 44 分鐘，另外加上備份、補資料、比對與覆蓋率的時間。
  - 特徵重建到一半報錯時，已經寫完的年份是新的、後面的年份還是舊的；排除原因後從報錯那一年用 `--start <年>-01-01` 接著跑。
- 重建前先確認（第 3 步），缺一項的後果寫在後面：
  - `daily_price` 整張表的最小日期沒有變：panel 用它判斷一檔股票是不是在資料開始之前就掛牌。往前移的話，沒有掛牌日、第一筆報價在原本最小日期的股票會被當成那一天才上市，前 60 個交易日被排除在 universe 外。
  - 補進來的 `daily_price` 沒有落在非交易日的列：只要有一列，所有股票的特徵與 label 建置都會報錯。
  - 還原價（收盤價乘上 `adj_factor`）在每次除權息、減資前後接得上：每個事件在 `dividend_event` 都有列、事件的 `adj_factor` 不是空的，而且事件前一個交易日的 `adj_factor` 除以當天的 `adj_factor` 等於那個事件的因子。有過事件的股票 `adj_factor` 整段都是 1，代表事件沒有補進來，或事件的因子是空的；那樣事件當天是假的大跌或大漲，會進到這檔的報酬、波動與 label，也透過產業平均進到同產業的股票。
  - `market_history` 的區間涵蓋真正的掛牌期間：區間以外的股票日不在 universe，補了價量也不會進訓練。
  - `stock_master.list_date`、`delist_date` 和第一筆、最後一筆報價對得上：早於 `list_date` 或不早於 `delist_date` 的報價不會被讀，FinMind 回補時也會被濾掉；`list_date` 是空的而第一筆報價晚於資料起點時，上市天數從第一筆報價算起，前 60 個交易日不在 universe。
  - `stock_master.industry` 是產業代碼表（`apps/research/features/size_risk.py` 的 `SECTOR_CODES` 與別名）裡有的名字：空白的話這檔不屬於任何產業，`ind_sector_id` 是空的。產業用現值套這檔最後一段掛牌的整段歷史。
  - 補進來的報價中間沒有超過 250 個交易日的缺口：panel 把這麼長的缺口當成代號重新掛牌，缺口之前那一段沒有產業，缺口之後的前 60 個交易日不在 universe。
  - 處置與全額交割事件完整：少了的話，那段期間會被誤算進 universe。
- 確認只有預期的地方變了（第 4 步）：
  - 特徵，逐年比分區：別的股票只能在上面那四個欄位不同，而且只在補進來的股票在 universe 的那些天、同一個產業的列，或改用全 universe 平均或中位數的列。別的股票的 `in_universe` 與其餘欄位要相同（浮點數最後幾位的差異除外）。
    - 兩個少見的例外也會被這一條列出來，看到時對著原因判：被改的是 2330 時，`mkt_tsm_adr_gap` 會改到所有股票；某個市場某一天原本沒有任何當沖列時，`chip_day_trade_ratio_5d` 會改到那個市場的股票。
  - label，比 `label_daily`：別的股票只有 `fwd_rank_pct` 可以不同，而且只在補進來的股票排得進名次的那些天；其餘欄位相同。
  - 不符時先停，不要接著跑覆蓋率。要退回的話，特徵、label 與補進來的資料要一起退：只退一部分，當晚的重算又會留下 60 個交易日的界線。還原資料表與刪資料先回報，由使用者決定。分區從備份蓋回各 `year=` 目錄裡的檔，不要刪 `artifacts/features` 目錄本身（見「上線前」）。
- 做完之後：
  - 重建當天起，線上的模型讀到的輸入會有很小的變化，補進來的股票開始有預測；下一次每月重訓才會用到新的歷史列。寫進當次的紀錄。
  - 舊年度分區的內容變了，研究期的報表與快取會對不上，都屬預期，不要照訊息重跑：
    - `phase3_report` 會拒跑並要求重跑 `ic_report`；`ic_report` 在 holdout 之後拒絕寫入（特徵篩選已經定案，SPEC 第 6 節處理步驟 7），所以這份報表之後不能再產生。
    - `evaluate_rank`、`evaluate_targets` 對研究期的 run 會回報快取過期並要求重跑 `train`。重跑會重新擬合已經凍結的研究 run，先回報再決定。
    - 每月重訓的 `build_run` 不做這些檢查，不受影響。
  - 價格先補、股利後補時，之後第一條 chain 可能替補進來的股票發一則 `research_rebuild` 的 `by_hand` 告警（還原因子在 60 個交易日以前改過）。`notes` 裡的列都早於這次整段重建的話可以略過，判法見「研究排程」講 `by_hand` 的那一條。

## 財報實際公告日回補

Phase 1 的 `financial_statement.announce_date` 是法定截止日的下一個交易日。證交所電子書（`doc.twse.com.tw` t57sb01）列出每份財報的上傳時間，一次性回補把它改成實際可用的交易日：

```bash
uv run python manage.py backfill --source mops --dataset statement_filing --from 2009-01-01
uv run python manage.py backfill --source mops --dataset statement_filing --from 2009-01-01 --resume
```

- 每檔只查 `financial_statement` 有資料的年度，每年一次請求（金控兩次，見下），約 3.2 萬次，6 秒間隔約 53 小時。doc.twse 每分鐘大約只接受 12 次，超過就回「查詢過量，請稍後再查詢!」，client 會退避後重試（`MOPS_MIN_INTERVAL` 不能低於 5 秒）。拒收的代號用 `--retry-rejected <run_id>` 重跑。
- 上傳時間在交易日 22:40（`FILING_VISIBLE_BEFORE`，每日財報掃描的最後一次）之前算當天，之後或非交易日算下一個交易日；英文版不算。有重編報表的期別（IFRS 的「(重編)」「(第二次重編)」，舊制的「母公司財報重編」「母公司財報第二次重編」「母子公司合併報表重編」），公告日改成最後一次重編的上傳日，記一列 `statement_restated`（info）：FinMind 存的數字可能是重編後的，原始上傳日就看到會偷看。
- 會讀的報表（`REPORT_TYPES`）：合併是「IFRSs合併財報」「母子公司合併報表」，個體是「IFRSs個體財報」「IFRSs個別財報」「母公司財報」。資料類型不是「財務報告書」、或細節說明不在這些名稱（含下面的重編與附件寫法）裡的，整檔拒收，要看頁面再決定怎麼收。
- 不算公告的附件：英文版、「關係企業合併報表」、銀行的「國際金融業務分行財報」。改過會計年度的公司，舊年制那一季的「舊會計年制--<上列任一報表>」照同種報表算（目前只見過 2718 民國 101 年 Q4 的母公司財報）；同一季同種報表新舊年制並存時，分不出 FinMind 存的是哪一份，整檔拒收（`lists old and current fiscal year reports`）。
- 金控（2880–2892 等）的查詢頁先回子公司清單；client 會帶 `check2858=Y` 再查一次，拿金控自己的報表，raw 存的是第二次的參數與頁面。
- 規則（plan §8 K14）：財報的公告日就是實際上傳日，早於或晚於法定截止日都照實際。有更正紀錄的同樣照頁面上的上傳時間：它可能是更正後重傳的時間，FinMind 存的也可能是更正後的數字，拿截止日當公告日會偷看。晚於保守值（截止日的下一個交易日）的每檔記一列 `data_quality_log`（都是 info）：沒更正的是 `statement_filed_late`，有更正的是 `statement_filed_later`。同一份報表列了好幾次上傳、又沒有重編時，取最早的一次；目前只有 2534 2019-Q4、6496 2014-Q4、6625 2019-Q4 的個體報表同時列了原始與更正上傳，`financial_statement` 這三期只有合併列，不影響公告日。未查證：有些更正可能只發補正公告、沒有重傳（例如 5483 2024-Q1～Q3 的更正列是一般申報的時間），這種期別頁面上的時間早於更正，電子書清單分辨不出來。
- 每天 16:00 的 `refresh_master` 只要多一個代號，`--resume` 就會因為股票清單變了而拒絕。這時改用 `--stock` 只跑還沒跑到的代號（`etl_run.checkpoint.last_stock_id` 之後的），並把那次 run 已拒收的代號一起帶上；中斷的 run 沒有結束，不能用 `--retry-rejected`（掃描接手的期別預設不改，見下面 `statement_filing` 和 `reapply_filings` 那條）：

```bash
uv run python manage.py backfill --source mops --dataset statement_filing --from 2009-01-01 \
  $(docker compose exec -T db psql -U twp -d twp -At -c \
    "select distinct '--stock ' || stock_id from financial_statement where stock_id > '<last_stock_id>'
     union select '--stock ' || jsonb_object_keys(checkpoint->'rejected') from etl_run where run_id = <run_id>")
```

- 規則改了不用重抓：`reapply_filings` 用 `raw_mops` 裡每個「公司×年度」最新的一頁重套，幾分鐘內跑完（可加 `--stock`）。掃描接手的期別預設不改，見下面那條。

```bash
uv run python manage.py reapply_filings
docker compose exec db psql -U twp -d twp -c \
  "select check_name, count(*), sum(jsonb_array_length(detail->'filings')) from data_quality_log where check_name in ('statement_filed_late', 'statement_filed_later', 'statement_restated') group by 1"
```

- `statement_filing` 和 `reapply_filings` 預設不改每日掃描接手的期別：掃描接手的期別（第一次成功的財報掃描那天還在看的第一季起，也就是 2026-Q3 起；和 K17 補資料的界線是同一個判斷）照 SPEC §8.5 K17 那條，用掃描第一次看到的 session，`--to` 怎麼帶、帶不帶 `--stock` 都一樣跳過。
  - 掃描接手之前的期別照舊：對得到電子書上傳紀錄的列，不論是 FinMind 回補還是 K17 補進來的，公告日都改成上傳日。電子書一年一頁，所以補進 2026-Q1、Q2 之後直接跑就好，同一頁上的 2026-Q3 不會被改。
  - 真的要改掃描期別的日期，加 `--include-scan-periods`（`backfill` 只有 `--source mops --dataset statement_filing` 收這個旗標）。每檔改之前會印一行 warning，列出每個期別要改幾列。先在還原到一次性容器的副本上跑一次（見「還原到一次性容器（不碰正式的 db）」），把會改到的列匯出來交使用者決定；正式庫上用這個旗標一律是使用者的指令列。2026-Q3 已經發生的例外見下面「2026-Q3 的例外」。
- 月營收沒有歷史申報日可查，維持 Phase 1 的保守值。

### 2026-Q3 的例外（2026-11-18 修正）

2026-Q3 是每日掃描接手的第一季，但表裡有一批列不照 SPEC §8.5 寫。2026-11-18 修正的步驟是 17:00–17:13 在正式庫實際跑的，結果和事前演練的預期不同時以這裡為準；列數是當晚 22:53 查的，特徵的變動是 23:00 重算之後比對的。

- 數字來源（SPEC §8.5 財報那條：掃描接手那一季起由 MOPS 直接寫入）：
  - Phase 1 的 FinMind 財報回補（2026-11-01～11-03 開始的幾次，最大的一次是 `etl_run 53`）`--to` 都是 2026-10-30。FinMind 是用季底日期挑季別，所以把還在申報期的 2026-Q3 帶了進來，寫了 133 檔。
  - 掃描對已有的列只新增不改，K18 的覆寫也跳過掃描期別，所以這些列一直留著 FinMind 的值。
  - 其中 5 列 FinMind 給得不完整或種類不對：3592 只有 EPS，被判成個體；7710 缺 EPS、營收、淨利；3122、4772 缺 ROE 和負債比；3718 的兩個利益率是跨季累計值。2026-11-18 刪掉這 5 列，由手動掃描重寫成合併報表（`etl_run 900`）。
  - 剩下的 128 列維持 FinMind 的值。和掃描數字不同的，在掃描還看 2026-Q3 的期間（到 2027-01-14）照樣每天記在 `statement_source_mismatch`。
- 公告日（SPEC §8.5 K17 那條：用掃描第一次看到的 session）：
  - 2026-11-05 12:14 到 11-07 23:20 的整批 `statement_filing`（`etl_run 81`、`438`）和第一次掃描（`etl_run 90`，11-05 13:18）重疊，大部分跑在它之後。這兩次 run 讀到的 2026 年電子書頁，把當時已在表裡的 2026-Q3 列也改成了上傳日。
  - FinMind 寫的 133 檔裡有 53 檔，那時抓的電子書頁上還沒有 2026-Q3，公告日停在保守值 2026-12-01。電子書清單常比它自己印的上傳日期晚 1–15 天才列出報表：2026-11-17 唯讀讀這 53 檔當時的頁，有 34 檔印的上傳日早於那次抓取（例如 4772 是 11-03）。抽查的 3046、3264，MOPS 重大訊息在上傳前就公布了同樣的數字，所以上傳日沒有偷看；只抽查了這兩檔。
  - 2026-11-18 改了 55 檔：53 檔重抓 2026 年的電子書頁（`etl_run 901`，`backfill --source mops --dataset statement_filing --from 2026-01-01 --stock …`，success 53、`rejected` 是空的）；3592、3718 用已存的頁重套（`reapply_filings --stock 3592 --stock 3718`，2 列）。用電子書上傳日、不用 11-05，是使用者 2026-11-18 的決定。
  - 重抓的 53 檔落在 2026-10-22～11-13。重寫的 5 列：3122、7710 是 11-11，4772 是 11-03，3592 是 11-05，3718 是 10-28。2026-Q3 已經沒有公告日是 2026-12-01、或晚於 2026-11-18 的列；這 55 檔的 Q1、Q2 一列都沒變。
  - 2026-11-18 晚上 2026-Q3 共 1,975 列，其中 138 列的公告日早於 2026-11-05。第一次掃描是 11-05，所以至少這 138 列的日期不是掃描看到的 session。
- 重抓時，中途出現 doc.twse 的 502 或連線逾時是正常的（11-18 那次 6690 逾時一次，重試成功）。每個請求預設最多重試 4 次（`MOPS_MAX_RETRIES`）。4 次重試都失敗時整次 run 會失敗，不會記成拒收；這時用同一個指令（同樣的 `--from` 和 `--stock`）加 `--resume` 接著跑。
- 特徵：23:00 的研究晚班會重算最近 60 個交易日。55 檔自己的財報特徵從新的公告日那天開始變，之前的日子不變。`ind_ep_neutral` 是 EP 減掉當天同產業 universe 股票的中位數（沒有產業、或那個產業當天沒有 universe 股票有值時，改減全 universe 的中位數），所以這 55 檔以外的股票也有小幅變動：2026-10-28～11-17 共 270 檔、1,155 列，只有這一欄。
- 之後的季別要避免兩件事，現在都由程式擋：FinMind 財報回補的 `--to` 一律不晚於 2026-09-29（掃描接手的第一季 2026-Q3 季底的前一天），之後的季別不論還在不在申報期，都不用 FinMind 寫；`backfill --source finmind --dataset financial_statement` 的 `--to` 到了 2026-09-30 就拒絕，月營收同樣停在掃描接手的第一個月（2026-10）之前，也就是 `--to` 不晚於 2026-10-31。`statement_filing` 和 `reapply_filings` 預設不碰掃描期別（見本節上面 `reapply_filings` 之後那條）。結束日超過界線的舊 FinMind run 不能再接著跑，`--resume` 和 `--retry-rejected` 都會被拒（`--retry-rejected` 不能另帶 `--to`）；要補的代號改用 `--stock … --from … --to <界線前一天>` 開一次新的回補。

## 除權息日的公告日

`dividend_event.announce_date` 是除權息日第一次公開的那個 session，`fund_days_to_ex_date` 靠它判斷何時能用。

- 來源是 FinMind `TaiwanStockDividend` 的 `AnnouncementDate` 加 `AnnouncementTime`。驗證過它是除權息公告，不是董事會決議：2.35 萬筆有除權息日的列裡，96% 在除權息日前 30 天內，中位數 15 天。
- 換成 session 的規則和財報申報相同：交易日 `FILING_VISIBLE_BEFORE`（22:40）之前公告就算當天，否則算下一個交易日；沒有公告時間的算下一個交易日。同一個除權息日有多筆，取最早的。
- 公告晚於除權息日的（多半是事後更正）留空，資料表的約束也不允許；日誌會列出來。
- 預設只填空的：證交所、櫃買的除權除息預告表是每日的來源（見下方「除權除息預告表」），FinMind 只補它沒給的；已經有日期的列不改。FinMind 回補時一併填；現有的列用 raw 重套，不用重抓：

```bash
uv run python manage.py reapply_dividend_dates
uv run python manage.py reapply_dividend_dates --stock 2884 --stock 2885
```

- 第二行只重套指定的股票，例如修過某檔的 raw 之後。輸出 `N events dated across M stocks`；被拒收的股票逐行寫在 stderr（`rejected <代號>: <原因>`），例如 FinMind 少了 `AnnouncementDate` 欄位，或公告日落在交易日曆之外。拒收只影響那一檔。
- 重套會把同一檔存過的每一份 FinMind 回應合起來，同一個除權息日取最早的公告。所以清空再重套只能補回同樣的日期，或採用新回應裡更早的日期；FinMind 事後把公告日改晚，這樣是改不過來的，要人工更新那一列。要重填某檔（例如修過 raw 之後），先把那檔清空再重套；清掉的也包含預告表給的日期，要接著跑 `reapply_dividend_notices` 把預告表的日期補回來：

  ```bash
  uv run python manage.py shell -v 0 -c "from apps.market.models import DividendEvent as D; print(D.objects.filter(stock_id='2884').update(announce_date=None))"
  uv run python manage.py reapply_dividend_dates --stock 2884
  ```

- 減資、分割這類只有參考價、沒有配息公告的事件，FinMind 沒有日期，預告表也不列，`announce_date` 維持空的；`fund_days_to_ex_date` 只看現金股利，不受影響。
- `--earlier`：FinMind 的公告交易日比已存的日期早，就改用它；只會往前，不會往後。只對除權息日在 2026-10-31（`DIVIDEND_EXCHANGE_PRIMARY_FROM`）以後的列生效，之前的列（研究期的資料）不會動。預告表記的是「第一次看到」，只會比真正的公告晚，所以上線當天和每次核對時用這個選項把日期修回公告日。`--dry-run` 只列出會改哪些列，不寫入，最後一行印「已存日期比公告晚幾個交易日」的分布（0 是同一天，負數是已存的比較早）：

  ```bash
  uv run python manage.py reapply_dividend_dates --earlier --dry-run --stock 6655
  uv run python manage.py reapply_dividend_dates --earlier --stock 6655
  ```

- FinMind 股利不再寫除權息日在 2026-10-31（`DIVIDEND_EXCHANGE_PRIMARY_FROM`）以後的列的金額與因子，也不新增這些列；所以對這段日期重抓 FinMind 股利只會存 raw、補空的公告日。

## 每日除權息、減資、面額變更（plan 2.7）

`dividend_event` 的每日來源是證交所、櫃買，每個交易日 15:30 的 prices 批各跑一次；歷史仍是 FinMind 回補。

| 市場 | 除權息 | 減資 | 面額變更 |
| --- | --- | --- | --- |
| 證交所 | TWT49U 除權除息計算結果；`權/息` 不是「息」的列另查 TWT49UDetail | TWTAUU | TWTB8U |
| 櫃買 | exDailyQ（逐日查，區間查詢最多回 100 筆） | revivt | pvChgRslt |

- exDailyQ 一次最多回 100 筆，回滿 100 筆就整頁拒收。歷史上櫃買普通股單日最多 54 筆（2026-07-16）；哪天真的超過，那天的 `dividend_event` 會一直失敗、擋住研究閘門，要手動處理。

- ETF 的分割、反分割（證交所 TWTCAU，ETF 分割（反分割）恢復買賣參考價格表）不抓：ETF 不在研究母體，研究層也不讀 ETF 的價格；歷史上 FinMind 回補的 ETF 分割照舊留著。要接回來時放進 2.7b。

- 交易日 D 的一次執行只抓除權息（恢復買賣）日是 D 的列：結果表在 D 開盤前就公布（開盤競價基準要用），15:30 一定查得到，和 D 的行情同一批進來。不往後抓下一個交易日：先寫下的列不會被之後的執行更正，休市順延時會留下錯的那天。
- 因子：除權息 = 除權息參考價 ÷ 除權息前收盤價，和 FinMind 回補用的 `after_price` 同一個數；減資、面額變更 = 恢復買賣參考價 ÷ 停止買賣前收盤價。同一檔同一天有兩種以上時相乘。寫入或補上因子的股票會重算 `daily_price.adj_factor`；改到既有歷史時，研究排程會從受影響的交易日重建（見「研究排程」）。
- 金額：現金股利（元／股）；股票股利換成元／股（每仟股無償配股 ÷ 100，面額 10 元），和 FinMind 的單位相同。減資、面額變更的列金額是 0。退還股款的減資（例如 2026-10-12 的 2323，恢復買賣參考價 10.88、停止買賣前收盤 11.00）金額也存 0：每股退多少只在 TWTAUU 的詳細資料頁，這支不讀；因子照參考價算，還原價不受影響。
- 已有的列分兩段。除權息日在 2026-10-30 以前（FinMind 回補過的）：只補空的 `adj_factor`；金額或因子不同時不覆蓋，記一列 `dividend_source_mismatch`（info，每個執行日、每個來源一列，重跑時取代）。除權息日在 2026-10-31 以後（`DIVIDEND_EXCHANGE_PRIMARY_FROM`，多半是預告表先寫的列）：結果表的金額、因子不同就覆寫，同一列 log 裡那筆事件標 `overwritten`，同一天重跑也會留著。結果表新增的列 `announce_date` 留空：結果表不是公告，公告日由預告表給。
- raw 各頁分開存：`ex_rights`、`ex_rights_detail`、`capital_reduction`、`par_value_change`。`reprocess --dataset dividend_event` 會照網址找回各自的頁，寫入規則和每日執行一樣：除權息日在 2026-10-30 以前的列只補空的因子、不改已存的；2026-10-31 以後的列，金額或因子不同就覆寫。要用改過的解析重套某段日期：先刪掉那段 `ex_date` 的列（2026-10-31 之後的都是交易所寫的，之前的是 FinMind 回補，不要刪），`reprocess` 那段日期，再跑 `reapply_dividend_notices` 把預告表記的公告日補回來（刪掉的列裡有預告表新增的）；刪掉後沒有重寫回來的股票，用 `recompute_adj_factor --stock <代號>` 重算。
- `dividend_event` 擋研究閘門：除權息日當天的技術面報酬要用到當天的因子。閘門只認證交所、櫃買的 run（FinMind 回補不算），所以上線前的交易日不再通過 `ready_for_research`；要重算某段過去的預測，先用下面的 `fetch` 補那段的 `dividend_event`。
- 同一檔同一天有好幾張表時，因子相乘；其中一張的價格不能用、因子留空時，那天的因子整個留空，不寫只乘了一部分的數。
- 證交所在 200 回應裡回「系統忙碌中」時，client 原地退避重試，那份回應不存 raw；每個證交所端點都一樣。
- 上線時補 FinMind 回補之後的缺口（回補到 2026-10-30，catchup 只回看 14 天）：

  ```bash
  uv run python manage.py fetch --source twse --dataset dividend_event --start 2026-10-26 --end <今天>
  uv run python manage.py fetch --source tpex --dataset dividend_event --start 2026-10-26 --end <今天>
  ```

- `announce_date` 由預告表給，見下一節。排名的凍結設計讀這一欄，所以預告表上線是硬性前提，期限 2027-04-30（見「上線前」）。

## 除權除息預告表（plan 2.7b）

`fund_days_to_ex_date` 只認有 `announce_date` 的現金股利事件。結果表在除權息日當天才有列，所以每天另外抓兩個交易所的除權除息預告表，在除權息日之前就把事件和公告日寫進 `dividend_event`。

| 來源 | 端點 | 備註 |
| --- | --- | --- |
| 證交所 | `/rwd/zh/exRight/TWT48U` | 不收日期參數，帶了也回當下的名單 |
| 櫃買 | `/www/zh-tw/bulletin/prePost` | 同上；會留著本月已除權息的列 |

- dataset 是 `dividend_notice`，排在 21:30 的 night 批次。不擋研究閘門；沒抓到會出現在 22:50 `etl_runs` 的 missing（warning）。名單沒有歷史，漏掉的那天沒辦法補抓，所以 catchup 不跑它，之後任何一次成功就算補上。手動抓一次（一次只能給一天，給區間會被拒絕；日期只是 `etl_run` 的標籤，內容一律是當下的名單）。22:40 之後手動抓的名單算下一個交易日的，和當晚 21:30 那份合起來就是「連續兩個交易日」，可能當場觸發刪除；沒有必要不要在 22:40 之後手動抓：

  ```bash
  uv run python manage.py fetch --source twse --dataset dividend_notice --date <今天>
  uv run python manage.py fetch --source tpex --dataset dividend_notice --date <今天>
  ```

- 先看會寫什麼、不寫入：`preview_dividend_notices` 抓當下的名單，走和正式執行同一段程式，印出會新增、補日期、改金額、刪除的列，最後整筆交易回滾。raw、`dividend_event`、`dividend_notice`、log 都不留，也不發告警。

  ```bash
  uv run python manage.py preview_dividend_notices
  uv run python manage.py preview_dividend_notices --source twse
  ```

- 公告日的算法：名單沒有公告日欄，用「第一次看到的交易日」。抓取時刻在交易日 22:40（`FILING_VISIBLE_BEFORE`）前算當天，其餘算下一個交易日；重試拖過 22:40 或隔天才抓到的，就記成較晚的那個交易日。2026-11-11 的觀測：當天 09:23、10:45 公告的事件，15:13 已經在證交所名單上。
- 只處理除權息日還沒到的列。表上有、庫裡沒有：新增一列，金額用表上的，`adj_factor` 留空。庫裡已有：只補空的 `announce_date`。只寫 `stock_master` 有的代號。同一筆事件兩個交易所都列過時（股票轉市場），公告日取兩邊最早看到的那天。
- 金額欄寫「待公告實際收益分配金額」「尚未公告」（多半是 ETF）、空白或 `--` 的先存 0。其他讀不懂的文字會讓整份名單被拒收（`SchemaChangedError`），那天這個來源記 failed；這代表表格換了寫法，要改解析。
- 預告表新增的列在除權息日之前，金額跟著名單更新；除權息日當天結果表寫入因子後就不再跟。
- 預告表新增的列沒有因子，不會改到任何一天的還原價（`daily_price.adj_factor` 只算有因子的事件）；除權息日當天結果表寫入後，金額、因子、還原價都和沒有預告表先寫時相同，只差多了公告日。
- 每個來源每一列第一次、最後一次看到的交易日記在 `dividend_notice` 表：`created_event` 表示那列事件是預告表新增的，`withdrawn` 是判定它已從名單撤下的交易日（之後又列出來就清掉）。
- 每次執行在 `data_quality_log` 留一列 `dividend_notice`（每個交易日、每個來源一列）：`listed` 名單上未到的列數、`created`／`dated`／`revised` 新增、補日期、改金額的列數、`gone` 之前列過、該還在卻不在這份名單上的列、`sound` 名單是否正常、`removed` 刪掉的列、`unsettled` 預告表新增、除權息日已到（30 天內）卻沒有因子的列。`sound` 是 false、或 `removed`、`unsettled` 不是空的時是 warning。

### 改期或取消

- 刪除的條件要全部成立：那列是預告表新增的、還沒除權息、`adj_factor` 是空的、連續兩個不同交易日的名單都沒有它、這兩次名單都正常。只缺一次不刪。
- 名單正常：上面還有未到的除權息日，而且之前列過、該還在（除權息日還沒到、還沒判定撤下）卻不在這份名單上的列數不超過 3 列（`DIVIDEND_NOTICE_MAX_GONE`）。超過就不正常，那次不刪任何列，並記 warning。這個額度是整份名單共用的，ETF 也算在內。
- 要暫時停掉自動刪除：把 `DIVIDEND_NOTICE_MAX_GONE` 設成 0，之後只要有列不見就只記 warning、不刪；公告日照常寫入。
- 不見的列在判定撤下之前每天都算進去。所以名單連續幾天都缺一大段時，每天都是不正常，不會因為「和昨天一樣」就開始刪；要等名單恢復、或人工處理後才會再刪。
- 改期時舊日期那列照上面的規則刪掉，新日期是一列新事件，`announce_date` 是改期後第一次看到的交易日。
- 刪掉的事件之後又出現在名單上，會自動加回來，`announce_date` 沿用原本第一次看到的交易日。
- 另一個交易所之後列過同一筆事件的（股票轉市場）不刪。
- 一次超過 3 列不見（warning 每天都會出現）：到交易所網站確認。真的改期或取消的，手動刪掉事件並把那幾列標成已撤下，名單才會恢復正常（下例的代號、日期換成 `gone` 裡的）：

  ```bash
  uv run python manage.py shell -v 0 -c "
  from datetime import date
  from apps.etl.models import DividendNotice as N
  from apps.market.models import DividendEvent as D
  D.objects.filter(stock_id='6655', ex_date='2026-11-24', adj_factor__isnull=True).delete()
  N.objects.filter(stock_id='6655', ex_date='2026-11-24').update(withdrawn=date.today())
  "
  ```

- 手動還原誤刪的列：`removed` 裡有整列的內容。先確認公司沒有取消或改期，再照 log 寫回去（下例的值都來自 log）。寫回去的列不會再被自動刪，因為那筆已經標成撤下；之後它又出現在名單上時也不會重複新增。

  ```bash
  uv run python manage.py shell -v 0 -c "
  from apps.etl.models import DataQualityLog as L
  for row in L.objects.filter(check_name='dividend_notice').exclude(detail__removed=[]).order_by('date'):
      print(row.date, row.detail['source'], row.detail['removed'])
  "
  uv run python manage.py shell -v 0 -c "
  from apps.market.models import DividendEvent as D
  D.objects.create(stock_id='6655', ex_date='2026-11-24', cash_dividend='2.60000000', stock_dividend='0.00000000', announce_date='2026-11-10')
  "
  ```

- `unsettled`：預告表新增的列到了除權息日卻沒有因子，代表結果表沒有這筆。兩種情況：
  - 取消或改期發生在除權息日前兩個交易日內，來不及等到兩次名單。確認後手動刪除那一列（`D.objects.filter(...).delete()`）。
  - 除權息日當天臨時休市（例如颱風假），除權息順延到下一個交易日。順延後的那筆由結果表新增，沒有公告日。處理：把舊列的 `announce_date` 抄到新列，再刪舊列。

    ```bash
    uv run python manage.py shell -v 0 -c "
    from apps.market.models import DividendEvent as D
    old = D.objects.get(stock_id='6655', ex_date='2026-11-24')
    D.objects.filter(stock_id='6655', ex_date='2026-11-25', announce_date__isnull=True).update(announce_date=old.announce_date)
    old.delete()
    "
    ```

  這類列有現金股利、有公告日、沒有因子，`fund_days_to_ex_date` 會把它當成真的除息日，所以看到就要處理。

### 上線步驟（一次）

1. worker 重建後先 `migrate`（etl 0006，新增 `dividend_notice` 表）。
2. 乾跑：`preview_dividend_notices`，把輸出給協調看過。第一次不會有刪除；名單上已經列著的事件，`announce_date` 都會記成今天，比真正的公告晚，下一步會修。
3. 正式抓兩個來源各一次（上面的 `fetch`）。
4. 抓這些股票的 FinMind 股利，再用真正的公告日往前修。同一步也把 2026-10-31 之後已除息、沒有公告日的列補上。FinMind 的股利政策表是用配息基準日查的，還沒除息的事件基準日在未來，所以 `--to` 要給到今天之後 90 天（2026-11-11 實測：5483 除息日 2027-01-05，`--to` 只給到今天查不到，給到未來才查得到）。先用 `--dry-run` 看會改哪些列，再正式套用：

   ```bash
   uv run python manage.py backfill --source finmind --dataset dividend_event --from 2026-10-01 --to <今天後 90 天> --stock <代號> ...
   uv run python manage.py reapply_dividend_dates --earlier --dry-run --stock <代號> ...
   uv run python manage.py reapply_dividend_dates --earlier --stock <代號> ...
   ```

5. 補完公告日後重建受影響日期的特徵（見「研究排程」）。
6. 確認交易日曆涵蓋到名單上最晚的除權息日。`fund_days_to_ex_date` 算的是交易日數，除權息日晚於 `trading_calendar` 最後一天的事件算不出來、會是 NaN（2026-11-11：日曆到 2026-12-31，名單上已有 2027-01-05 的事件）。見「交易日曆延伸」。

### 核對公告提前天數

- 和 FinMind 逐筆比：對近期有除息的股票重抓 FinMind 股利（同上，`--to` 給到未來）後跑 `reapply_dividend_dates --earlier --dry-run`，看最後一行的分布。預期多數是 0（同一個交易日），1 表示收盤後才公告、當晚名單還沒列。大量出現 2 以上就要查抓取時段。
- 看整體分布，對照 FinMind 歷史（中位數 15 到 17 個日曆天、5% 分位 13 天）：

  ```sql
  SELECT count(*),
         percentile_cont(0.5) WITHIN GROUP (ORDER BY ex_date - announce_date) AS median_days,
         percentile_cont(0.05) WITHIN GROUP (ORDER BY ex_date - announce_date) AS p05_days
  FROM dividend_event
  WHERE ex_date >= DATE '2026-10-31' AND cash_dividend > 0 AND announce_date IS NOT NULL
    AND stock_id ~ '^[1-9][0-9]{3}$';
  ```

- 上線兩週後、明年 6 月除息旺季前各核對一次。

### `ex_date_unannounced`

- 22:50 的稽核另外跑的一項檢查（不在研究閘門要等的那組裡）：今天到 30 個日曆天後除息、有現金股利、沒有公告日的事件數，大於 0 記 warning。
- 會出現的情況：事件到了除息日才由結果表新增（預告表沒列過，或那幾天沒抓到），所以沒有公告日。處理：照「除權息日的公告日」用 FinMind 補（抓那檔的股利，再 `reapply_dividend_dates --stock <代號>`）。

### 以結果表為準的開關

- `DIVIDEND_RESULTS_SETTLE`（預設開）：除權息日在 2026-10-31 以後的列，結果表的金額、因子和已存的不同時覆寫。這是 SPEC 第 8 節第 5 條「除權息事件」例外的一部分。
- 關掉時，結果表對所有列都回到「不同只記、不改，空的因子照補」；預告表、公告日、刪除規則、FinMind 守門都不受影響。關掉的後果：預告表先寫的金額會一直留著，公司在除息前調整配息率、預告表沒跟著更新時，金額會和結果表不同，只留一筆 info 紀錄。還原價不受影響（因子照樣由結果表補上），`fund_days_to_ex_date` 只看金額是否大於 0、也不受影響；受影響的是金額本身的正確性。
- 要關掉時，SPEC 那一條與這一節要一起改回去。

### 重套

- `reprocess` 不收 `dividend_notice`：raw 沒有日期可以對。改用 `reapply_dividend_notices`（可加 `--source twse`），它照抓取時間的先後把存過的名單逐份重套，每份算在它抓取時刻所屬的交易日。raw 每個交易日各存一份，內容和前一天完全相同也存；同一個交易日內重抓到相同內容的只存第一份。
- 重套不會把已經判定撤下的事件加回來，不會替除權息日已到的事件新增列（那些由結果表負責），金額只跟最新一份名單、舊名單不會把它改回去，回應的 `stat` 不正常的那幾份會跳過。對每日執行跑過的資料庫重套，`dividend_event` 與 `dividend_notice` 兩張表不會變。
- 重套不發告警。每個交易日那列 `dividend_notice` log 會照重套當下的狀態重寫（`removed` 會保留，`created` 之類的列數會變成 0）。
- 沒有 `--stock`：一律重套全部名單。清掉某幾檔的 `announce_date` 之後跑它，其他股票不受影響。

## 財報每日掃描

`etl.statement_scan` 在交易日 19:00 與 22:40 讀 MOPS 彙總表，把新申報的季報寫進 `financial_statement`。

- 掃描期間：季底隔天到保守截止日（`statement_deadline`，金融業 Q1–Q3 是 5/31、8/31、11/30）後 `STATEMENT_SCAN_DAYS_AFTER`（45）天，晚交的公司也收得到。預設下全年每個交易日都有季別在掃（每天 24–36 個請求）；兩季重疊時（1 月上旬、4 月到 5 月中、7 月上旬、10 月上旬）兩季都掃。天數調小、出現沒有季別的日子時，任務回 `no period open`，不寫 `etl_run`。
- 每季抓 6 頁（3 種報表 × 2 個市場），加上前一季 6 頁算單季值；同一次掃描裡每季只抓一次，兩季重疊時共 18 頁。全部先存 `raw_mops`（`statement_scan`）再解析；頁面裡每次都不同的匯出檔名不算進去重，內容相同的頁只存一份。
- 單季值：年初至今減前一季；Q1 直接用（ROE 用前一年年報的權益）。前後季報表種類不同（個體↔合併）的，流量欄位留空。三張表都出現的公司才寫；正在上傳中的等下一次掃描，log 會寫 `scan waits for …`。
- 已過保守截止日的季別（前一季一定是，晚交期間的本季也是）頁面不該是空的：回「查詢無資料」就整次失敗，不寫入只有負債比的列。產業表少了 EPS、淨利、歸屬母公司淨利、資產、負債、權益、營業現金流任一欄（改名也算），或表外出現公司代號，也整次失敗。
- 單季 EPS：彙總表只有累計 EPS。前後季隱含股數差 5% 內用相減，否則用單季淨利 × 累計 EPS ÷ 累計淨利，進位到分；累計 EPS 不到 0.10 時進位誤差太大，不判斷股數，直接相減。對 FinMind：2026-Q2 1,980 家中 68 家差超過 0.02；2025-Q4 有 75 家，多半是 FinMind 錯（股票分割的 8422，FinMind 直接把年度減前三季）。
- 公告日：寫入的那一刻在當天 22:50 品質檢查之前就算當天，否則下一個交易日（掃描遇到退避、拖過 22:50 的就算隔天）。已有的列（任何來源）不改值也不改日期；同一期已存另一種報表種類的不寫，記 warning `statement_type_mismatch`；同一種但數字不同（EPS 差 0.02、金額差 1,000 元、比率差 1e-6 以上）的記 info `statement_source_mismatch`（規格 §8.5），列出各欄的舊值與新值。兩種 log 每天一列，重跑取代。2026-Q3 有一批列的數字和公告日不照這條，見「財報實際公告日回補」的「2026-Q3 的例外（2026-11-18 修正）」。
- `FILING_VISIBLE_BEFORE` 必須早於 `ETL_AT_CHECK_QUALITY`，設反了 settings 會拒絕載入：否則 22:40 掃描寫入的列都算隔天，回測卻把那段時間上傳的算當天。
- 錯誤照每日 ETL 的規則：網路錯誤與 5xx 重試，格式變動失敗不重試，下一次掃描再來。不進研究閘門、不進 catchup：漏掉的掃描只會讓公告日晚一點，下一次掃描就補上。有季別開放的交易日，當天沒有一次成功的掃描，22:50 的 `etl_runs` 會把 `mops/statement_scan` 列進 `missing`，記 warning 並告警，不擋研究。只有當晚的檢查會列；之後補審漏掉的交易日、或資料晚到重審時不列，因為掃描補不回來。
- 手動掃一次（只能掃今天）：

```bash
uv run python manage.py fetch --source mops --dataset statement_scan --date $(date +%F)
```

## 月營收每日掃描

`etl.revenue_scan` 在交易日 19:00 與 22:40 讀 MOPS 月營收彙總頁（`/nas/t21/{sii|otc}/t21sc03_{民國年}_{月}_{0|1}.html`，0 是國內公司、1 是國外公司），把新申報的月營收寫進 `monthly_revenue`。目前沒有其他每日來源寫月營收（FinMind 只做歷史回補），沒掃到的月份就沒有列。

- 掃描期間：營收月份的次月 1 日到法定截止日（`revenue_deadline`，2026 年起是次月 15 日）後 `REVENUE_SCAN_DAYS_AFTER`（20）天，晚交的公司也收得到。每天都有一個月份在掃（4 頁），月初幾天兩個月份重疊（8 頁）。
- 頁面大約每小時重新產生一次，頁面上的出表時間註解不算進 raw 去重。全部先存 `raw_mops`（`revenue_scan`）再解析。
- 營收由千元換成元。yoy、mom 用頁面上的去年當月、上月營收算，分母 ≤ 0 時為空，定義和 FinMind 相同；頁面上的是更正後的最新數字，所以和 FinMind 存的不一定一樣（2026-09：1,981 家中 110 家的 yoy 不同，全部是去年或當月營收被更正過）。研究層的成長率特徵自己由營收序列算，不用這兩欄。
- 格式檢查：標題要是請求的市場、年、月；每張產業表的單位都要是千元；頁面最後一列要是「全部國內／國外{市場}公司合計」（頁面被截斷就沒有這列）；產業表要有當月營收、上月營收、去年當月營收；表外出現公司代號、格子數不符、金額不是整數、同一代號出現兩次（含跨市場），都整次失敗。還沒有人申報時頁面只寫「查無資料」，是空答案；過了截止日某個市場國內加國外都沒有公司，也整次失敗。
- 公告日：寫入的那一刻在當天 22:50 品質檢查之前就算當天，否則下一個交易日，和財報掃描相同。已有的列不改值也不改日期；數字不同（營收不同，或 yoy、mom 差 1e-6 以上）記 info `revenue_source_mismatch`（規格 §8.5），每天一列，重跑取代。
- 錯誤、閘門、catchup、`etl_runs` 告警的處理和財報掃描相同（`mops/revenue_scan`）。掃描是唯一的線上來源，告警後要在掃描期間內修好；過了期間，晚交公司的那個月就沒有列。
- 不要對掃描接手之後的月份跑 FinMind `monthly_revenue` 回補：FinMind 的公告日一律是截止日後的交易日，比晚交公司的實際申報日早。這些列先寫進去的話，掃描「第一次看到的為準」會保留那個太早的日期，等於偷看。`backfill` 會擋：第一次成功的月營收掃描那天還在掃的第一個月（2026-10）起都不收，`--to` 到了那個月的次月 1 日（FinMind 最早在那天公布）就拒絕，並印出最晚能到哪天。
- 手動掃一次（只能掃今天）：

```bash
uv run python manage.py fetch --source mops --dataset revenue_scan --date $(date +%F)
```

## MOPS 歷史回補（plan K17）

FinMind 回補缺的月份、季別，用 MOPS 的月營收頁（t21sc03）和財報彙總表（t163sb04／05／20）補一次：

```bash
for y in $(seq 2013 2025); do
  uv run python manage.py fetch --source mops --dataset revenue_history --start $y-01-01 --end $y-12-31
  uv run python manage.py fetch --source mops --dataset statement_history --start $y-01-01 --end $y-12-31
done
uv run python manage.py fetch --source mops --dataset revenue_history --start 2026-01-01 --end 2026-09-30
uv run python manage.py fetch --source mops --dataset statement_history --start 2026-01-01 --end 2026-06-30
```

- 一次執行逐個日曆年處理，每年記一次 checkpoint。區間裡沒有 2013 年以後的期別就拒絕；只要有每日掃描還在看的期別（截止日加上 `REVENUE_SCAN_DAYS_AFTER`／`STATEMENT_SCAN_DAYS_AFTER` 還沒過），整次就拒絕；區間裡有每日掃描接手之後的期別（第一次成功的 `revenue_scan`／`statement_scan` 那天還在看的最早一期起），也整次拒絕。那些期別的公告日由每日掃描用第一次看到的 session 決定；過了申報期還沒有列的，是晚交或沒交的公司，用保守公告日補會比實際申報日早。月營收從 2013-01 起，更早的頁面是另一種版面；財報從 2013-Q1（IFRS）起，這一季不抓前一季，所以 ROE 是空的。
- 只寫入 standard 表還沒有的（股票, 期別）；財報只要同一期已有任何一種報表種類就不寫。公告日用保守值，和 FinMind 回補相同：月營收是 `revenue_visible_from`，財報是保守截止日的下一個交易日。
- 每個年度區間記一列 info：`revenue_history_mismatch`、`statement_history_mismatch`。`date` 是區間的最後一天，重跑同一個區間（不論哪天跑）會取代那一列，沒有任何內容就不留。`detail` 有：
  - `added`：這個區間補進來的（股票, 期別），重跑會累積保留。standard 表沒有來源欄，這是哪些列由 MOPS 補進來的唯一紀錄。
  - `rows`：已有列的數字不同。月營收只比營收，容許差 1,000 元，因為頁面以千元為單位、FinMind 以元為單位；yoy、mom 的算法本來就不同，不比。財報比所有欄位，容忍值和財報掃描相同。已有的列不改，要不要覆寫看 plan K18。
  - `types`：已有的列是另一種報表種類。
  - `incomplete`：只出現在部分彙總表的公司，這些不寫入，要人工查。
- 財報補進來之後，對那些股票跑 `statement_filing` 回補，公告日就會換成實際上傳日（掃描接手的期別預設不改，見「財報實際公告日回補」裡 `statement_filing` 和 `reapply_filings` 那條）：

  ```bash
  uv run python manage.py shell -v 0 -c "from apps.etl.models import DataQualityLog as L; print('\n'.join(sorted({a['stock_id'] for log in L.objects.filter(check_name='statement_history_mismatch') for a in log.detail.get('added', [])})), end='')" > added.txt
  test -s added.txt && sed 's/^/--stock /' added.txt | xargs uv run python manage.py backfill --source mops --dataset statement_filing --from 2013-01-01
  ```

  `test -s` 讓清單是空的時候不會變成全市場回補。

- 兩種頁面都是 MOPS 現在的狀態：彙總表只列現在還公開發行的公司，2013 年起的月營收頁也是 2026-11-04 重新產生的，所以下市公司不會出現在裡面。下市公司的財報要另外用 XBRL 檢視頁補（K17b），月營收用新站的單一公司查詢補（見「缺的月營收」，2014-01 起）。
- 每年約 48 個月營收請求、24 到 30 個財報請求，6 秒一次。避開 19:00 和 22:40 前後，那兩個時段 worker 的每日掃描也在打 mopsov。

### 下市公司的財報（plan K17b）

彙總表不列下市公司，改用 XBRL 檢視頁（t164sb01），一家公司一季一頁，下市公司也查得到：

```bash
uv run python manage.py shell -v 0 -c "from apps.market.models import StockMaster as M; print('\n'.join(M.objects.filter(delist_date__gte='2013-04-01', stock_id__regex=r'^[1-9][0-9]{3}$').exclude(stock_id__startswith='91').order_by('stock_id').values_list('stock_id', flat=True)), end='')" > delisted.txt
test -s delisted.txt && sed 's/^/--stock /' delisted.txt | xargs uv run python manage.py backfill --source mops --dataset statement_viewer --from 2013-01-01
```

- 只看 2013-Q1 起、在下市日之前結束、每日掃描已經不看、而且在每日財報掃描接手之前的季別。先問合併報表（`REPORT_ID=C`），沒有就問個別報表（`A`）；同一家公司上一季回答的種類下一季先問。
- 每一季都抓（Q1 也抓前一年 Q4，ROE 才算得出來）：standard 表沒有的季別寫入，已存的季別拿來對照、不改，之後由 K18 的 `overwrite_statements` 從 raw 改成 MOPS 的數字。單季值和彙總表用同一套換算（`statement_rows`）。前一季沒申報的，MOPS 只換算得出負債比和 Q1 除 ROE 以外的各項；其他欄位換算不出來，不比，也不記進 `statement_viewer_mismatch`。
- 合併或個體看損益表有沒有歸屬母公司淨利。金控的格式把它寫成「淨利（淨損）歸屬」底下一列「母公司業主」（2888、5820，還在上市的 2881 也是），只認這個標題底下的那一列；「綜合損益總額歸屬」底下同名的那列是綜合損益，不算。2026-11-09 之前沒認得這個寫法，2888、5820 共 87 季被當成個體，記在 `types`，K18 沒套到。修正後先重跑這兩檔的檢視頁回補（`--stock 2888 --stock 5820`，約 90 個請求，`types` 換成 `rows` 的對照），再用 `overwrite_statements --stock 2888 --stock 5820` 從 raw 重套；補上的 roe、debt_ratio 空格是 Phase 3 遮罩月份的來源之一，套完要由 Phase 3 重建財報特徵、重新判定遮罩。
- 寫入和 log 跟彙總表歷史相同：保守公告日，`statement_viewer_mismatch` 每檔股票一列（`detail.stock_id`），區間結尾是最後一季的季底，所以重跑到哪一天都是同一列。另外 `absent` 列出 standard 表沒有、兩種報表也都查不到的季別（檢視頁回「檔案不存在」或「查無資料」的查詢表單），例如下市前停止申報的公司，或 2013 年後才上市的公司在上市前沒有申報的季別；已存的季別查不到則列在 `stored_absent`，這些列 K18 沒得改；`no_revenue` 列出認不得營收科目的季別（已存的季別列在 `stored_no_revenue`），毛利率、營益率也會跟著是空的，要人工看那家公司的科目名稱。證券商的「收益合計」不當營收，和 FinMind、彙總表一致（證券、銀行的 revenue 都是空的）。重跑時沒有重讀的季別，上次記下的 `rows`、`types` 照留。
- 保守公告日對晚申報的公司偏早，下市公司又常晚申報，所以補完一定要接著跑 `statement_filing`，換成實際上傳日（doc.twse 查得到下市公司；掃描接手的期別預設不改，見「財報實際公告日回補」裡 `statement_filing` 和 `reapply_filings` 那條）：

  ```bash
  uv run python manage.py shell -v 0 -c "from apps.etl.models import DataQualityLog as L; print('\n'.join(sorted({a['stock_id'] for log in L.objects.filter(check_name='statement_viewer_mismatch') for a in log.detail.get('added', [])})), end='')" > viewer_added.txt
  test -s viewer_added.txt && sed 's/^/--stock /' viewer_added.txt | xargs uv run python manage.py backfill --source mops --dataset statement_filing --from 2013-01-01
  ```
- 91 開頭的存託憑證是外國發行人，不用這張表申報，所以排除。
- 每家公司每季約 1 個請求，6 秒一次；165 檔下市公司共 4,498 季，約 4,500–5,000 個請求，約 8 小時。和每日掃描是同一台 mopsov，在 23:00 之後、早上或沒有 ETL 的週末跑，避開 19:00 和 22:40 前後。
- 每次抓到的頁面都把 raw 的 `fetched_at` 更新成這次，內容和舊頁相同也一樣；K18 從 raw 重套時讀的是最後一次抓到的頁，所以重讀遇到空白頁、`--retry-rejected` 再抓回正常頁之後，K18 讀到的是正常頁。
- 任何一季（包括只拿來對照的已存季別）的頁面讀不懂，整檔都會被拒收，缺的季別也不會寫入。檢視頁偶爾回只有標題的空白頁（例如 1333 的 2016-Q1，重抓就正常）也是這樣；修好格式或等一下，再用 `--retry-rejected <run_id>` 重跑。

### 缺的月營收（單一公司查詢，plan K17）

彙總頁（t21sc03）不列下市公司；舊站的單一公司查詢（mopsov `ajax_t05st10_ifrs`）對下市公司只回「公開發行公司不繼續公開發行」。新站的 JSON API（`POST {MOPS_API_BASE_URL}/mops/api/t05st10_ifrs`）一家公司一個月一個請求，下市公司也查得到：

```bash
uv run python manage.py backfill --source mops --dataset revenue_company --from 2014-01-01
```

- 走過 `--from` 之後還在上市的每一檔，只問普通股（不含 91 開頭與存託憑證）上市期間 `monthly_revenue` 沒有的月份：從上市月（沒有 `list_date` 就用第一個收盤日的月份）到下市月，每日掃描已經不看，而且在每日月營收掃描接手之前（第一次成功的 `revenue_scan` 那天還在看的最早月份起都不問；twp 是 2026-11-05，所以到 2026-09）。接手之後過了申報期還沒有列的，是晚交或沒交的公司，用保守公告日補會比實際申報日早。沒有缺的股票不發請求。
- 從 2014-01 起，`--from` 再早也不問：新站 2013 年的月份回「查詢成功」但沒有 data（2026-11-08 測 5349、6238、2847 與 2330 的 2013 月份都一樣）。
- 每 6 秒一個請求（MOPS 的速率上限），避開交易日 19:00 和 22:40 前後的每日掃描。2026-11-08 在 twp 試算：走過 2,579 檔，159 檔有缺、4,177 個請求，約 7 小時。
- 數字取新台幣欄（KY 公司另有功能性貨幣欄），單位千元，乘 1,000 存成元；2026-11-08 抽 5347、4137（KY）、2823（下市）和 FinMind 已有的列比，逐位相同。yoy 用回應裡的去年同期；回應沒有上月，mom 只在前一個月也是這次查到的時候算，不拿 FinMind 的列當分母，否則留空（研究層的特徵只讀 `revenue`）。只寫 standard 表沒有的列，FinMind 已有的列不改；公告日用保守值 `revenue_visible_from`，和 FinMind 回補相同。
- raw 存在 `raw_mops`，dataset `revenue_company`；回應裡的查詢時間（`datetime`）不算，同樣的回答只存一份。
- log 和下市公司的財報相同：`revenue_company_mismatch` 每檔一列（`detail.stock_id`），區間結尾是最後一個可以問的月份的月底；下市股，以及每日掃描接手之後的上市股，這個月份不再移動，所以重跑到哪一天都是同一列。`added` 是補進來的月份；`absent` 是查了但沒有數字的月份（回「查詢成功」但沒有 data，或 code 406「查無相符資料」），例如下市前最後一個月（申報期在下市之後）或下市前停止申報；`not_public` 是 MOPS 回 code 500「公開發行公司不繼續公開發行」或「上市公司已下市」的月份，也就是那時公司已不再公開發行或已下市，只接受下市當月；更早的月份也這樣回，代表 MOPS 拒絕整家公司，那一檔記成 rejected。兩種都不寫。跑完看一下夾在兩個已有列中間的 `absent`、`not_public` 月份：MOPS 若整批改成這兩種回答，run 仍會 success，只會在這裡看出來。只問沒有列的月份，所以不會有 `rows`、`types`。
- 一個月的回答讀不懂（不是問的月份、沒有新台幣欄、本月沒有數字，或 code 不是 200，也不是 406「查無相符資料」或上面兩種 500），整檔不寫、記成 rejected，和檢視頁相同；raw 已存，但沒有從 raw 重套的指令，修好之後用 `--retry-rejected` 重問。
- 連續被拒的守門（`ETL_MAX_CONSECUTIVE_REJECTIONS`）在這裡幾乎不會觸發：沒有缺的股票不發請求、算成功，會把連續次數歸零。來源擋住時，HTTP 429 或 5xx 會讓整次停下，用 `--resume` 接著跑；回 200 但 code 不是 200（上面的 406 和兩種 500 除外）的，只會一檔一檔變成 rejected，跑完是 failed，用 `--retry-rejected` 重問。
- 中斷後用 `--resume` 從停下的股票之後接著跑；整個重跑會再問一次還缺的月份，包含上次 `absent`、`not_public` 的。

## FinMind 財報改用 MOPS 原始數字（plan K18）

FinMind 的財報有些不是當季原始申報的數字。最明顯的是現金流：奇數年的季別很多是用隔年財報的比較數，2013–2025 年共 7,029 筆不同，偶數年只有 48 筆，這會偷看。所以已存的列，改用 MOPS 當季申報的數字（K17a 的彙總表、K17b 的檢視頁），從 raw 重套，不重抓：

```bash
uv run python manage.py overwrite_statements --dry-run
uv run python manage.py overwrite_statements
uv run python manage.py overwrite_statements --stock 2330
```

- 比對範圍是同一檔、同一季、同一種報表（合併或個體）。MOPS 的列和 K17a、K17b 一樣，用 `statement_rows` 換成單季值。前一季的頁面不在 raw 裡時，只比不需要前一季的數字：負債比，以及 Q1 除 ROE 以外的各項（Q1 的累計數就是單季數）；Q2–Q4 的流量、EPS 和各季的 ROE 換算不出來，是空的，不比。已申報季別的彙總表 raw 若是空的（沒有任何公司），指令會停下來，不會默默少比一個市場。
- `revenue`、`net_income`、`operating_cf`、`debt_ratio`、`roe`：超過門檻就覆寫（金額差超過 1,000 元，比率照 `figure_differences`），FinMind 是空的就補上。
- `eps` 只補空的，不覆寫：MOPS 的單季 EPS 是累計數相減，股數加權和財報上的單季數字不同。
- `gross_margin`、`op_margin` 不拿 MOPS 覆寫：兩邊都有值時，2013–2026 只有 4 筆 op_margin 不同。MOPS 是空的約 3,350 筆，多半是 Q2、Q4，而且前一季沒有申報，單季換算不出來；FinMind 這些列多半是累計數的比率（例如 1264 的 2013-Q2 等於上半年的毛利率），由下面的清空規則處理。
- MOPS 是空的欄位，一律保留 FinMind 的值。
- 每日掃描開始看的那一季起（第一次 `statement_scan` 的 `open_periods`，目前是 2026-Q3）不改：那些季別以掃描第一次看到的數字為準。
- 檢視頁 raw 讀不懂的股票整檔跳過，指令最後列出 `set aside …`；先修好格式、`--retry-rejected` 之後再跑一次。
- 每檔股票一列 `statement_overwritten`（info），日期是該檔最後一個被改季別的季底（和 K17b 一樣，不會全部落在執行當天），記 `[原值, 新值]`。重跑時同一欄位再改一次，原值仍是 FinMind 最早的那個；這次沒動到的紀錄照留。要還原就照這列把原值寫回。
- 2026-11-07 在 twp 的 dry run：92,792 個 MOPS 列，9,988 個財報列會改；1333、1469、1715、2847、6022 的檢視頁讀不懂，跳過。後四檔是 Q1 標「YYYY年第1季」、Q2 標「YYYY年上半年度」，K17b 重讀起認得；1333 是暫時性的空白頁，`--retry-rejected` 重抓。
- 沒得比的列：彙總表不列下市公司，K17b 第一輪只抓 standard 表缺的季別和它們的前一季，所以下市公司已存的 FinMind 季別大多沒有 MOPS 可比。2026-11-07 量到 3,045 列，其中奇數年、有現金流的 1,405 列；還在公開發行的公司只有 404 列，沒有奇數年的現金流。K17b 重讀改成每一季都抓，跑完、`--retry-rejected` 之後再跑一次本指令。
- 同一個指令也清掉不是單季的毛利率、營益率（`statement_margin_cleared`，info，每檔一列）：
  - FinMind 在前一季沒申報的季別，存的是累計或兩季合併的比率，同一個序列裡混著單季和累計，YoY 類特徵會失真。
  - 2013-Q1 起：用 MOPS 當季的累計數（彙總表，沒有就用檢視頁；同一種報表），試「最近 k 季」的毛利／營收、營業利益／營收，差在 0.0001 以內算對得上。對得上單季的保留；只對得上兩季以上（含年初至今）的清成 NULL，log 記 `[原值, null, 種類]`（`cumulative`、`2q`、`3q`），可以照這列還原。
  - 對不上的保留：前一季的頁面在，單季試過也對不上的列在 log 的 `unmatched`；前一季的頁面不在、單季沒得試的列在 `untried`。前一季不在時只要對得上累計就清，所以單季剛好等於累計的值也會被清（機率很低）。
  - 2013-Q1 起但當季沒有同一種報表的 MOPS 累計數：FinMind 自己把營收清掉的，毛利率、營益率一樣清成 NULL，種類記 `unjudged`；營收還在的照留（算「沒判斷」）。不這樣做的話，MOPS 彙總表不列下市公司，清不清會跟公司日後有沒有下市有關。
  - 有檢視頁讀不懂的股票整檔不判斷，指令最後列出 `margins of … not judged`。
  - 2013 年以前沒有 MOPS 頁面可比：FinMind 自己把營收清掉（同年前面有季沒申報）、毛利率或營益率還在的，一律清成 NULL，種類記 `unverified`。2013 年後同一種列約 96% 是累計或兩季合併的值（協調 2026-11-07 定案）。`unverified`、`unjudged` 是清掉的種類，`unmatched`、`untried` 是照留的清單。
  - 只看 Q2–Q4；每日掃描看過的季別不看；log 的日期是那一檔最後一個有紀錄的季底。重跑時之前清過的紀錄照留、同一欄不重複記，`unmatched`、`untried` 換成這次的結果。
  - FinMind 的寫入端不改：季報回補已跑完，2026-Q3 起的季別走 MOPS 每日掃描。之後若重跑 FinMind 季報回補，再跑一次本指令。
  - 2026-11-07 在 twp 的 dry run（K17b 每一季重讀進行中）：2013-Q1 起清 6,914 個（`cumulative` 4,160、`2q` 2,274、`unjudged` 480），2013 年前清 3,618 個（`unverified`）；14 個對不上、305 個單季沒得試，照留；3,332 個沒有 MOPS 累計數、營收也還在，沒判斷。K17b 讀完後再跑一次。
- 公告日不動。覆寫後要重建財報類特徵（Phase 3）。

## 當沖歷史回補

當沖量從 2014 年起回補，每個市場、每一年跑一個 run。兩個市場都從 2014-01-06 開始（現股當沖開放日，之前的日期來源沒有資料，run 會停在第一天），2026 年跑到每日排程接手的前一天（2026-10-21）。先確認 `daily_price` 的歷史回補已經跑完：

```bash
for source in twse tpex; do
  uv run python manage.py fetch --source $source --dataset day_trade --start 2014-01-06 --end 2014-12-31
  for year in $(seq 2015 2025); do
    uv run python manage.py fetch --source $source --dataset day_trade --start "$year-01-01" --end "$year-12-31"
  done
  uv run python manage.py fetch --source $source --dataset day_trade --start 2026-01-01 --end 2026-10-21
done
```

- 某一年中途失敗時，看那個 run 的 `etl_run.checkpoint.last_date`，從下一個交易日用 `--start` 接著跑到年底。
- 每個市場約 3,100 個請求，3 秒一次約 2.6 小時。手動指令不和 worker 共用限速，在 ETL 時段（15:10–02:00）以外跑，或先 `docker compose stop worker`。
- 「第一頁行情存檔」是從 raw 讀的，不是設定值：任何一次對更早日期抓交易所的 `daily_price`，界線就會移到那天，那天之後到 2026-10-21 的當沖都會 SourceNotReady。回補前先確認兩個市場的界線都是 `20261022`，回補期間不要對更早的日期抓交易所 `daily_price`：

  ```sql
  select min(payload->>'date') from raw_twse where dataset = 'daily_price';
  select min(payload->>'date') from raw_tpex where dataset = 'daily_price' and request_params->>'type' = 'EW';
  ```
- 籌碼表只寫當天行情表上有的代號（K6）。歷史日期沒有存交易所的原始行情頁，價量是 FinMind 回補的，所以當沖在該市場第一頁行情存檔（2026-10-22）之前的日子，改用 `daily_price` 當天有價的代號來篩；之後的日子照舊要等當天的行情頁。`daily_price` 不分市場，所以當天的當沖表如果一個代號都沒留下（例如本市場的價還沒回補、只有另一個市場有價），run 會 SourceNotReady，不會記成成功 0 列。其他籌碼表（三大法人、融資券、借券、外資持股）仍要等行情頁。
- 兩種篩法的差別（2018 年每月第一個交易日抽查）：`daily_price` 有價的代號全部都在行情表上；行情表多出 32–41 個代號。這些是 FinMind 沒有的 ETF、TDR，加上 5 檔 FinMind 整檔沒有價格的普通股（1589、4207、4804、5355、8176），以及沒成交那天的 4415。這些代號的當沖量會略過；它們沒有價格，本來也進不了研究母體。日後如果補了這些代號的 `daily_price`，要對同一段日期跑 `reprocess --source twse|tpex --dataset day_trade --start … --end …`（只讀 raw、不發請求），否則研究層會把它們的當沖量當成 0。
- 當沖表會列出量為 0 的標的。同市場當天的表有寫入、某檔不在表上，研究層算 0；同市場當天一列當沖都沒有的，才是空值。所以兩個市場每個交易日都要有成功、而且有列的 run。

## 加權股價報酬指數

`index_daily` 的 `TAIEX_TR` 是證交所的發行量加權股價報酬指數（MFI94U）：成分股的現金股利再投入，除息不會讓它下跌。`TAIEX` 是價格指數，除息時照樣扣掉股息，7、8 月除息旺季 20 日內約差 1 個百分點。研究層的 label 用還原價，要比大盤時用 `TAIEX_TR` 才同一個口徑。

- 每日 15:30 的 prices 批抓一次，一個月一個請求；不擋研究閘門。品質檢查的指數新鮮度（`index_freshness`）含它，門檻和 `TAIEX` 一樣是當天要有收盤，沒有就記 warning，`detail.stale` 列出 `TAIEX_TR`。當天沒抓到時，22:50 的 `etl_runs` 檢查記 warning 並告警；隔天 15:10 的 catchup 補上後，會對那天重跑品質檢查，把那天的告警再送一次。
- 相對大盤版的機率模型在監控時要用預測日與到期日的 `TAIEX_TR` 收盤；到期日 D 沒抓到時，隔天 06:00 的監控把這個 run 記進 `monitor_unscored`（頁面「到期預測缺 label」），catchup 不會自動補評分。等 15:10 的 catchup 補上 D 的收盤後，手動跑 `monitor --date D`。
- 回補從 2010 年起，一個月一個請求，約 203 個、12 分鐘。先跑 `migrate`（`market.0003`），回補要在 worker 換成新程式後的第一次 15:10 之前做完；否則 `prepare_day` 的 catchup 會一天一個請求補回看期內的日子，並對那些日子重跑品質檢查、把舊告警再送一次：

  ```bash
  uv run python manage.py migrate market
  uv run python manage.py fetch --source twse --dataset return_index --start 2010-01-04 --end $(date -v-1d +%F)
  ```

- 中途失敗時，看那個 run 的 `etl_run.checkpoint.last_date`，從下一個交易日接著跑。

## 交易所逐日表補缺（plan K17c）

FinMind 的外資持股、流通股數、本益比在 2010–2020 有缺，下市股缺得特別多（約 21% 對現存股 0.4–0.7%），模型會把「缺值」學成「之後會下市」。融資券、借券賣出餘額在 2010–2026 都有缺（`chip_sbl_short_chg_5d` 在 57 檔下市股 100% 缺，現存股 1.96%）；融資券抽查 2017 年，下市股整段沒有融資資料的 2.3%、在有資料的期間內漏掉某幾天的 3.6%（現存股 0.27%、0%）。交易所的逐日全市場表列出當天所有掛牌的股票，用它把缺的補上。範圍是 2010 年起到每日排程接手的前一天（2026-10-21）：只補到 2020 年的話，2021 年後才有第一筆股數、或完全沒有股數的股票，會把 2020 年最後一個股數一路帶到下市或下一筆。

兩個市場是不同主機，各開一個終端機平行跑；同一個主機一次只跑一個指令（每個程序各有一份限速，兩個同時打同一主機就會快過 3 秒一次）：

```bash
for fill in holdings valuation margin sbl; do
  uv run python manage.py fill_from_exchange --source twse --fill $fill --start 2010-01-01 --end 2026-10-21
done
```

櫃買把 `--source` 換成 `tpex`，`sbl` 的 `--start` 改成 2012-10-02（櫃買借券表從那天才有資料）。中斷了用 `--resume <run_id>` 接著跑。某一天固定過不了檢查（`SchemaChangedError`，例如櫃買借券表有 4 列以上餘額對不上；raw 會先存，可以查）或固定回沒有資料（`SourceNotReadyError`，不存 raw）時，`--resume` 會一直停在那天。確定是來源本身的問題，就把那個 run 的 checkpoint 推到那一天再續跑，不要另開一個 run（另開的 run 從空的統計開始，卡住之前那段的 `filled`、`differences` 不會寫進 log，holdings 也不會刪掉前一段的重複股數）：

```bash
uv run python manage.py shell -c "from apps.etl.models import EtlRun; r = EtlRun.objects.get(run_id=<id>); r.checkpoint = {**r.checkpoint, 'last_date': '<卡住的那天>'}; r.save(update_fields=['checkpoint'])"
uv run python manage.py fill_from_exchange --source <twse|tpex> --fill <fill> --resume <id>
```

跳過的那天留成缺值，交給 SPEC §6 處理步驟 6 的殘餘缺口規則。`margin`、`sbl` 跳過的那天仍在 run 的 checkpoint 範圍內，Phase 3 的 `covered_days` 會把它算成交易所表已寫入，那天沒有列的股票會被當成交易所沒列它（PIT 可觀察），所以跳過前把那天和原因記下來交給 Phase 3，當成來源缺處理。櫃買借券表每列都檢查融券、借券賣出的前日餘額加減當日變動等於當日餘額；一頁最多 3 列對不上時照頁面的數字存、記 warning（例如 2013-07-31 的 6177：借券前日 124,000、當日沒有賣出或還券、當日餘額 0，FinMind 也存 0；2026-11-07 前抓過的 213 頁只有這一列），4 列以上才當成版面變更。每日抓取用的是同一個檢查：1 到 3 列對不上照存，研究閘門照常放行，只在 worker 的 log 留 warning（不寫 `data_quality_log`）；4 列以上那天的 tpex/sbl 失敗，閘門擋下當天。櫃買借券表沒有單位檢查（證交所 TWT93U 看「單位：股」、融資券表看「張」）：`sbl` 開跑幾分鐘後看一次 `etl_run.checkpoint->'differences'->'sbl'->'sample'`，已存值和交易所值差 1,000 倍就停下來查。

- `holdings`：證交所 MI_QFIIS、櫃買 insti/qfii，一天一個請求，同一頁補外資持股比率（`daily_chip.fi_holding_pct`）和發行股數（`shares_outstanding`）。`valuation`：證交所 BWIBBU_d、櫃買 peQryDate，補 `daily_valuation`。`margin`：證交所 MI_MARGN、櫃買 margin/balance，補 `daily_chip` 的融資餘額、融資限額、融券餘額（`margin_balance`、`margin_limit`、`short_balance`，張換成股）。頁面上有的股票才補，不在頁面上的（例如還沒有信用交易資格）不補；停止信用交易的股票有的照樣列在頁面上、數字是 0（例如證交所註記 `OX`），照存 0，和每日抓取相同。`sbl`：證交所 TWT93U、櫃買 margin/sbl，補 `daily_chip.sbl_short_balance`（借券賣出當日餘額，單位股），規則和 `margin` 相同。櫃買借券表 2012-10-02 才開始有資料（2026-11-07 從 2010-01-04 起二分搜尋找到的第一天有列的日子；空頁不存 raw，所以資料庫裡查不到之前的空回應），櫃買 `sbl` 從 2012-10-02 起跑。FinMind 在 2010-01-04～2012-10-01 有上櫃股的借券餘額，這段缺的沒有交易所來源，也沒有補缺的 run 涵蓋，留給 SPEC §6 處理步驟 6 當成來源缺。證交所 TWT93U 自 2012-03-19 起改用新公式（頁面註明「自101年3月19日起借券賣出餘額採用新公式計算及資訊揭露」），之前的頁面借券賣出只有前日餘額、賣出、庫存異動、今日餘額、可使用額度五欄；adapter 對 2012-03-19 以前的日子把「今日餘額」當成當日餘額讀，2012-03-19 起再出現舊欄名照樣當成版面變更。FinMind 存的同期值也是舊公式（2012-03-16、2012-03-19 兩天各 790 檔和頁面全同），但新舊公式前後不接續：2012-03-19 頁面的前日餘額和 2012-03-16 的今日餘額，805 檔裡有 212 檔不同。
- 缺才補，不分股票之後有沒有下市：
  - `daily_chip`：沒有這一列就新增（只有這次補的欄位）；有這一列時，每一欄分開看，空的才補；有值的不動。
  - `daily_valuation`：當天沒有這一列才新增，三個數字都空的不新增。
  - `shares_outstanding`：只補每檔第一筆已存股數之前的日子，照「變動才存」寫變動點；跑完時，補的最後一筆和第一筆已存股數相同的，刪掉那筆重複的已存列（生效中的股數不變），刪掉的列記在 log 的 `dropped`（`[代號, 日期, 股數]`），可以照著寫回。界線取第一次 `holdings` 補缺開跑時的第一筆已存股數（記在那個 `etl_run.checkpoint.windows`），之後的補缺、`--resume`、另一個市場都沿用，所以補進去的列不會被當成已存的界線。
- 只寫當天在 `daily_price` 有價的代號（不用歷史行情頁，K6）；當天交易所表上的代號一個都沒有價時 SourceNotReady，不會記成成功 0 列。
- 已有的值和交易所差到公布的最後一位（外資持股比、本益比、淨值比 0.01，殖利率 0.0001；融資券兩邊都是張乘 1,000、借券賣出餘額兩邊都是股，要完全相同）、或界線那天的股數不同時，不改，記在 log 的 `differences`：每種表的筆數、分下市股和現存股的筆數，和前 20 筆 `[代號, 日期, 欄位, 已存值, 交易所值]`（SPEC §8.5）。
- `etl_run` 的 dataset 是 `fill:holdings`／`fill:valuation`／`fill:margin`／`fill:sbl`，每天和寫入同一個交易記 checkpoint。跑完記一列 `exchange_fill`（info）：`filled` 是每檔補了哪段日期、幾天，`created` 是其中新增整列的部分，`totals` 分下市股和現存股的列數，`span` 是第一次開跑的起點到結尾。
- 先跑完 FinMind 的 `daily_price`、`shares_outstanding`、`daily_chip`、`daily_valuation` 回補（含 `--retry-rejected`）再跑補缺：`daily_price` 決定補哪些代號、`shares_outstanding` 決定股數的界線（第一次 `holdings` 補缺時就固定）；FinMind 寫 `daily_chip`、`daily_valuation` 時整列已存在就跳過，補缺新增的列會擋掉之後的 FinMind 回補。之後真的要再回補 FinMind，先刪掉補缺新增的列：`daily_chip` 是 `fi_holding_pct`、三個融資券欄和 `sbl_short_balance` 以外都是空的列（幾種補缺可能落在同一列：holdings 新增的列，margin 會當成已存的列補上融資券，所以不能只看其中一次的 `created`；這樣刪也會刪到 FinMind 只有外資持股比、只有融資券、只有借券或只有其中幾種的列，回補 FinMind 時會寫回來）。FinMind 回補完，對同一段日期再跑一次 `holdings`、`margin`、`sbl` 補缺，把補缺填過、FinMind 沒有的格子補回去；`daily_valuation` 的 `created` 只記每檔的日期範圍，範圍內可能夾著 FinMind 的列，要逐日分辨時從兩邊的 raw 重算。
- 補缺只替當天有價的代號寫列。之後回補某段日期的 `daily_price`，要對同一段日期重跑 `--fill margin` 和 `--fill sbl`（兩者都冪等）：否則新有價的那些股票日，交易所表有抓到、資料庫卻沒有列，會被 SPEC §6 處理步驟 6 算成 PIT 可觀察的缺，蓋掉真正的來源缺。
- 每個請求約 3.5 秒；一個市場一個 fill 2010-01-04 到 2026-10-21 約 4,130 天、約 4 小時，四個 fill 約 16 小時。可以跑的時段是平日 02:00–15:00 和週末，和每日 ETL（含 02:00 前的重試）錯開；平日 15:00 前沒跑完就停，之後 `--resume`。

## FinMind 外資持股 0 的覆寫（plan K21）

FinMind 的外資持股比有一部分存成 0，但交易所那天的頁面不是 0。依 0 連續的長度與頁面涵蓋分四類，只覆寫前兩類：

| 類別 | 條件 | 處理 |
| --- | --- | --- |
| 整段都錯 | 同一檔連續 20 天以上的 0，90% 以上的日子交易所頁面有這檔，其中 90% 以上不是 0 | 交易所不是 0 的那幾天改成交易所的值；交易所也是 0 的日子留 0 |
| 零星短段 | 連續不到 20 天的 0，交易所那天不是 0 | 改成交易所的值 |
| 長段混著幾天 | 連續 20 天以上的 0，頁面夠，但交易所不是 0 的日子不到 90% | 不動：改了會在一長段 0 裡做出 0 → 小值 → 0 的跳動 |
| 頁面不夠 | 連續 20 天以上的 0，交易所頁面有這檔的日子不到 90%（不看比例，先判這類） | 不動：只改有頁面的日子同樣會做出跳動；補齊頁面後重跑 |

- 只看普通股（`^[1-9][0-9]{3}$`，不含 91 開頭與產業是存託憑證的代號，和研究母體相同）；交易所的值讀已經存在 raw 的 `foreign_holding` 頁（證交所 MI_QFIIS、櫃買 insti/qfii，不發請求），同一天有好幾份時用最新的。
- 每覆寫一列記一列 `fi_holding_zero_replaced`（info，`date` 是那一天，`detail` 有 `stock_id`、`kind`、`old`、`new`、`source`、`raw_id`）；FinMind 和交易所的 raw 都不動。重跑只會碰到還是 0 的列，同一檔同一天不會記第二列 log。
- 要等兩個市場的持股補缺（plan K17c）都跑完、交易所的頁面都在 raw 裡再跑；先看 dry run 的數字：

  ```bash
  uv run python manage.py replace_zero_holdings --dry-run
  uv run python manage.py replace_zero_holdings
  ```

- 輸出的 `replaced` 是每個市場、每類的檔數與列數。`left` 是不動的列：`mixed_run`、`thin_run` 是兩類長段裡交易所不是 0 的檔數與列數；`unchecked` 是沒有交易所值的 0，分成 `no_page`（那天至少一個市場沒有頁面）、`unreadable`（那天至少一個市場的頁面讀不了，另記 warning）、`not_listed`（兩個市場的頁面都在、都沒列這檔）；原因是按整天判的，補缺跑到一半時兩個市場的數字會混在一起。補缺跑完後 `no_page`、`thin_run` 應該接近 0；不是的話先查補缺。
- 覆寫後外資持股類特徵的歷史值會變，要重算：`uv run python manage.py build_features --start 2010-01-01 --end <最新價日>`。

## 主檔補代號與停止交易的股票

停止交易但還沒下市的普通股留在 `stock_master`，`delist_date` 是空的；研究層把沒有 K 棒的日子當停牌，不進 universe。停牌期間 FinMind 的股票清單不再更新這檔的日期，官方下市名單上也沒有它。`load_stock_master` 把這種普通股（四碼、不是存託憑證）照 FinMind 最後一次列出的名稱、市場與產業寫成仍上市，並在輸出與 checkpoint 的 `suspended` 列出代號。ETF、ETN、特別股這些代號下市時不會出現在公司的下市名單上，所以不適用，照舊不進主檔。下市名單也會列出換市場的股票在舊市場的那一筆（例如上櫃轉上市）；普通股最後掛牌的市場在下市名單上沒有紀錄時，那一筆只當成換市場，不當成下市。上市檔數的檢查只算最新快照裡的檔數，停牌股不算進去，所以一份缺了一批普通股的快照仍然會被拒收。

只補幾檔時不要整份重跑。整份重跑會用 FinMind 的值覆寫所有列的名稱、市場、產業與下市日，`fill_industry` 補過的產業會被洗回空的。

```bash
uv run python manage.py load_stock_master --stock 1589 --stock 4804 --dry-run
uv run python manage.py load_stock_master --stock 1589 --stock 4804
```

- `--stock` 只寫指定的代號，其他列不動；`list_date` 不在更新的欄位裡，原值保留。指定的代號不在今天的上市櫃清單、不是上一段說的停牌股、也不在下市名單時，整次失敗、不寫。
- `--dry-run` 印出會新增的列（`create`）與會改的欄位（`change 代號 欄位 舊值 -> 新值`），最後印 `nothing was written`，raw 與 `etl_run` 也不留。不帶 `--stock` 時可以用來看整份重跑會改什麼，超過 50 行只印前 50 行。
- 帶 `--stock` 的執行記在 dataset `stock_master_selected`（checkpoint 的 `stocks`、`created`、`changed`），不影響整份載入拿來比對的上市檔數。
- 新增的代號沒有歷史。接著對它跑 FinMind 各 dataset 的 `backfill --stock <代號>`，再跑 `load_listing_dates --stock <代號>`，最後跑 `rebuild_market_history`。

每日 16:00 的 `refresh_stock_master` 會在 `stock_master` 那列的 `added` 列出當天有報價、主檔原本沒有的代號。多半是新掛牌：當天是官方個股月成交表標 `*` 的掛牌首日。不是新掛牌的話，就是主檔原本漏掉的股票恢復交易，例如 2026-11-09 的 4207、5355、8176（建主檔那天正在停止交易）。這種代號要補兩件事：

- 它之前的歷史沒有回補，照上面最後一條補。
- 當天 15:30 的除權息批次只寫主檔裡有的代號，所以它恢復買賣那天的減資事件沒有寫進 `dividend_event`，還原價會在那天出現假的跳動。對那一天重跑 `reprocess --source <twse 或 tpex> --dataset dividend_event --start <那天> --end <那天>`，再確認停牌前最後一天的收盤價乘上 `adj_factor` 等於頁上的恢復買賣參考價。

## 交易所產業補缺（plan K17c）

`stock_master.industry` 是空的股票（多半是 FinMind 股票清單沒有的下市股），用交易所「依產業別」的收盤行情補上。依序跑，先證交所、再櫃買；`--start` 從 2009-10-01 起，2009-12-31 那次抽樣才看得到 2010 年第一季就下市的股票：

```bash
uv run python manage.py fill_industry --source twse --start 2009-10-01 --end 2026-09-30
uv run python manage.py fill_industry --source tpex --start 2009-10-01 --end 2026-09-30
```

每個市場約 2,500 個請求、約 2.5 小時。手動指令不和 worker 共用限速，在 ETL 時段（15:10–02:00）以外跑；同一主機一次只跑一個指令。`--end` 不能晚於今天。

- 每季取最後一個交易日（區間的結尾若在季中，就取結尾前最後一個交易日），一天一個產業別一個請求：證交所 `MI_INDEX`、櫃買 `afterTrading/otc`，產業別代碼 01–38，07、13 是彙總表，不抓。回應先存 raw（`industry_quotes`），再檢查：證交所「沒有符合條件的資料」當成那個代碼沒有股票，其他 stat、日期不符就停；櫃買 stat、日期、表名、`totalCount` 不符就停。一天 36 個代碼都沒有股票也停。
- 產業名稱先用頁面自己的（證交所表名括號裡、櫃買的 `category`），`stock_master` 有用這個名稱時就照用；沒有用的（例如當年的舊名稱）才改用那個代碼底下「產業已知的股票」最多數的產業。頁面名稱是當年的分類，不會把 2022–23 年才新增的類別往回套。
- 一檔出現在好幾季時，用最後一次看到的產業。只寫產業是空的股票，已有的不動；跨市場的股票由先跑的市場補，所以要依序跑（上櫃轉上市的以證交所為準）。
- 一次執行一列 `etl_run`（dataset `fill:industry`），每天記 checkpoint（`seen`、`types`），寫回 `stock_master` 留到最後一起做；中斷了就整段重跑（約 2 小時，raw 照存）。跑完記一列 `industry_fill`（info）：`types` 記每個抽樣日每個有股票的代碼 `[採用的產業（沒得採用是 null）, 頁面名稱, 多數產業, 票數, 有產業的股票數]`，`filled` 記真的寫進去的每檔 `[產業, 代碼, 這個產業第一次看到, 最後一次看到]`，`unfilled` 列出這個市場在 `--start` 時還沒下市、跑完仍是空的股票。
- 抽樣頁整頁留在 raw，所有股票都在，不只空的那些：之後要建依時間的產業表，從 raw 加 `types` 重建，不用重抓。
- `refresh_stock_master` 不更新 `industry`，補上的值會留著；但整份重跑 `load_stock_master` 會把 FinMind 沒有的股票洗回空的，之後要再跑一次本指令（只補幾檔時用 `--stock`，見上一節）。每日的 `refresh_stock_master` 新增代號時產業也是空的，每季季底後兩個市場各跑一次（`--start` 季初、`--end` 季底）補上。
- 補完後產業類特徵的歷史值會變：`uv run python manage.py build_features --start 2010-01-01 --end <最新價日>`（不帶範圍只重算最近 60 個交易日）。中性化 IC 直接讀 `stock_master`，補完當下就會變，補完前產出的 Phase 4 報表要重算才能比。
- 2026-11-07 的 twp：3,065 檔裡 483 檔是空的，2010 年後下市或還在掛牌的 73 檔（櫃買 62、證交所 11），其餘 410 檔在 2010 年前下市，研究期間用不到。

## 市場歷史（market_history）

`market_history` 記錄每檔股票每段時間在哪個市場，讓研究層用 t 日的市場，而不是 `stock_master.market` 的現值（SPEC §8.4；panel 改讀這張表的是 Phase 3 的 PR）。2010-01-04 到 2026-11-06 有 54 檔換過市場：52 檔上櫃轉上市、2 檔上市轉上櫃。用現值算的話，這些股票在上櫃時期的 beta 和市場類特徵會拿上市的資料來算。第一次建表：

```bash
uv run python manage.py migrate market
uv run python manage.py rebuild_market_history
```

- 資料來源只有已存的外資持股 raw 頁（證交所 MI_QFIIS、櫃買 insti/qfii），不發請求。兩個市場每天各一頁，通常列出所有上市櫃股票（例外見最後一條）；同一天有好幾頁時，取最晚抓的那頁。只收 `stock_master` 裡有的代號（不在 stock_master 的代號沒有段，2026-11-07 的 twp 是 4207、5355、8176 三檔、共 9 列 `daily_price`）。讀不了的頁跳過、記 warning，最後印出來。
- 重寫的範圍：頁上定得出市場的代號才重寫。兩個交易所的頁都在的日子以頁面為準；頁面看不到的日子（只有一邊有頁，或兩邊都沒有）上已存的界線（每日報價寫的）保留。頁上從沒出現過的代號（只有每日報價寫的段），以及每天都兩邊都列、定不出市場的代號，都不動。重跑結果相同。
  - 重寫前後的段不同時，記一列 `market_history_rebuilt`（info）：`changed` 是市場或界線不同的代號數，`sample` 是其中前 20 檔的 `[代號, 原本的段, 重建的段]`；只差第一段起日的另計 `start_shifted`（新股的頁面常比報價早一天列出，重建會把起日提早一天）。
- 什麼時候要重跑：外資持股頁回補過（例如 K21 重抓）之後。只有一個交易所有頁的日子不拿來判市場（換市場那天要看兩邊才分得出來），所以當天只抓到一邊（18:30 櫃買、21:30 證交所）時跑，那天保留報價寫的段；等兩邊都抓完再跑一次，就會以頁面為準。
- 區間的規則：
  - 一檔一段一列，start_date 到 end_date 頭尾都算在內。
  - 前一段的 end_date 是下一段 start_date 的前一個日曆日。
  - 最後一段的 end_date 是空的，代表到目前為止。
  - 第一段從第一個兩個交易所的頁都在、且列出這檔的日子起算；頁面看不到的日子上有更早的報價起點時，用那個起點。更早的日子表裡查不到；研究層把查不到的股票日排除在 universe 外（協調 2026-11-08，Phase 3 實作），不退回 `stock_master.market`。
  - 某天只要有一邊沒有頁，頁面就不拿那天判市場（市場照前一天，除非報價在那天寫了界線）；每個市場缺頁的交易日印在 `trading days without a page`。
- 轉換日：交易所在股票第一個交易日的前一天，就會把它列在外資持股頁上（新上市的股票也一樣），所以上櫃轉上市時會有一天兩邊的頁都列著它（上市轉上櫃的 2341、6423 沒有這一天）。
  - 這一天算舊市場。新市場從之後第一個只有新市場列出的日子起算，通常就是隔天。第一次出現就兩邊都列的，取之後第一個只有一邊列出的市場，起點仍是第一次出現那天。
  - 依據：2026-11-07 用融資券頁核對這 52 個轉換日。49 天的情形是當天還在櫃買的融資頁、不在證交所的，隔天才出現在證交所；另外 3 天沒有反例。
  - `stock_master.list_date` 存的是原本掛牌的日子，不能拿來當界線。
- 每日 16:00 的 `refresh_stock_master` 用報價接著寫：
  - 先補上次成功的 refresh 到今天之間漏掉的交易日（15:10 的補抓會把那幾天的報價 raw 補回來），再寫今天。
  - 代號在另一個市場報價時，把舊段的 end_date 設成前一天，從那天開新的一段。表裡沒有的代號，從那天開一段。
  - 開放段的 start_date 不早於那天時不改，所以重跑同一天結果不變。
  - 漏掉的交易日沒有報價 raw、或讀不了時，跳過那天、照常寫今天，那天記在 `stock_master` 那列的 `unquoted`，並升為 warning。那幾天換市場的界線會晚；等那幾天兩個交易所的外資持股頁都在，重跑 `rebuild_market_history` 就會改正。
- 指令印出：段數和股票數、讀到的頁數、換過市場的代號、兩邊都列的股票日數、讀不了的頁、定不出市場的代號、每個市場缺頁的交易日、和原本不同的代號。
- 研究層的 panel 讀這張表（Phase 3 的 PR）：每列的市場決定市場指數（`risk_beta_250d`、`risk_idio_vol_60d`）、當沖表與借券斷點，t 日沒有區間的股票日不在 universe。panel 開始讀這張表的那次部署（Phase 3 的 PR 合併後）、第一次建表、或重建的 `changed` 或 `start_shifted` 不是 0 時（第一段的起日移動，universe 就會多或少那幾個股票日），這些特徵、`in_universe` 與 label 的歷史值都會變，要重算：`uv run python manage.py build_features --start 2010-01-01 --end <最新價日>`，再跑同範圍的 `build_labels`（每晚的 chain 只重算最近 60 個交易日的特徵、81 個交易日的 label，舊的列不會自己更新）。
- 2026-11-07 在 twp 試算：兩個市場各 4,122 頁，0 頁讀不了，約 1 分鐘、峰值記憶體約 2.5 GB；結果是 2,484 檔、2,538 段，換過市場的 54 檔，兩邊都列的股票日 52 個，沒有定不出市場的代號。
  - 2026-10-22、10-27～10-30 這 5 個交易日，兩個市場都沒有外資持股頁。
  - `stock_master` 裡的普通股在 2010 年後每個有價的股票日都有對應的段（不在 stock_master 的 3 檔見第一條）。13 檔共 2,297 列 `daily_price`（收盤價非空的 2,014 天）早於該檔的第一段：其中 6 檔是 2026-10 下旬新上市、第一段從 11-02 起算，原因是上面那 5 天沒有頁；最多的是 6794，2020-12-25～2024-05-17 有 822 天不在外資持股頁上。

## Holdout（只跑一次）

2025 年起的摺是 holdout（SPEC 第 7 節 walk-forward 第 2 條），每個 scope 用凍結設計（`production.DESIGNS[scope]` 的 `research_run_key` 有值）跑一次。跑之前先問使用者。

- 時段：最後幾個 holdout 摺讀的 label、`TAIEX_TR` 與特徵每晚都會重寫，擬合期間碰上就會報「changed while fitting」或「feature partitions changed」。避開 15:30 的價格批次、23:00 到 02:30 的研究 chain、06:00 到 08:00 的早上 chain，或先關 `RESEARCH_SCHEDULE_ENABLED`（見「研究排程」）。報了這兩種錯就用同一個指令再跑一次，會從沒寫入的摺續跑。
- 演練：`holdout --scope S --run-key S-rehearsal --rehearse [--fold N] [--bags B] [--seed K]`。在一個研究摺（預設最後一個）上用同一支擬合與 model_run 記錄函式，但快取寫成一般研究快取（`save_fold_predictions`），不 claim，也不走 holdout 的寫入保護（ticket、只寫一次的 marker）。bags 預設 1；要量正式跑的時間與記憶體時用 `--bags 5`。run_key 一律以 `<scope>-rehearsal` 開頭，正式 holdout 不收這種 key。演練也照正式的模板評估並印出報告（結論標「演練不作判定」），給 `--output` 就寫成檔，不寫 `backtest_metric`；界線一律讀最新價格日產生的研究摺（和正式跑相同），`--last-date` 只決定演練哪一摺。報告最後一段是對帳：seed 與 bags 和研究 run 那一摺相同時（預設的 `--bags 1`、seed 0 就是），把演練走 holdout 評估路徑得到的判定與旗標數值，和研究 run 同一摺用研究期評估函式算出的數字逐項比，容許誤差 0.00005；有一項不符，指令在寫完報告後以錯誤結束，不得進正式跑，先查原因。seed 或 bags 不同（例如量時間用的 `--bags 5`）時那一段寫「未對帳」與原因。所以三個 scope 各先跑一次 `--bags 1` 對帳，再用 `--bags 5` 量時間；正式跑之前看一次它的數字是否合理（天數、覆蓋率、界線來自哪幾摺）。用完 `drop_run S-rehearsal` 清掉。
- 正式：`holdout --scope S --run-key S-holdout-YYYYMMDD --output docs/reports/phase4/S-holdout-YYYYMMDD.md`。不收 `--last-date`、`--bags`、`--seed`：last_date 是最新的價格日，bags 是 `production.BAGS`（5），seed 0。claim 之前先擋掉跑不完的情況：日期晚於最新價格日、沒有 holdout 摺、某個 holdout 摺在某個 horizon 還沒有已到期的 label（季初約 21 個交易日內的最後一摺）、`label_daily` 還沒建到最新價格日（15:30 價格批次之後、23:00 建 label 之前就是這個狀態，等 label 建完再跑）、run_key 底下已有 model_run 或快取、設計不合法、沒有特徵篩選紀錄。旗標的界線也在 claim 之前從凍結設計的研究 run（`DESIGNS[S].research_run_key`）讀出，讀不出就不 claim：研究摺的快取缺了或摺邊界不同、快取過期（擬合之後特徵或 label 改過，要先重跑那幾摺的 `train`）、機率模型的 label 和設計不同、某個研究摺的指標是缺值。之後逐摺擬合 baseline 與 LightGBM，每摺兩個模型一起寫入一次；每個 model_run 的 `params["design"]` 記下跑的設計。擬合完立刻評估：判定、明顯退化旗標、參考關卡照 SPEC 第 7 節 walk-forward 第 2 條寫死，只計 `last_date` 當時 label 已到期的日子（5 日往前 5 個交易日、20 日往前 20 個），所以最後一摺的天數比測試期短，報告晚產生也不會多算；排名的指標先寫進 `backtest_metric`（run_key 是這次 holdout 的），再寫報告。報告只寫一次：`--output` 已存在、或這個 run_key 已經報告過（不論當時寫到哪個路徑），都拒跑。寫報告之前先在 `RESEARCH_CACHE_DIR/<run_key>/holdout.report` 記下 scope、狀態（達標／未達標／明顯退化）、未達的門檻（failed）、觸發的退化旗標（flagged）、報告路徑、sha256 與報告全文；記下之後、報告檔寫出之前中斷時，用同一個指令（同一個 `--output`）再跑一次，會直接把記下的全文寫出、不重新評估，換路徑會被拒。
- 中斷（重開機、記憶體不足）：用同一個指令再跑一次（強制重跑的那次連同 `--force --reason` 照打），會沿用最新那次 claim 與它的 last_date，只補還沒寫入的摺，再評估、寫報告；seed、bags、設計或 LightGBM 的特徵清單和這次 claim 已記下的 run 不同會被拒，改回開跑時的設計再續跑。續跑報「were taken but not fully written」表示某摺在佔位之後、兩個模型的檔案寫完之前被殺掉（視窗不到 1 毫秒）：這一摺沒有完整的預測、也沒有被讀過。先確認沒有別的 `holdout` 行程在跑，再刪掉 `RESEARCH_CACHE_DIR/<run_key>/` 底下那一摺的 `fold-NNN.holdout` 與 `baseline/`、`lightgbm/` 裡同號的 parquet（有幾個刪幾個），然後用同一個指令續跑；別的摺不要動。換 run_key 會被拒（要 `--force --reason`，那是重跑 holdout，SPEC 不允許只因結果不好而重跑）。claim 之後，研究的 `train` 也不能寫進這個 run_key。
- `build_run` 與每月重訓還要讀 holdout 的判定（報告標記 `holdout.report`）：
  - 「達標」：直接建。
  - 「未達標」或「明顯退化」：拒建，錯誤訊息寫出狀態與報告檔名（完整路徑在標記與 N 的 `params["production"]["holdout_release"]["report"]`）。只有使用者明確同意後，才執行 `release_holdout --scope S --status 未達標 --reason "<使用者的原因>"`（`--status` 要和報告的狀態相同，一次 claim 只能放行一次；原因會顯示在模型頁，不要寫私人資訊或主機路徑）。之後每次建在這個 holdout 上的 N，`params["production"]["holdout_release"]` 都記下放行的狀態、當時報告裡未達的門檻與觸發的退化旗標、原因、時間、報告路徑與 sha256（放行「未達標」時，報告裡的退化旗標也一起放行，所以兩者都記），並送一則 `model_holdout_release` 告警（告警只帶狀態、未達的門檻、旗標與放行時間；原因與報告路徑不進告警，因為告警內容會從 `/data-quality` API 出去）。放行之後標記若被重產或手改，`build_run` 會報「was released for another report or verdict」並拒建，出路是強制重新 claim。
  - 沒有報告標記（holdout 沒跑完或報告沒寫）：一律拒建，不能放行。
  - 沒有環境變數或設定可以跳過這個檢查。
- claim 之後才能 `build_run`，而且要 holdout 跑完：那次 claim 的每個 holdout 摺都已寫入（marker 與兩個模型的檔案都在）、每個 run 都記下和 `production.DESIGNS[scope]` 相同的設計、LightGBM 的特徵清單和現在的設計相同，`build_run` 才建；任何一條不符就拒建並寫出哪一條。

## 模型監控與換模

- `monitor --date D` 判的是 D 當天服務中的 run（D 在該 horizon 有 `prediction` 列的 run，依 API 的順序）。slot 當天沒有 `prediction` 列就不判，停機或 predict 失敗的那幾天監控會暫停；補跑時先補 `predict --date D`，再補 `monitor --date D`。
- `model_alert` 每筆帶 `mode`：`judged` 會把 active 的 run 降級（`reason` 是 `missing_reference` 時只告警）；`grace`（上線日之前補寫的日子，以及換模後 5 個交易日）與 `reset`（`restore_run` 之後、該 slot（目標 × horizon）的窗口還沒累積滿 60 列，之後換上的 run 沿用；h20 約要 80 個交易日、h5 約 65 個）只告警。被判 run 自己的恢復日晚於告警日時（恢復後補跑之前的日子），`reset_rows` 是 0。`mostly_predecessors` 為 true 表示窗口多為前任 run 的列，人工恢復前先看這個。
- `monitor`、`predict`、`promote`、`restore_run` 和手動的 `build_features`、`build_labels` 共用研究鎖，一次只跑一個（見「研究排程」）；手動指令拿不到鎖會報錯並寫出持有者，等它跑完再重跑。
- 換模日落在交易日曆最後 4 個交易日內時，寬限結束日算不出來（log 會有 warning）；12 月換模前先照「交易日曆延伸」延伸日曆。
- 換模：`promote --run-key K` 按 horizon 分開判定（排名的 5 日與 20 日各自判；區間、波動率、機率三個 20 日模型一起判）：通過的換上，沒過的那個 horizon 舊模型續用並寫 `model_promotion` 告警；同一支 run_key 之後再下一次，只處理還是 candidate 的模型：重判通過就直接換上、不算強制，仍不過就維持不換。要強制換模用 `--force --reason "<原因>"`（原因與沒過的門檻會一直顯示在模型頁該模型下方，直到它被換下；不要寫私人資訊或主機路徑）。門檻判斷後正常結束的 promote（換上或被擋）都寫一列 `model_promotion`；在那之前或之後任何一步報錯（例如非交易日、claim 不符、寫預測失敗），整筆回復、不寫。`detail.scope` 是 rank／return／interval（一次 promote 只處理一個 scope），`detail.promoted` 表示這一次有沒有換上任何一個模型，換上的列在 `detail.promoted_slots`，留在 candidate 的列在 `detail.held_slots`（附各自沒過的門檻）：門檻全過是 info（不告警），有沒過的與強制換模是 warning。同一個 scope 依 id（寫入順序）最新的那一列，就是最後一次換模嘗試的結果，涵蓋那支 run_key 當時還沒上線的每個模型；`held_slots` 裡的 horizon 服務中的仍是之前的版本（可能來自更早月份的重訓），restore 與降級不寫這一列。`data_quality` 門檻的 reason 只寫摘要（幾天有 error、最近一天是哪些檢查），完整清單在 N 的 `params["gates"]` 那一項的 `errors`（新到舊，最多 200 筆）與 `errors_total`。不帶 `--date` 時，上線日取目前線上已有預測列的最新一天（所有服務中的模型一起看；不早於建置的 as_of，也不早於那幾格已有列的最後一天），線上完全沒有預測列時才取最新一個研究資料就緒的交易日。所以晚幾天才換模、或被留下的 horizon 之後才換上，上線日會和其他模型最新的預測日對齊；as_of 到上線日之間沒有預測列是事實，不補寫。線上的預測若已多日沒跑，預設日會落在那個舊日子：手動換上前先唯讀印出預設日（`uv run python manage.py shell -c "from apps.research.promotion import first_day; print(first_day('<run_key>'))"`），並把看到的日期用 `--date` 明帶進實際指令，確認框以那個日期核對；那一天的特徵還沒建時 `promote` 會失敗、整筆回復。晚上換上一格本來就在服務的模型，會把前一個交易日那一格已顯示的列改寫成新模型的（既有行為）；建議在早上鏈跑完之後才手動換上。服務中的版本比要換上的建置新（訓練窗終點較晚）時，`promote` 整次拒絕、什麼都不換，加 `--force` 也一樣，沒有跳過的旗標；服務中的那個版本正在降級中也一樣會擋。同一支 run_key 底下一格較舊、另一格想強制時，這一支也強制不了。排程的 promote 步驟被這條擋下時，會寫一列 `research_promote` warning 並告警，那支 run_key 不再自動重試；看到這則告警表示中間有人手動換上了更新的建置。要讓較舊的模型回到線上沒有指令可用（`restore_run` 只收降級中的版本），只能重新建置。換上之後，promote 會重算那天的 `output_width_ratio` 與 `output_odds_vs_q50`（換模重寫了那天的預測），寬度比超標照樣告警，機率矛盾只記 info、不告警；重算失敗只寫 error log，換模不回復，等下一次 `monitor --date D` 再算。
- 恢復：`restore_run --run-id R --date D --reason "<原因>"`，只接受 degraded 的 run，D 不早於它最後一個預測日、不晚於今天。

## 告警

warning 與 error 一律寫 log；`.env` 設了 `ALERT_WEBHOOK_URL` 就另外 POST JSON：

```json
{"text": "2 data quality alert(s) for 2026-10-28: etl_runs error; row_count warning", "alerts": [{"date": "2026-10-28", "check": "etl_runs", "severity": "error", "detail": {}}, {"date": "2026-10-28", "check": "row_count", "severity": "warning", "detail": {}}]}
```

Slack 類的 incoming webhook 只顯示頂層的 `text`：先是則數與日期，再列出每個檢查名稱與嚴重度（error 在前，同一種重複的寫 `×N`，最多列五種，其餘寫 `+N more`）。`detail` 不進 `text`（可能很長，也可能帶來源網址），完整內容在 `alerts`。webhook 失敗只寫 log，不影響 ETL。

info 的列不送，唯一例外是 `calendar_reach` 在延伸成功、或級別變好的那一次。

### 任務失敗（`task_failure`）

排程任務因為來源以外的錯誤而失敗時發一則告警，形狀和上面相同（`check` 是 `task_failure`、`severity` 是 warning）：

```json
{"text": "task failed: etl.run_batch (OutsideCalendarError: 2027-01-04 is outside 2008-01-01..2026-12-31) args=['prices'] kwargs={}", "alerts": [{"date": "2027-01-04", "check": "task_failure", "severity": "warning", "detail": {"task": "etl.run_batch", "error": "OutsideCalendarError", "message": "2027-01-04 is outside 2008-01-01..2026-12-31", "context": "args=['prices'] kwargs={}", "first_at": "2027-01-04T15:30:00+08:00"}}]}
```

- 什麼會發：
  - Celery 判定失敗的任務：沒被接住的例外，重試用完之後才算；worker 子行程被殺或超時也算。
  - 任務自己接住、照常結束的非預期例外，Celery 看到的是成功，所以由程式自己報：`apps/etl/tasks.py` 的 `_failed`（例如景氣燈號在日曆用完那天、或程式錯誤）、15:10 補抓裡某個資料集的步驟（`apps/etl/catchup.py` 的 `_failure`）、15:10 的交易日曆延伸（`apps/etl/calendar_upkeep.py` 的 `keep_up`）。這幾處的 `context` 是資料集或步驟的標籤，不是參數。手動跑 `manage.py catchup` 遇到非來源錯誤時也會發，任務名稱是 `etl`。
  - 主機每天 03:00 的資料庫備份失敗，任務名稱是 `ops.pg_backup`，見「例行備份」。
- 什麼不發：重試中的任務；來源自己的錯誤（還沒公布、連不上、格式改變、被限流），這些照舊由 22:50 的 `etl_runs` 列出；研究排程（23:00、06:00）遇到日期超出日曆時自己寫一列 warning 就正常結束（見「交易日曆延伸」最後一小節），不算任務失敗。
- 去重：同一個任務名稱、同一天、同一種例外類別只發第一次，之後只累計。資料庫的 `OperationalError` 與 `InterfaceError` 不分任務、不分類別，整天合成一則，`text` 會寫 `database error`、第一個撞到的任務，以及 `one alert a day covers every task`；這兩種類別也包含鎖死、連線數用完這類資料庫還活著的錯誤。webhook 沒送成功（逾時、非 2xx）的那一則不算發過，下一次失敗會再送：webhook 掛著不回的期間，每次失敗都會再試一次、各等到 `ALERT_TIMEOUT`（預設 10 秒），15:10 的補抓遇到共用的程式錯誤時最多晚幾分鐘收尾；重送的那一則 `first_at` 是送出那一次的時間，當天第一次的時間看 `data_quality_log` 那一列。去重記在 Redis（36 小時過期），預設就是 broker，不用設定；Redis 連不上就每次都發。要另指一個 Redis 時才在 `.env` 設 `TASK_ALERT_REDIS_URL`：`.env` 會整份帶進容器，位址要寫容器裡連得到的服務名（例如 `redis://redis:6379/0`），寫 `localhost` 會連到容器自己、等於沒有去重；設成空字串是關掉去重。
- 內容只有例外的類別名稱，不含訊息與 traceback（別人的錯誤訊息可能帶網址或主機路徑）；唯一例外是交易日曆的錯誤，訊息是日期範圍。`text` 是任務名稱、類別（日曆錯誤加訊息）與 `context`，只顯示 `text` 的管道也看得到是哪個批次或資料集。細節看 worker 的 log。
- 另外盡力在 `data_quality_log` 記一列 `task_failure`（當天一列，`detail.tasks` 是各任務的次數、第一次時間、例外類別）；資料庫連不上時不寫。這一列永遠是 warning，不擋研究閘門與換模。
- 已知缺口：
  - worker 或 beat 整個沒在跑時沒有任何訊號，要另外看 `docker compose ps` 或主機的監控。
  - 沒設 `ALERT_WEBHOOK_URL` 時告警只在 worker 的 log 與 `data_quality_log`；日曆用完那種情況下 API 會回 503 `calendar_outdated`，品質頁讀不出這些列，這是唯一看得到的徵兆。
  - `task_failure` 那一列的日期是失敗當下的日期。週六的排程（05:30 美股收盤、06:00 研究、10:00 集保）或落在假日的每月 15 日景氣燈號失敗時，列會記在非交易日；品質頁與 `/api/status` 只列交易日，看不到這一列，告警與 log 照常。
  - 日曆用完那幾天不會有 `etl_runs` 稽核列。日曆補上後，15:10 的補抓與補審只回頭 14 天（`ETL_CATCHUP_LOOKBACK_DAYS`），更早的要照「手動補抓與重建」處理。

## 交易日曆延伸

`trading_calendar` 只到證交所已公布開休市表的年底。日期一超出日曆，每個 ETL 排程工作都會在讀日曆時失敗，研究排程則寫一列 warning 就結束、不產出預測（見本節最後一小節），所以隔年的表要在年底前接上。

### 自動延伸

`etl.prepare_day`（15:10）最前面先做日曆維護，在交易日跑；日曆用完之後則每天跑。

- 已確認（非暫定）且在今天之後的交易日少於 `CALENDAR_EXTEND_BELOW`（預設 90）時，問一次證交所隔年的開休市表。
- 還沒公布：什麼都不寫。
- 已公布：新增隔年每一天，寫一筆 `etl_run`（`trading_calendar`／`trading_calendar_extend`）。既有的已確認日不動。
- 表要通過三項檢查才寫：算出來的交易日數在 235 到 255 天、1 月 1 日休市、表上最後一個日期不早於 10 月 1 日（2021 到 2026 年的表都列到國慶日或更晚）。不過就不寫日曆，`etl_run` 記成 failed，`calendar_reach` 是 warning 並告警，要人看過表再手動處理。
- 這三項擋的是只先公布一部分的表：只列到年初會算出將近 260 天，列到春節之後天數就落在正常範圍，要靠最後一個日期才擋得住。擋不住的有兩種：「列到 10 月之後、漏掉 12 月 25 日」這種表；以及休市日換了寫法、不再出現「無交易」三個字的表（2023 與 2027 年春節前的「2 月 2 日及 2 月 3 日市場無交易」寫在最後交易日那一列，是靠這三個字讀出來的；讀不懂的句子會擋下，完全沒這三個字的句子不會）。
- 所以延伸成功那天的告警出來後，一定要有人拿證交所公告的全年交易日數與休市日對一次，不符就照「手動延伸」用 `--file` 蓋掉：

  ```sql
  select count(*) filter (where is_trading_day) as sessions,
         array_agg(date order by date) filter (where not is_trading_day and extract(isodow from date) < 6) as weekday_closures
  from trading_calendar where date between '2027-01-01' and '2027-12-31';
  ```
- 這筆 run 不在 22:50 `etl_runs` 的期望清單裡，沒公布或被擋下都不影響研究閘門。

### `calendar_reach`

每次維護寫一列 `data_quality_log`（date 是當天）：

| `detail` | 意思 |
| --- | --- |
| `sessions_left` | 今天之後已確認的交易日數，暫定日不算 |
| `ends` | 已確認的最後一天 |
| `provisional_to` | 暫定日的最後一天，沒有就是空 |
| `level` | 0：超過 60 天；1、2、3：剩 60、40、25 天以內 |
| `extension` | 這次延伸嘗試的結果：`not_needed`、`unpublished`、`extended`、`refused`、`failed`、`no_year_end` |
| `reason` | `refused`、`failed` 的原因，最多 200 字；非預期的錯誤只留例外類別，細節在 worker 的 log |

- 級別 0 是 info，其他是 warning；延伸被擋下（`refused`）那天不論級別都是 warning。永遠不寫 error，不擋研究閘門與換模門檻。
- `refused` 是表公布了但被上面的合理性檢查擋下，一定伴隨一筆 failed 的 `etl_run`；`failed` 是連不上證交所或回應讀不懂，只寫 log，隔天再試。
- 告警：延伸成功那次一律發（info）；級別和上一列不同時發一次；級別 3 每天發；`refused` 每天發。同一天重跑不重發。
- `no_year_end` 表示已確認的最後一天不是 12 月 31 日，自動延伸不處理，用下面的手動方式補到年底。

### 手動延伸

```bash
uv run python manage.py load_calendar --from 2026-12-01
```

`--from` 要早於今天，否則指令直接報錯（上面是 2026-12-02 以後跑的寫法，更早跑就換成已經過去的日子）：那天到昨天照 FMTQIK 的實際交易日重寫，今天起照開休市表。

跑之前先記下證交所公告的隔年交易日數，跑完用「自動延伸」那段的查詢對一次；手動與自動用的是同一套解析。

隔年還沒公布時會多印一行 `trading_calendar: TWSE has not published the 2027 schedule; confirmed days end 2026-12-31`。今年與隔年的表同樣要過上面三項檢查，不過就整個指令失敗、什麼都不寫；確認證交所的表沒問題而檢查太嚴時，改用 `--file` 載入人工整理的檔案。

### 暫定日曆

證交所遲遲不公布時，用檔案先載一份暫定的，讓排程繼續跑。檔案多帶 `"provisional": true`，檔內每一天都標成暫定（`trading_calendar.is_provisional`）：

```json
{"start": "2027-01-01", "end": "2027-12-31", "trading_days": ["2027-01-04"], "notes": {"2027-01-01": "中華民國開國紀念日"}, "provisional": true}
```

```bash
uv run python manage.py load_calendar --file <暫定檔>
```

- 暫定檔只能接在已確認的最後一天之後，蓋到已確認日會被拒絕。
- 暫定日不算進 `calendar_reach`，自動延伸照樣每天問；正式的表公布後，今天起的暫定日依表改寫並取消暫定，已經過去的暫定日只取消暫定（過去的日子由 `refresh_calendar` 依實際交易日更正）。
- `load_calendar --from` 與不帶 `provisional` 的檔案寫到的日子一律變成已確認。

### 日曆更正後要重建什麼

`load_calendar`、`refresh_calendar`、自動延伸只要把既有某一天的開休市翻過來，就寫一列 `calendar_changed`（date 是執行當天、warning，會告警）：`detail.days` 是每個被翻的日子原本與現在的狀態，`detail.earliest` 是最早的一天 D。只改說明、取消暫定、新增日子都不寫。重建不會自動觸發：

- D 還沒到：只影響往後數交易日的特徵（例如距離除息日的天數）；每晚的研究鏈會重算最近 60 個交易日的特徵，不用動手。
- D 已經過去：

```bash
uv run python manage.py build_features --start <D>
uv run python manage.py build_labels --start <D 往前 21 個交易日>
uv run python manage.py monitor --date <受影響的到期日，逐日>
```

D 離今天不超過 60 個交易日時，每晚的鏈會自己改正特徵（label 是 81 個交易日），仍建議手動跑一次並確認筆數。

影子帳本不用重建：成交日被改成休市時，成交自動改記到下一個交易日（`trade_date_moved`）；兩個已結算日子之間多出開市日時，帳本會停下並告警，要開新的帳本代號（見「影子帳本」）。

### 日曆不夠長時研究層留下的紀錄

日曆不夠長時，研究層會留下兩種 warning（都會告警，都不是 error）：

- `monitor_ex_date_calendar`：每次 `build_features` 跑完都會看一次，寫在這次重算的最後一天。普通股（和研究母體同一個判準，不含 ETF、特別股、存託憑證）已公告、有現金股利、除息日晚於日曆最後一個交易日的事件算不出交易日數，那些股票的 `fund_days_to_ex_date` 是空值；這一列記事件數（`count`）、最晚的除息日（`latest_ex_date`）與日曆的最後一天（`calendar_end`）。每個交易日各寫一列，同一天重跑會覆蓋；內容和當天前一次、前一個交易日那一列都不同才告警，所以條件持續時只在第一次出現與內容有變（多了事件、最晚的除息日或日曆的最後一天變了）時告警，中間隔了一個沒有這一列的交易日會再告警一次。頁面的模型檢查區顯示的是最近一個跑過 monitor 的交易日的那一列，23:00 寫的要到隔天早上才看得到。延伸日曆後，每晚的 60 日重算會把最近 60 個交易日的值補回來，之後的重算不再寫這一列；最早的公告日在 60 個交易日之前時，手動跑 `build_features --start <最早的公告日> --end <最近交易日>`。之前幾天寫下的列留著當紀錄，只有同一天再被當成重算的最後一天時才會移除。
- `research_evening`、`research_morning` 的 `detail.reason` 是 `the trading calendar does not cover the day`：23:00 的當天、或 06:00 的前一個日曆天不在日曆範圍內，排程寫下這一列（`calendar_end` 是日曆的最後一天）就結束，不重算特徵、不產出預測，每次觸發都告警。延伸日曆後，漏掉的交易日照「研究排程」的手動步驟補跑。

## 防休眠

ETL 時段（15:00 到隔天 02:00、清晨 05:15 到 06:45、週六 10:00）Mac 要醒著；螢幕可以關，不要合蓋。launchd 不會把睡著的 Mac 叫醒，所以以下兩項都要做：

1. 必要：接電源，並在「系統設定 > 電池（或能源）」開啟「顯示器關閉時避免自動進入睡眠」。這是週六集保、清晨美股收盤唯一可靠的保護。
2. 加上 launchd 的 caffeinate，讓沒接電源時的 ETL 時段也不會閒置睡眠：

```bash
cp ops/launchd/tw.stock-prediction-platform.caffeinate-*.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/tw.stock-prediction-platform.caffeinate-evening.plist
launchctl load ~/Library/LaunchAgents/tw.stock-prediction-platform.caffeinate-morning.plist
```

- 晚上那支週一到週五 15:00 執行 `caffeinate -i -t 39600`（到 02:00，涵蓋 22:40 那批的重試）；清晨那支週二到週六 05:15 執行 `caffeinate -i -t 5400`。
- launchd 不知道交易日：週末補行交易日當天要手動執行一次 `caffeinate -i -t 39600`，隔天清晨再執行 `caffeinate -i -t 5400`。
- 想讓 Mac 從睡眠中自己醒來，可以加 `sudo pmset repeat wakeorpoweron MTWRFS 05:10:00`（只能設一組時間）。
- 03:00 的例行備份不在上面兩支 caffeinate 的時段裡，只靠第 1 項；沒做到的話，Mac 睡著時備份會等醒來才補跑（見「例行備份」的限制）。
- 移除：`launchctl unload ~/Library/LaunchAgents/tw.stock-prediction-platform.caffeinate-*.plist` 後刪掉檔案。

## 例行備份

主機的 launchd 每天 03:00 跑 `ops/backup/pg_backup.sh`，把整個資料庫 `pg_dump -Fc` 成一個檔，放在 `~/Backups/stock-prediction-platform/`，留最近 7 份。

- 時段：在 22:50 品質檢查、23:00 研究鏈之後，05:30 美股收盤、06:00 研究鏈之前，碰不到每月重訓（06:00 起）。`pg_dump` 只拿 ACCESS SHARE 鎖，不擋 ETL 與研究的寫入；被擋的只有改表結構的動作（migration），部署不要排在 03:00 前後。`pg_dump` 在 db 容器裡用 `timeout` 包住，最多跑 `PG_BACKUP_TIMEOUT` 秒（預設 5400，也就是 04:30 前一定結束），每張表等鎖最多 60 秒（`--lock-wait-timeout=60s`）；超過就照失敗處理，不會拖到 05:30、06:00 的排程，也不會一直抓著快照。
- 連線：從 repo 根目錄 `docker compose exec -T db` 跑 `pg_dump`，帳號與庫名在 db 容器裡讀 `POSTGRES_USER`、`POSTGRES_DB`。主機上不經手連線字串或密碼，也不讀 `.env`。
- 權限：腳本以 `umask 077` 執行，自己建的備份目錄是 700，dump 與 log 是 600，只有本人讀得到；已經存在的目錄與 log 保持原本的權限。
- 寫檔：先寫成同目錄的 `.pg-<日期>-<時間>.dump.partial`；`pg_dump` 結束碼是 0、檔案也大於 0 bytes，才改名成 `pg-YYYYmmdd-HHMMSS.dump`。
- 保留：成功之後依檔名只留最新的 7 份 `pg-*.dump`，目錄裡的其他檔案不動。失敗時不刪任何舊檔，只刪這次的暫存檔，以 1 結束。
- log：`~/Backups/stock-prediction-platform/pg_backup.log`。開始 dump 前寫 `start`（保留數檢查沒過時只有 `failed` 那一列；備份目錄本身建不了時 log 也寫不進去，只剩告警與 `launchctl print` 的 `last exit code`）；成功寫 `end ok file=… bytes=… seconds=…`，失敗寫 `failed step=… status=… seconds=…`。`pg_dump` 自己的錯誤訊息也只在這裡。
- 告警：失敗時透過 worker 裡既有的任務失敗告警發一則（見「告警」的「任務失敗」），`text` 是 `task failed: ops.pg_backup (PgBackupFailed) step=pg_dump status=1 seconds=42`，同一天只發一次。log 的 `alert handed to the worker` 只表示 worker 跑完了這段程式；webhook 沒送到時，同一份 log 的上方會有 worker 印的 `task failure alert webhook failed`。告警程式另外盡力記當天那一列 `task_failure`（warning，會算進頁首的警告數，不擋研究閘門）。送出去的只有步驟、結束碼、秒數，不含路徑與錯誤訊息。
- `step` 的意思：`folder` 建不了備份目錄（例如 `PG_BACKUP_DIR` 指到沒掛上的外接碟），`repo` 進不了 repo 目錄（只有腳本被搬走時才會發生，這一步的告警多半發不出去），`keep_count`、`time_limit` 是 `PG_BACKUP_KEEP`、`PG_BACKUP_TIMEOUT` 不是正整數，`dump_timeout`（結束碼 124）是超過時間上限，`pg_dump` 是 `pg_dump` 或 `docker compose exec` 失敗（含 Docker 沒開；等鎖超過 60 秒也是這一種，log 裡會有 `canceling statement due to statement timeout` 與那句 `LOCK TABLE`），`empty_dump` 是結束碼為 0 但檔案是空的，`rename` 是改名失敗，`signal` 是被中止（例如關機）。
- 可調：`PG_BACKUP_DIR`（預設 `~/Backups/stock-prediction-platform`）、`PG_BACKUP_KEEP`（預設 7）、`PG_BACKUP_TIMEOUT`（秒，預設 5400）。排程跑的要寫進 `~/Library/LaunchAgents` 那份 plist 複本的 `EnvironmentVariables`，shell 裡 export 的不會帶進 launchd。

### 安裝

腳本要放在正式容器所在的那份 checkout：`docker compose` 用目錄名當專案名，在別的 worktree 跑，會找不到正式的 db 容器而失敗。plist 寫的是 `$HOME/Project/stock-prediction-platform`，checkout 在別處就改 plist 複本裡那一行。

```bash
cp ops/launchd/tw.stock-prediction-platform.pg-backup.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/tw.stock-prediction-platform.pg-backup.plist
```

- 第一次在 repo 根目錄手動跑一次 `sh ops/backup/pg_backup.sh`，記下秒數與檔案大小（秒數接近 5400 就調高 `PG_BACKUP_TIMEOUT`，但要在 05:30 之前結束），確認 8 份放得下（保留的 7 份加上正在寫的那份：新檔寫完、改名之後才刪最舊的）。
- 再用 launchd 的環境跑一次（工作目錄是 `/`、PATH 只有 plist 裡那一行，手動跑測不到這些差異）：`launchctl kickstart gui/$(id -u)/tw.stock-prediction-platform.pg-backup`，跑完用下一小節那行檢查。
- 移除：`launchctl unload ~/Library/LaunchAgents/tw.stock-prediction-platform.pg-backup.plist` 後刪掉檔案；已經寫好的備份檔不會被動到。

### 看最近一次有沒有成功

```bash
d=~/Backups/stock-prediction-platform; ls -l "$d" | grep " pg-$(date +%Y%m%d)-.*\.dump$" && tail -n 1 "$d/pg_backup.log" || { echo "今天沒有備份檔"; tail -n 5 "$d/pg_backup.log"; }
```

- 03:00 之後才有當天的檔；改過 `PG_BACKUP_DIR` 的話，把 `d=` 換成那個目錄。印出「今天沒有備份檔」時看後面的 log：
  - 有今天的 `failed`：跑了但失敗。
  - 最後一列是前一天的 `end ok`：今天根本沒跑（排程沒載入、Mac 關著、03:00 睡著還沒醒），或備份目錄本身建不了（見上方 log 那一條）。
  - 最後一列是今天的 `start`，而且下一條的 `launchctl print` 看到 `state = running`：還在跑，或卡住了（時間上限只管容器裡的 `pg_dump`，Docker 本身卡住時不受管；卡住時 launchd 不會再起下一次）。確定卡住就用 `launchctl kill TERM gui/$(id -u)/tw.stock-prediction-platform.pg-backup` 中止。
- launchd 有沒有跑、結束碼是多少：`launchctl print gui/$(id -u)/tw.stock-prediction-platform.pg-backup | grep -E 'state|last exit code'`。
- 檔案讀不讀得懂（只讀目錄，不還原資料）：`docker compose exec -T db pg_restore --list < ~/Backups/stock-prediction-platform/pg-YYYYmmdd-HHMMSS.dump | head`。

### 還原到一次性容器（不碰正式的 db）

```bash
docker run -d --name twp-restore -e POSTGRES_HOST_AUTH_METHOD=trust \
  -v "$HOME/Backups/stock-prediction-platform:/backup:ro" postgres:16
docker exec twp-restore sh -c 'until pg_isready -h 127.0.0.1 -U postgres; do sleep 1; done'
docker exec twp-restore createdb -U postgres twp
docker exec twp-restore pg_restore -U postgres -d twp --no-owner --no-privileges -j 4 /backup/pg-YYYYmmdd-HHMMSS.dump
docker exec twp-restore psql -U postgres -d twp -c "select max(date), count(*) from daily_price"
docker rm -f -v twp-restore
```

- 這個容器不開對外的 port，只能用 `docker exec` 進去；備份目錄唯讀掛載。資料放在容器自己的匿名 volume，`docker rm -f -v` 會一起刪掉。要有大約和正式庫一樣大的空間（15 GB 起）。
- `pg_isready` 要帶 `-h 127.0.0.1`：映像第一次初始化時會先起一個只聽 socket 的暫時 server，只看 socket 會在它重開前就判成好了。
- `--no-owner --no-privileges` 讓表都屬於 `postgres`，不用先建 `twp` 這個角色。
- 拿備份蓋回正式的 db 不在這份流程裡，要做之前先問使用者。

### 限制

- 備份和資料庫在同一台 Mac、同一顆硬碟：防得了誤刪、資料寫壞、升級失敗，防不了硬碟壞掉或整台機器遺失。要防這種，得另外把檔案複製到外接碟或別台機器（目前沒做）。
- Mac 關機或睡著時不會跑。睡著時 launchd 在醒來後補跑一次，錯過幾次都只補一次，可能撞上 05:15 之後的排程，只會多吃 IO；關機錯過的不補。
- 排程本身沒跑（plist 沒載入、被移除、Mac 關著）不會有任何告警。
- Docker Desktop 或 worker 沒在跑時告警發不出去，唯一的痕跡是 log 裡的 `alert not sent` 和備份目錄裡沒有當天的檔，用上面那行檢查。備份目錄本身建不了時連 log 都沒有，只剩 `launchctl print` 的 `last exit code`。
- 週末失敗時，`task_failure` 那一列的日期落在非交易日，品質頁與 `/api/status` 看不到，Discord 照發。
- 被 `kill -9` 或斷電時，暫存檔 `.pg-*.dump.partial` 會留下，之後不會自動清，看到就手動刪。正常關機或 `launchctl unload` 送的是 SIGTERM：腳本要等手上的 `pg_dump` 結束才會刪暫存檔、記成 `signal`，但 launchd 只等一小段時間（`ExitTimeOut`，用系統預設，長度沒實測過）就送 SIGKILL，dump 跑得比這久時暫存檔照樣留下、也不會有 `signal` 那一列。
- 備份檔是整個資料庫的完整內容（含 raw 層），不要放進公開或雲端同步分享的資料夾。
- 第一次實跑（2026-11-16，正式庫約 15 GB、45 張表、42,950,105 列）：手動跑 496 秒，launchd 的環境（`kickstart`）跑 474 秒、`last exit code = 0`；兩次的檔案都是 5,804,815,096 bytes（約 5.8 GB，8 份約 46 GB）。目錄 700、dump 與 log 600。`pg_restore --list` 讀得懂（262 筆，其中 45 筆 TABLE DATA）。照上面那段還原到一次性容器，`pg_restore` 結束碼 0、180 秒，還原後約 12 GB，45 張表逐表列數與正式庫相同。約 8 分鐘離 5400 秒的上限很遠，不必調；資料每天變多，秒數與大小會跟著長，看 log 的 `end ok` 那一列。
- 03:00 的定時觸發（2026-11-17、11-18 兩天）：都在 03:00:02 寫下 `start`（plist 排的是 03:00，那兩天 log 裡沒有別的 `start`）；11-17 跑 480 秒、5,806,434,945 bytes，11-18 跑 472 秒、5,809,399,186 bytes，兩天都是 `end ok`。準時開始表示那兩次 03:00 時 Mac 是醒著的，所以下一條的「睡著後的補跑」仍然沒測到。
- 未驗：launchd 的 `ExitTimeOut` 有多長、Mac 睡著後的補跑、失敗時告警真的送到（沒有故意弄失敗過）。
