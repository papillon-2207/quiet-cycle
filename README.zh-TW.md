# Quiet Cycle

**有型別標註的 Python 函式庫：處理月經事件資料、以精確算術預測，並開發多因素模型。**

匯入紀錄，重播預測當下已知的資料，訓練一個小模型，把它凍結成 JSON，再拿這個模型檔到別的應用程式使用。不需要前端、帳號、資料庫、雲端模型或訓練服務。

這個函式庫可以實際執行，但**臨床準確度並未確立**。0.3.0 在 0.2.0 的歷史基線之外，加入了以資料擬合的多因素模型。它沒有附上用真人資料訓練的權重，也不宣稱整合了所有已發表的演算法，或勝過商用產品。隨附的群組是軟體測試用的合成資料，其權重不可用於提供給患者的預測、避孕、診斷，或是否就醫的判斷。

[English](README.md) · [證據回顧](docs/EVIDENCE_REVIEW.md) · [訓練契約](docs/TRAINING.md) · [實際測試](docs/TEST_REPORT.md)（連結的文件為英文）

[安裝](#安裝與執行) · [數學](#數學規格) · [訓練](#用已授權的資料訓練) · [介面](#資料與介面) · [驗證](#驗證這個版本)

## 安裝與執行

需要 Python 3.11 以上。核心執行時唯一直接相依的套件是 Pydantic；NumPy 只用在一個獨立的測試，學習器不用它。下面的指令安裝的是這份 checkout，不假設 PyPI 上已有發布版本。

請在 repo 根目錄執行，最好在虛擬環境裡。範例目錄裡是產生出來的合成檔案，不是患者資料：

```sh
python -m pip install .
python examples/train_multifactor.py --output ./quiet-cycle-example
quiet-cycle forecast ./quiet-cycle-example/request.json --model ./quiet-cycle-example/model.json
```

範例在彼此分開的合成分區上擬合、選擇、校準並評估一個模型，並寫出請求、模型檔、預測與評估結果，讓每一步都能重現。它不會下載任何健康紀錄。

在 Python 裡嵌入**同一個擬合好的模型**：

```python
from pathlib import Path
from quietcycle import PipelineRequest
from quietcycle.learning import FittedModel, MultiFactorPipeline
from quietcycle.serialization import loads

folder = Path("quiet-cycle-example")
model = FittedModel.model_validate(
    loads((folder / "model.json").read_text(encoding="utf-8"))
)
request = PipelineRequest.model_validate(
    loads((folder / "request.json").read_text(encoding="utf-8"))
)
result = MultiFactorPipeline(model).run(request.dataset, request.query)

print(result.status)
print(result.point_date)
for interval in result.intervals:
    print(interval.nominal_coverage_ppm, interval.start, interval.end, interval.unbounded)
```

手上沒有擬合用的群組資料時，`CyclePipeline().run(dataset, query)` 仍提供**未校準的歷史基線**；它不能等同於經過驗證的多因素模型。見[基線範例](examples/basic.py)。

## 有哪些改變

0.2.0 會接收生理量測，但不學習它們和週期長度的關係。從 0.3.0 起，量測與症狀可以影響一個擬合出來的殘差模型。訓練、候選選擇、校準與測試彼此分開。模型檔記錄精確的係數、特徵轉換、選定的超參數、校準殘差與來源紀錄（provenance）；它是資料，不是可執行的 pickle。

| 元件 | 已提供的行為 |
| --- | --- |
| 輸入 | Python、JSON、JSON Lines、CSV、mapping 形式的資料列、有限度的 FHIR R4 Observation |
| 時間重播 | 修訂、匯入與回報時間、刪除紀錄（tombstone）、明確標示的來潮連續性 |
| 特徵 | 歷史、回報的症狀比率與影響程度、正規化後的感測器水準與變化 |
| 學習器 | 精確的 ridge 候選，在保留資料上混合與選擇 |
| 不確定性 | split-conformal 整數日區間；所需秩次超過校準樣本數時為無限大 |
| 輸出 | 有型別的 Python 物件、canonical JSON、CLI、選用的 HTTP |
| 研究延伸 | 另一套精確的持續時間與狀態引擎，參數由呼叫端提供 |

新的結果是**區間預測**，不是完整的機率分布。它不會從兩個分位數硬湊出「三天內來潮」的機率。

## 數學規格

以下是已實作的公式，不是未來的架構提案；文中引用的原始碼位置標出對應的函式。在明確規定的特徵量化之後，所有擬合運算都用 Python 整數與 `Fraction`。定點量化是建模上的選擇，不是隱藏的數值精度。

### 1. 預測當下可得的資訊

事件修訂 $e$ 的得知時間定義為

```math
k_e = \max\left(t_{\mathrm{recorded},e},\;t_{\mathrm{imported},e}\right).
```

截止時間為 $t$ 的查詢，只看得到該受試者 $k_e\leq t$ 的修訂，每個事件取當時可得的最新修訂。事後的更正不能讓較早的重播變好。事件日期也必須出現在查詢的當地日期快照裡。見 [`ledger.snapshot`](src/quietcycle/ledger.py)。

訓練出的模型檔只適用於一個**固定的時間點（landmark）** $d$，也就是距已確認的來潮日 $A$ 經過的天數。預設 $d=20$ 是週期第 21 天，不是第 20 天。它要求有明確的「沒有來潮」回報，一直涵蓋到查詢前最後一個已過完的日子。不知道的日子不算「沒來」的證據。下一次來潮仍可能就在今天，所以可接受的目標是 $L\geq d$，不是 $L>d$。

預設歷史是 3 到 12 個已確認、彼此連續的間隔。連續性中斷的地方，不會被切成虛構的週期。情境改變之前的間隔會被排除；暫停、宣告非自然週期，以及本週期內發生的情境改變，都會使函式庫不做預測。這些門檻是工程上的範圍限定，不是臨床診斷。

### 2. 因果特徵萃取

設 $\mathcal H_i$ 為案例 $i$ 符合資格的歷史，個人基線為

```math
b_i=\mathrm{median}_{\ell\in\mathcal H_i}\,\ell.
```

歷史特徵還包括最近一個間隔、中位數絕對偏差、最近一個與前一個間隔的差，以及間隔個數。

對每個感測指標 $m$，以 $v_{i,m,t}$ 表示**已過完**的日子 $t$ 上的樣本。先取每日中位數，再彙整最近的時間窗 $W_r$ 與它之前的參考時間窗 $W_b$：

```math
u_{i,m}
=\mathrm{median}_{t\in W_r}\left(\mathrm{median}(v_{i,m,t})\right).
```

```math
\Delta_{i,m}
=u_{i,m}-\mathrm{median}_{t\in W_b}\left(\mathrm{median}(v_{i,m,t})\right).
```

預設值：最近 3 天、參考 7 天，每個需要的時間窗至少有 2 個量測日。手腕溫度、靜止心率、RMSSD HRV 與睡眠時間是各自獨立的指標，單位以精確方式換算。同一時間窗內來源、方法或部位不同的資料流不會被平均；該特徵改為缺失並加上標記。這個函式庫不宣稱能清理原始光學訊號或校正感測器硬體偏差。

症狀 $s$ 有 $P$ 個明確回報「有」的日子、 $N$ 個明確回報「沒有」的日子：

```math
r_{i,s} = \frac{P}{P+N}, \qquad P+N>0.
```

若 $P+N=0$，這個值是缺失，不是零。影響程度特徵取現有評分的平均；明確回報「沒有」算零分。互相矛盾或不確定的回報，不會變成「沒有」的觀測。預設症狀為頭痛、疲倦、腹痛與腸胃症狀，名稱可以設定。見 [`learning.landmarks.make_landmark`](src/quietcycle/learning/landmarks.py)。

### 3. 只用訓練資料的標準化、缺失與交互作用

設 $O_j$ 為特徵 $j$ 有觀測值的訓練案例。**只用訓練資料的觀測值**計算

```math
c_j=\mathrm{median}_{i\in O_j}\,x_{ij}.
```

```math
s_j=\frac{1}{|O_j|}\sum_{i\in O_j}|x_{ij}-c_j|.
```

這個尺度是相對於中位數的**平均**絕對偏差，不是前面歷史特徵用的中位數絕對偏差。為零時設 $s_j=1$。訓練時從未觀測到的欄位，在推論時停用，即使之後出現了也一樣。

這裡 $\mathrm{clip}(v,\ell,u)=\min(u,\max(\ell,v))$。有觀測值時使用

```math
z_{ij}=\frac{1}{q}\left\lfloor q\,\mathrm{clip}
\left(\frac{x_{ij}-c_j}{s_j},-B,B\right)+\frac12\right\rfloor;
```

缺失時 $z_{ij}=0$，另一個缺失指標欄位為 1。預設 $B=8$、 $q=1000$，用來限制離群值與精確運算的成本；被截斷的值會加上標記。剛好在一半的值往正無限大進位。事先宣告的交互作用有兩個：溫度變化 × 心率變化，以及疲倦比率 × 睡眠變化，都用標準化之後的值。缺少輸入時交互作用為零，缺失指標仍然可用。訓練中為常數的欄位會被移除，截距除外；訓練中從未缺失的特徵，其缺失指標也在此列。這種特徵在預測時缺失，會以 $z=0$（訓練中位數）進入，預測也不會為它標出問題，只有 landmark 裡的 `null` 值看得出來。見 [`learning.fitting.fit_columns` 與 `vector`](src/quietcycle/learning/fitting.py)。

### 4. 精確的正則化殘差模型

預測殘差 $r_i=L_i-b_i$。對每個事先宣告的特徵族與正的懲罰係數 $\lambda$：

```math
\hat{\beta}_{\lambda} = \arg\min_{\beta}
\left[
\sum_{i\in\mathrm{train}}\left(r_i-x_i^\top\beta\right)^2
+\lambda\sum_{j=1}^{p-1}\beta_j^2
\right].
```

其中 $x_i$ 是轉換後的設計向量，包含截距、選入的缺失指標與選入的交互作用； $p$ 是它的長度。截距 $\beta_0$ 不受懲罰。正規方程為

```math
(X^\top X+\lambda D)\hat{\beta}=X^\top r,
\qquad D=\mathrm{diag}(0,1,\ldots,1).
```

求解用確定性的有理數高斯消去法，不會先算出反矩陣。回傳前，解會代回正規方程，以**精確相等**檢查。超過精度預算時直接報錯，沒有改用浮點數的退路。這證明的是所選線性方程組的解，不是預測準確度。見 [`learning.exact.ridge`](src/quietcycle/learning/exact.py)。

候選特徵族：歷史、歷史加症狀、歷史加穿戴裝置，以及含交互作用的組合。預設懲罰係數為 1、10、100，並一律包含只用個人基線的候選。這是事先宣告的小搜尋空間，不是窮舉的模型搜尋，也不宣稱達到已發表的最先進水準。懲罰係數最多 81 位數，讓每個候選名稱都在 96 字元的識別碼上限內；更長時 `fit` 會拋出 `InputError("ridge_penalty_too_large")`，除非精確運算的預算錯誤先發生。

### 5. 用保留資料混合並選擇候選

在 **tuning 分區**上，候選的修正量 $g_i=x_i^\top\hat{\beta}$ 得到的權重為

```math
a=\mathrm{clip}\left(
\frac{\sum_i g_i(L_i-b_i)}{\sum_i g_i^2},0,1\right),
```

分母為零時 $a=0$。這是套用存活下限（預測不早於 $d$）**之前**的精確最小平方混合，不宣稱它是套用下限後目標的全域最佳解。計分用的是實際套上下限的連續預測：

```math
\widetilde{L}_i = \max\left(d,\;b_i+a g_i\right).
```

```math
\mathrm{MSE}_{\mathrm{tune}}
= \frac{1}{n}\sum_{i\in\mathrm{tune}}\left(L_i-\widetilde{L}_i\right)^2.
```

$n$ 是 tuning 案例數。選 tuning MSE 最小者；平手時依序偏好基線、較簡單的特徵族、較大的懲罰係數。不要在校準資料上重新擬合。輸出的天數為

```math
\widehat{L}_i
= \max\left(d,\;\left\lfloor b_i+a g_i+\frac{1}{2}\right\rfloor\right).
```

```math
\widehat{T}_i = A_i+\widehat{L}_i.
```

tuning 上最好的候選，在新的測試群組上仍可能較差。好的與差的合成例子都保留在[基準結果](evidence/learning-benchmark.json)裡。

### 6. 校準分開進行；絕不隱藏無界區間

對凍結後的預測器，校準分數為

```math
e_i = \left|L_i-\widehat{L}_i\right|,
\qquad
k = \left\lceil(n_{\mathrm{cal}}+1)(1-\alpha)\right\rceil.
```

```math
q_{\alpha} =
\begin{cases}
e_{(k)}, & k\leq n_{\mathrm{cal}},\\
+\infty, & k>n_{\mathrm{cal}}.
\end{cases}
```

$e_{(k)}$ 是第 $k$ 小的校準誤差， $1-\alpha$ 是名目涵蓋率。 $q_{\alpha}$ 有限時回傳

```math
\left[
A+\max\left(d,\widehat{L}-q_{\alpha}\right),\;
A+\widehat{L}+q_{\alpha}
\right].
```

否則回傳 `unbounded=true`，上下界與半徑為 null。實作回傳 80% 與 90% 的**名目**區間，絕不拿現有最大的殘差頂替應有的無限大點質量（infinity atom）。區間包含兩端的日期，寬度也把這兩天算進去。

split-conformal 的涵蓋率，要求在固定的預測器與資格規則下，校準分數與測試分數可交換。分區之間人不重複、每人只有一個校準或測試案例，可以避免一種明顯的相依錯誤，但不能證明可交換性。時間漂移、族群改變，以及和症狀有關的標籤缺失，都可能讓涵蓋率失效。`forward-personal` 明確**不保證涵蓋率**。沒有每個人 90% 的保證，對挑選出來的子群體也沒有保證。見 [conformal 理論](https://arxiv.org/abs/1604.04173)與[不可交換的情形](https://arxiv.org/abs/2202.13415)。

### 7. 解釋代表什麼

每一項回傳的貢獻是 $a\beta_jx_j$；把所有貢獻加上 $b_i$，就精確還原四捨五入與套下限之前的**原始**預測。這是算術上的歸因，不證明疲倦或心率會造成週期長度改變。

獨立的持續時間模型延伸，保留原本的首次通過方法：對有限的非吸收轉移矩陣 $Q$、初始分布 $\pi$ 與 $r=\mathbf{1}-Q\mathbf{1}$，

```math
P(T=k) = \pi Q^{k-1}r, \qquad k=1,2,\ldots.
```

它按持續時間展開的實作會保留剩餘的尾端質量。它不和這個 ridge 學習器一起擬合，也沒有附上訓練好的荷爾蒙參數。

## 用已授權的資料訓練

```python
from quietcycle.learning import FitRequest, evaluate, fit

# train_cases、tune_cases、calibration_cases 與 test_cases 必須由
# 彼此分開的得知時間快照建立；見 docs/TRAINING.md。
request = FitRequest(
    train=train_cases,
    tune=tune_cases,
    calibration=calibration_cases,
)
model = fit(request)
report = evaluate(model, test_cases)
```

這段程式假設案例由呼叫端提供；上面的合成範例則可以獨立執行。`build_cases()` 會把每個被拒絕或設限的請求分開列出。右設限的案例**不用於迴歸擬合**。排除它們可能讓族群產生偏差；請如實報告，不要把完整案例的準確度當成全體使用者的結果。

預設的 `new-subject` 模式檢查受試者不重複與時間先後：較早分區的所有結果，都必須在下一個分區的預測截止時間之前就已得知。同一個週期不能進入兩個分區。擬合好的模型檔，不能在它的資料可得邊界之前重播。這些時間戳記是呼叫端提供的資料得知界線，不證明模型當時真的已部署。宿主程式必須自行保存模型建立與發布的稽核紀錄。

為經過天數 $d=20$（週期第 21 天）建立的模型檔，不能用在 $d=1$、 $d=10$ 或 $d=25$。其他允許的時間點要各自訓練、驗證模型檔，也不要用內插推估它們之間的準確度。軟體的最低數量（訓練 8、tuning 4、校準 1）只是輸入的基本檢查，**不是足夠的臨床樣本數建議**。

## 資料與介面

```text
JSON / JSONL / CSV / rows / limited FHIR
 -> CycleDataset + Query
 -> causal snapshot + continuity checks + unit normalization
 -> fixed Landmark
 -> training: train -> tune -> frozen model -> calibration -> untouched test
 -> inference: FittedModel + Landmark -> LearnedPrediction

```

`quietcycle.learning` 匯出 `make_landmark`、`label_landmark`、`build_cases`、`fit`、`predict_landmark`、`MultiFactorPipeline`、`evaluate` 與有型別的契約。用現有的轉接器建立 `CycleDataset` 即可，不需要另一條平行的感測器管線。見[匯入](docs/IMPORTS.md)與[資料契約](docs/CONTRACT.md)。

```sh
quiet-cycle fit fit-request.json -o model.json
quiet-cycle forecast request.json --model model.json
quiet-cycle evaluate test-cases.json --model model.json
quiet-cycle schema fitted-model
```

學習規格、擬合請求與模型的版本是 `learning-1.0`；規格宣告了單位規則時則是 `learning-1.1`（見 [TRAINING.md](docs/TRAINING.md#declaring-a-unit-for-a-new-measurement)）。學習器的預測列出未使用的輸入時，版本是 `learning-1.1`（見 [TRAINING.md](docs/TRAINING.md#inputs-a-forecast-did-not-use)）。既有的事件與舊版預測契約仍是 2.0 版。wheel 附有 11 份 JSON Schema。HTTP 為選用功能：`create_app(model=fitted_model)` 會在既有的 `/v2/predict` 與 OpenAPI 3.1 之外，再加上 `/v3/forecast`。沒有訓練端點、HTML 或身分驗證。見 [HTTP 嵌入](docs/HTTP.md)；不要直接對網際網路開放。

## 可重現性、隱私與擴充

輸入、模型、規格與相依環境固定時，會產生相同的 canonical JSON（本專案自訂的格式）。不使用亂數產生器、不讀系統時鐘、不做浮點數擬合、不呼叫外部模型 API，也沒有遙測。`canonical_json` 不是 RFC 8785 JCS。稠密的精確代數運算有資源上限，不是能訓練百萬使用者的引擎。

模型 JSON 含有統計量與稽核雜湊，**不是匿名資料**。受試者雜湊可能被猜出，小群體的係數或校準誤差也可能洩漏資訊。請把模型、訓練報告與匯出的紀錄當成健康資料保護。本 repo 不含患者資料集，也沒有用真人資料擬合的模型檔。見 [SECURITY.md](SECURITY.md)。

`CyclePipeline(predictor=..., feature_builder=...)` 仍保留給 fork 與替代模型使用。輸出契約要誠實：只輸出區間的學習器，不能假裝提供校準過的機率質量函數。改公式時要改 model ID。見[擴充](docs/EXTENDING.md)。

## 驗證這個版本

```sh
python -m pip install -e ".[dev,api,reference]"
python -m pytest --fail-on-skip --cov=quietcycle --cov-report=term
python scripts/generate_contracts.py --check
python scripts/check_repository.py
python scripts/benchmark_learning.py
python scripts/run_mutations.py
python -m mypy src/quietcycle
python -m ruff check src tests examples scripts
python -m build
python scripts/check_artifacts.py
```

加上 `--fail-on-skip` 後，只要有任何 pytest 測試被略過，整次執行就算失敗，所以缺少參考工具（NumPy 或 Node.js）時不會以略過的形式過關。這些指令是發布檢查清單，不代表無法使用的工具也跑過了。[TEST_REPORT.md](docs/TEST_REPORT.md) 列出實際執行與未執行的檢查。Node 只用於相容性測試，本專案沒有前端。

[MIT 授權](LICENSE)。[貢獻指南](CONTRIBUTING.md) · [發布流程](docs/RELEASING.md) · [審查結果](docs/REVIEW.md) · [研究對照](docs/EVIDENCE_REVIEW.md)。
