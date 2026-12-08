# LAB 22 · Đo serving cho Trợ lý Vận hành LogiX-VN

**Lưu Đăng Tuấn · 2A202603454**

Đo ngày 08/12/2026 trên Windows 11 Pro x64, AMD Ryzen 7 PRO 4750U (8 nhân, 16 luồng), 15,23 GiB RAM hệ điều hành nhận được. Dùng llama.cpp b12977 (commit `1579b0254`), bản Windows x64 chạy CPU, Python 3.11.0 và Qwen3-0.6B.

Dự đoán, cách chọn quant và SLO đã được lưu trong commit `0ced3a4` trước khi đo. [Kế hoạch đo](PROTOCOL.md) · [Ngưỡng chất lượng](gate.json)

## Khuyến nghị

Dùng **llama-server b12977 + Qwen3-0.6B-Q8_0 + `-np 1`** cho thử nghiệm nội bộ với khối system và tool cố định ở đầu. Q8_0 qua cả hai cửa chất lượng và đúng 22/30 câu, bằng BF16. Một slot cho goodput cao nhất đã đo, **0,059 request/s** ở rate đến 0,154 request/s. Tại điểm đó TTFT p95 là 10,72 s và ITL p95 là 96 ms.

**Chưa đạt điều kiện triển khai theo SLO đã đặt.** Cả ba cấu hình đều trượt TTFT ngay tại rate thấp nhất 0,103 request/s. Vì vậy không xác nhận được knee trong dải đã đo.

| Hạng mục | Kết quả | Nguồn |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf, qua gate | [quant.json](../results/quant.json) |
| Số slot thử nghiệm nội bộ | 1 | [sweep.json](../results/sweep.json) |
| Knee dưới SLO (req/s) | Chưa quan sát được ở 1, 2 hoặc 4 slot | [sweep.json](../results/sweep.json) |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL p95 ≤ 100 ms | [Kế hoạch đo](PROTOCOL.md) |

## 1 · KV calculator

Với attention GQA của Qwen3, KV f16 dùng `2 × số lớp × số KV head × head_dim × 2 byte` cho mỗi token. Thừa số đầu là hai tensor K và V. Dùng số KV head từ config vì nhiều query head dùng chung K và V. Hàm từ chối config khai báo MLA, lớp hybrid hoặc sliding window đang bật, vì các trường hợp đó có cách cấp phát KV khác.

| Qwen3 | Lớp | KV head | Chiều mỗi head | B/token f16 | MiB ở 4.096 token | MiB ở 32.768 token |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B | 28 | 8 | 128 | 114688 | 448 | 3584 |
| 1.7B | 28 | 8 | 128 | 114688 | 448 | 3584 |
| 4B | 36 | 8 | 128 | 147456 | 576 | 4608 |
| 8B | 36 | 8 | 128 | 147456 | 576 | 4608 |
| 14B | 40 | 8 | 128 | 163840 | 640 | 5120 |

Dùng cùng model Qwen3-0.6B-Q4_K_M, chạy `-c 4096 -np 1 -v` và lấy dòng cấp phát thật sau bước thử fit. Cả hai lượt có đúng 4.096 ô KV.

| Kiểu K/V | Tính (MiB) | Server (MiB) | Sai lệch |
|---|---:|---:|---:|
| f16 | 448,00 | 448,00 | 0,00% |
| q8_0 với `-fa on` | 238,00 | 238,00 | 0,00% |

q8_0 lưu 32 giá trị 8 bit và một hệ số f16 trên mỗi block, tức 34/32 byte mỗi phần tử. Mỗi head có 128 phần tử, vừa đúng 4 block. Hai kết quả chỉ tính bộ đệm KV. Các trọng số và bộ đệm tính toán chiếm RAM riêng. [Số đo và cờ server](../results/kv.json)

## 2 · Thứ tự prompt

Trước khi đo, tôi dự đoán A sẽ có TTFT trung vị thấp hơn B ít nhất 10 lần và reuse 256 sẽ ít tác dụng với B. Tôi chạy cùng 20 câu theo cùng thứ tự cho ba cấu hình Q4_K_M, mỗi cấu hình dùng một server mới, một lượt làm nóng rồi mới ghi số. Dùng `-np 1 -c 8192`, sinh tối đa 8 token/lượt. A đặt system và tool cố định trước giờ và câu hỏi. B đặt giờ lên đầu.

| Biến thể | TTFT trung vị (ms) | `cache_n` trung vị | `prompt_n` trung vị |
|---|---:|---:|---:|
| A · reuse 0 | 1733 | 2990 | 42,5 |
| B · reuse 0 | 14633 | 14 | 3018,5 |
| B · reuse 256 | 14779 | 14 | 3018,5 |

A đạt TTFT trung vị ngắn hơn B khoảng **8,45 lần**. Tôi dự đoán đúng chiều nhưng đánh giá quá cao mức chênh lệch. Khi đặt giờ lên đầu, cache giảm từ 2.990 xuống 14 token và số token tính lại tăng từ 42,5 lên 3.018,5. Bật reuse 256 cho B giữ nguyên cả hai chỉ số token và TTFT trung vị vẫn gần 14,8 s. [Số đo từng lượt](../results/prompt_order.json)

Trong llama.cpp b12977, khi một đoạn chưa khớp, vòng tìm lại chỉ tiến vị trí trong cache và giữ nguyên vị trí trong prompt hiện tại. Một token giờ mới vì vậy có thể chặn việc tìm đoạn khớp phía sau. Với thí nghiệm phụ bỏ hẳn đoạn ghi chú ở đầu prompt, reuse 256 tận dụng 3.002 token cache, tính lại 1 token và có TTFT 258 ms. Khi tắt reuse, cùng thao tác chỉ tận dụng 3 token cache, tính lại 3.000 token và mất 14.485 ms. [Vòng tìm đoạn cache trong b12977](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/server/server-context.cpp#L4135-L4177)

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Cửa 1 yêu cầu mean KLD ≤ 0,05 và tỉ lệ trùng top-1 ≥ 90% so với logits BF16. Cửa 3 cho phép giảm tối đa 5 điểm phần trăm so với BF16, tương đương tối đa một câu trên 30. Ba bản dùng cùng 8 chunk × 512 token từ `data/logix/kld_text.txt` và cùng tập tác vụ tiếng Việt. Cửa 3 dùng greedy (`temperature=0`, `seed=0`), tối đa 32 token/câu, rồi so đáp án trích xuất với đáp án chấp nhận trong dữ liệu. Bench chạy pp512 và tg128, mỗi pha lặp 5 lần. Bảng báo trung bình ± độ lệch chuẩn từ llama-bench.

| Bản Qwen3-0.6B | GiB | pp512 (tok/s) | tg128 (tok/s) | Mean KLD | Top-1 trùng | PPL/baseline | Đúng /30 | Cửa 1 | Cửa 3 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| Q4_K_M | 0,369 | 183,5 ± 17,9 | 27,4 ± 2,1 | 0,059193 | 85,392% | 1,045577 | 17 | Trượt | Trượt | **Trượt** |
| Q8_0 | 0,596 | 135,1 ± 7,4 | 22,7 ± 0,5 | 0,001329 | 97,598% | 1,000778 | 22 | Qua | Qua | **Qua** |
| BF16 | 1,116 | 220,9 ± 12,8 | 13,6 ± 0,6 | ≈0 | 100% | 1,000001 | 22 | Qua | Qua | **Qua** |

Bench dùng 8 luồng CPU. So với BF16, Q8_0 tăng tốc decode 66,8% và giảm khoảng 46,6% dung lượng tệp. Q4_K_M còn decode nhanh hơn Q8_0 20,5%, song KLD và top-1 đều vượt ranh giới cửa 1. Mất 5 câu tương đương giảm 16,67 điểm phần trăm, nên Q4_K_M cũng trượt cửa 3. Q8_0 giữ nguyên tổng điểm 22/30 của BF16.

Prefill cho thứ tự khác decode. BF16 đạt 220,9 tok/s, nhanh hơn cả Q4_K_M và Q8_0 trong phép đo pp512 này. Kết quả phù hợp với giả thuyết rằng giảm lượng trọng số cần đọc giúp pha decode trên CPU, còn prefill theo batch phụ thuộc nhiều vào kernel tính toán cho từng định dạng. Tôi chưa đo bộ đếm phần cứng để kiểm tra giả thuyết này. [Kết quả năm lần lặp và điểm từng câu](../results/quant.json)

![Tốc độ decode, điểm tác vụ và mức trùng top-1](../results/quant.svg)

## 4 · Knee

Tôi phát request theo các mốc đến tính trước, độc lập với tiến độ trả lời. Cùng chuỗi khoảng đến Poisson dùng seed 22 và co giãn theo rate. Mỗi điểm có 20 request với cùng khối system/tool và đầu ra cố định 32 token nhờ `ignore_eos`. Server làm nóng đồng thời hai đợt, mỗi đợt một request cho mỗi slot. Context tổng là `4096 × -np`.

Knee là rate cao nhất trong dãy liên tiếp thỏa **TTFT p95 ≤ 2 s**, **ITL p95 ≤ 100 ms**, ổn định và không lỗi. Bộ đo xem một điểm là ổn định nếu xử lý được ít nhất 90% tốc độ đến sau khi cho phép một khoảng vét hàng theo E2E điển hình. ITL của từng request là trung bình khoảng cách giữa các lần stream nội dung, rồi mới lấy p95 trên các request. Goodput là số request đạt cả hai ngưỡng riêng lẻ chia cho thời gian đo, gồm cả phần chờ vét hàng. Một điểm có goodput dương vẫn có thể trượt SLO ở p95.

Dải rate lấy từ một request nóng ở một slot, có E2E 4,87 s. Lượt warm-up thứ hai ở cả 1, 2 và 4 slot đều báo `cache_n=2987` cho từng request. Bảng giữ lại toàn bộ 13 điểm đã đo. Script xét ít nhất bốn rate mỗi đường rồi dừng tăng tải khi TTFT p95 vượt 5 s hoặc có hai mức không ổn định liên tiếp.

| Slot | Rate đến (req/s) | TTFT p95 (s) | ITL p50 (ms) | ITL p95 (ms) | Hoàn thành (req/s) | Goodput (req/s) | Lỗi | Ổn định |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0,103 | 9,49 | 84 | 94 | 0,100 | 0,020 | 0 | Có |
| 1 | 0,154 | 10,72 | 78 | 96 | 0,149 | 0,059 | 0 | Có |
| 1 | 0,205 | 13,18 | 76 | 92 | 0,191 | 0,019 | 0 | Có |
| 1 | 0,257 | 19,16 | 78 | 90 | 0,199 | 0,020 | 0 | Có |
| 2 | 0,103 | 7,24 | 136 | 198 | 0,101 | 0,015 | 0 | Có |
| 2 | 0,154 | 7,95 | 140 | 214 | 0,149 | 0,015 | 0 | Có |
| 2 | 0,205 | 9,50 | 146 | 192 | 0,198 | 0,020 | 0 | Có |
| 2 | 0,257 | 9,63 | 140 | 208 | 0,242 | 0,012 | 0 | Có |
| 4 | 0,103 | 5,10 | 126 | 407 | 0,101 | 0,025 | 0 | Có |
| 4 | 0,154 | 3,36 | 134 | 320 | 0,150 | 0,030 | 0 | Có |
| 4 | 0,205 | 3,67 | 200 | 347 | 0,196 | 0,010 | 0 | Có |
| 4 | 0,257 | 2,34 | 218 | 329 | 0,240 | 0,000 | 0 | Có |
| 4 | 0,308 | 8,20 | 286 | 480 | 0,266 | 0,000 | 0 | Có |

Ở rate 0,257 request/s, tăng từ 1 lên 2 rồi 4 slot giảm TTFT p95 từ 19,16 xuống 9,63 rồi 2,34 s, nhưng ITL p95 tăng từ 90 lên 208 rồi 329 ms. Bốn slot hoàn thành 0,240 request/s, gần bằng 0,242 của hai slot, và goodput giảm về 0. Theo phép tính KV f16, bốn slot còn cần 1.792 MiB KV thay vì 448 MiB cho một slot.

Dự đoán hai slot có knee cao nhất không được xác nhận. Ở rate nhẹ nhất, khoảng đến ngắn nhất của chuỗi đã chọn là 0,158 s trong khi một request ấm mất 4,87 s từ đầu đến cuối ở một slot. Các cụm request đến gần nhau giải thích vì sao TTFT p95 có thể cao dù lưu lượng trung bình thấp. Đường bốn slot giảm từ 5,10 s xuống 2,34 s giữa 0,103 và 0,257 request/s rồi tăng lại. Các điểm ngắn có thể phản ánh cách batch và thời điểm đụng hàng trong từng cụm. [Kết quả từng request](../results/sweep.json)

![TTFT p95 theo tải đến và số slot](../results/sweep.svg)

## Giới hạn

- Kết quả áp dụng cho Qwen3-0.6B chạy CPU với prefix đã làm nóng. 8B, prefix riêng từng request hoặc nhiều token đầu ra hơn cần đo lại.
- Với 20 request/mức, p95 là giá trị thứ 19 sau khi sắp xếp và nhạy với vài lượt chậm. Dùng một seed cho mọi mức giúp so sánh cùng nhịp đến. Knee được xác định trên lưới rate đã chạy.
- Không khóa xung hay nhiệt độ CPU. Độ lệch chuẩn là biến thiên trong cùng phiên đo. Thay đổi tải nền và trạng thái nguồn điện có thể làm số đo khác.
- KLD dùng văn bản tổng hợp ngắn và cửa 3 chỉ có 30 câu kiểm bằng bộ trích đáp án. Qua gate theo bài lab vẫn cần kiểm thêm cửa 2 ở context dài và chất lượng tuyệt đối trước khi dùng thực tế.

## Tái lập

Tải và giải nén bản Windows x64 CPU. Đặt `LLAMA_BIN_DIR` trỏ đến thư mục chứa `llama-server.exe`. Chạy các lệnh sau bằng PowerShell ở gốc repo, nối tiếp để tránh tranh tài nguyên. [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)

```powershell
$env:PYTHONUTF8 = '1'
python tools/get_models.py --tier smoke
$bf = 'models/Qwen3-0.6B-BF16.gguf'
$q4 = 'models/Qwen3-0.6B-Q4_K_M.gguf'
$q8 = 'models/Qwen3-0.6B-Q8_0.gguf'
& (Join-Path $env:LLAMA_BIN_DIR 'llama-quantize.exe') $bf $q4 Q4_K_M 8
& (Join-Path $env:LLAMA_BIN_DIR 'llama-quantize.exe') $bf $q8 Q8_0 8
python steps/1_kv.py --model $q4 --config data/configs/Qwen3-0.6B.json --cache-types f16 q8_0
python steps/3_quant.py --models $q4 $q8 $bf --base-model $bf --ctx 512 --chunks 8 --repeats 5
python steps/4_sweep.py --model $q8 --np 1 2 4 --slo-ttft 2 --slo-itl 0.1 --n 20 --n-predict 32 --seed 22
python steps/2_prompt_order.py --model $q4 --turns 20 --variants A:0 B:0 B:256 --trim-demo
python verify.py
python -m pytest -q
```

GGUF gốc lấy từ Unsloth và đã được kiểm SHA-256 theo `tools/get_models.py`. File điểm tiếng Việt từng câu, mẫu tốc độ từng lượt, thống kê từng request và các cờ server nằm trong [results/](../results/).
