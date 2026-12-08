# LAB 22 · Kế hoạch đo trước khi chạy

Lưu Đăng Tuấn · 2A202603454 · 08/12/2026

- Dùng llama.cpp b12977 bản Windows x64 CPU và Qwen3-0.6B. Bản 0.6B cho phép tự tạo logits BF16 và đo đủ ba định dạng trên laptop. Chạy các phép đo nối tiếp để tránh tranh CPU và băng thông RAM.
- Task 1. Đối chiếu KV f16 với llama-server ở `-c 4096 -np 1`. Đo thêm q8_0 nếu server hỗ trợ.
- Task 2. Dự đoán A tận dụng được gần hết prefix và có TTFT trung vị thấp hơn B ít nhất 10 lần. B với `--cache-reuse 256` vẫn gần B với reuse 0 vì token giờ mới làm ngắt khớp đầu vào. Đo ba cấu hình trên Q4_K_M với 20 lượt/cấu hình, một lượt làm nóng và `-np 1`.
- Task 3. Dùng ngưỡng đã ghi trong `gate.json`. KLD dùng logits BF16 trên 8 chunk, mỗi chunk 512 token. Điểm tiếng Việt trên 30 câu lấy BF16 làm đối chứng. Đo pp512 và tg128 mỗi bản 5 lần. Dự đoán Q4_K_M giải mã nhanh nhất nhờ tải ít byte trọng số hơn.
- Task 4. Đo bản quant qua gate có tg128 cao nhất với `-np 1 2 4` và context 4096 mỗi slot. Nếu chỉ BF16 qua gate, đo BF16. Đăng ký SLO **TTFT p95 ≤ 2 s và ITL p95 ≤ 100 ms**, trong đó ITL của mỗi request là trung bình khoảng cách giữa các token đầu ra. Knee là rate cao nhất trong chuỗi tăng dần còn đạt cả hai SLO, có 0 lỗi và ổn định theo tiêu chí của bộ đo. Dùng ít nhất 4 mức rate cho mỗi cấu hình, cùng chuỗi khoảng đến Poisson được co giãn theo rate, seed 22, 20 request/mức, prefix dùng chung, 32 token đầu ra cố định. Chọn dải rate từ một request nóng ở một slot. Dự đoán hai slot đạt knee cao nhất, vì có cơ hội xử lý song song trong khi bốn slot có thể làm ITL vượt SLO.
