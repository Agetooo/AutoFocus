# AutoFocus

AF Studio là ứng dụng desktop để xem video từ camera AM68A, chỉnh vùng ROI và thử lấy nét một lần. Dự án gồm giao diện Python trên PC và AF Core C++17 với Runtime mô phỏng.

## Mở AF Studio

Cần Python 3 có Tkinter. Pillow và FFmpeg phục vụ xem ảnh và video. OpenCV phục vụ đo nét và hiệu chuẩn zoom.

```powershell
python -m pip install pillow imageio-ffmpeg opencv-python
python af-studio/studio.py --gui
```

- **Add ROI** và **Remove ROI** chỉnh số vùng từ 1 đến 8. Kéo từng tay nắm để chỉnh hình. Muốn xóa một vùng cụ thể, bấm một đỉnh của vùng đó trước.
- Cuộn chuột để zoom số quanh con trỏ. Giữ nút chuột giữa và kéo để dịch ảnh. Bấm mức zoom cạnh **View zoom** để về 1×. Thao tác xem ảnh không kích hoạt lấy nét.
- **F11** mở toàn màn hình, **Esc** thoát, **R** ẩn/hiện ROI và **G** ẩn/hiện lưới.
- **Tools → Export profile** lưu file nhị phân AFCF và file `.debug.json` có tọa độ ROI. Dùng `--profile` để mở lại file JSON.

```powershell
python af-studio/studio.py --profile demo.debug.json --gui
```

## Kết nối camera thật

Trong Studio, chọn **Connect SSH** và nhập IP camera, tài khoản SSH, cổng và thông tin luồng RTP H.264 đang phát. PC cần OpenSSH và quyền đăng nhập bằng khóa. Xác minh host key của camera khi thiết lập SSH lần đầu.

Để tạo profile mẫu từ code, chạy `python af-studio/studio.py --export demo.afcfg`. Trước khi dùng với camera, chỉnh kích thước RAWFE, lưới paxel và ROI trong `demo.debug.json` cho đúng pipeline. Dùng `rtp_width` và `rtp_height` trong mục `preview` nếu cần đặt riêng kích thước video. Repo giữ mã nguồn, còn file cấu hình camera lưu trên máy vận hành.

**Zoom − / Zoom +** điều khiển zoom thật qua LensConnect. **Tools → Export to camera** chỉ gửi file AFCF. **Export + Focus** gửi cấu hình rồi chạy lấy nét theo ROI bằng video live trên PC. **Track zoom position** dùng bảng hiệu chuẩn zoom. Khi chưa có bảng đã lưu, lần bật đầu tiên thử di chuyển lens để đo các mốc rồi đưa zoom về vị trí tham chiếu.

## Build và test Runtime

Cần CMake 3.16 trở lên và trình biên dịch C++17.

```powershell
cmake -S . -B build
cmake --build build --config Release
python af-studio/studio.py --export demo.afcfg
./build/Release/af_runtime.exe --simulate demo.afcfg trace.csv
python tests/test_af_demo.py ./build/Release/af_runtime.exe
python tests/test_zoom_roi.py
```

Lệnh trên dùng đường dẫn executable của generator Visual Studio. Với Ninja hoặc Unix Makefiles, executable thường nằm trực tiếp trong thư mục `build`. Mở `trace.csv` bằng **Tools → Open FV trace** để xem điểm nét theo vị trí lens.

AF Core xử lý điểm nét và tìm vị trí focus. `af_runtime --simulate` dùng dữ liệu và lens mô phỏng. Đường AF thật đang dùng video live và LensConnect qua SSH. Tích hợp AF Statistics từ H3A trên board vẫn cần xác nhận.
