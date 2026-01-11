# ==============================================================================
#    Beverage Inventory Classification System From Video
#    ระบบจำแนกและนับจำนวนลังเครื่องดื่มจากวิดีโอ โดยใช้ YOLO Object Detection
# ==============================================================================

from ultralytics import YOLO
import cv2
from collections import defaultdict
import time

# --- 1. MODEL AND INPUT/OUTPUT SETUP ---
model = YOLO('train/weights/best.pt')  # โหลด trained model
input_video = 'Beverage Video 5.mp4'
output_video = 'output_with_box_and_counts_filtered.mp4'

# Classes ที่ train ไว้ 4 ประเภท
CLASSES = ['Blend285', 'Payanak', 'Ruengkaw', 'chang']

# จำนวนกล่องที่คาดไว้ต่อพาเลทแต่ละยี่ห้อ
FIXED_PALLET = {
    'Blend285': 12,
    'Payanak': 21,
    'chang': 14
}

# --- SPEED MEASUREMENT SETUP ---
# เปลี่ยนเป็นสัดส่วนคือ: ใช้ Normalized X (0.0-1.0) สำหรับการวัดความเร็ว
SPEED_START_X_NORM = 0.80  # Normalized X สำหรับเส้นเริ่มต้น (ขวา, 80% ของความกว้างภาพ)
SPEED_END_X_NORM = 0.20    # Normalized X สำหรับเส้นสิ้นสุด (ซ้าย, 20% ของความกว้างภาพ)
SPEED_LINE_COLOR = (255, 0, 255)  # สี Magenta
SPEED_TEXT_COLOR = (0, 255, 0)    # สีเขียว

# Tracking สำหรับการคำนวณความเร็ว (track_id: start_time_s)
pallet_start_time = {}
# Tracking สำหรับผลลัพธ์ความเร็ว (track_id: time_taken_s)
pallet_speeds = {}

# --- GLOBAL TRACKING DATA ---
# unique_pallet_ids: เก็บ ID ของพาเลทที่ไม่ซ้ำกันที่เห็นตลอดจนใบ้ [class_name: set(track_id)]
unique_pallet_ids = defaultdict(set)
# total_estimated_cases: เก็บจำนวนกล่องสะสมทั้งหมดจากพาเลทจากจากพาเลททั้งที่นับไป
total_estimated_cases = defaultdict(int)
# processed_track_ids: เพื่อตั้งค่าเฉพาะ ID ใหม่ถูกนับรวม Cases เข้าไปในผลรวมสะสมเพียงแค่ครั้ง
processed_track_ids = set()


# --- 2. RUENGKAW COUNT LOGIC (Based on BBox size and position) ---
# **ฟังก์ชันพิเศษ Area (พื้นที่) และ Y_center เป็นหลัก**
def ruengkaw_count(w_norm, h_norm, y_center_norm):
    """
    ฟังก์ชันสำหรับประมาณจำนวนกล่องของ Ruengkaw ตามพื้นที่ (พื้นที่) และความลึกจากมุมกล้อง
    
    Arguments:
        w_norm (float): ความกว้างของ Bounding Box (Normalized 0.0-1.0)
        h_norm (float): ความสูงของ Bounding Box (Normalized 0.0-1.0)
        y_center_norm (float): ตำแหน่ง Y ตรงกลางของ Bounding Box (Normalized 0.0-1.0)
    
    Returns:
        int: จำนวนกล่อง (Cases) ที่ประมาณได้ (0, 1, 6, 10, 15, 21)
    """
    area_norm = w_norm * h_norm

    # 1. Logic สำหรับพาเลทอยู่ลึก/ไกล (Y_center < 0.50)
    #    ตามข้อมูล: พาเลทที่อยู่ลึก (ไกล) = 21 กล่องสั้นสุด
    if y_center_norm < 0.50:
        # ใช้ H_norm เป็นตัวกรองเพื่อหลีกเลี่ยง False Positive ขนาดเล็กมาก
        if h_norm > 0.05:
            # Area 0.081 -> 21 กล่อง (อ้างอิงจากข้อมูลล่าสุด)
            return 21
        else:
            return 0

    # 2. Logic สำหรับพาเลทที่อยู่ใกล้/ใกล้ (Y_center >= 0.50)
    #    ใช้ Area (พื้นที่) เป็นเกณฑ์หลักสั้น
    else:
        if area_norm > 0.50:  # บกเขาสำหรับกรณีโดนนับรวมและ Area ใหญ่มาก
            return 15  # 15 กล่อง (สมมุติอคลุมประมาณ 6 กล่องข้าง)
        elif area_norm > 0.10:
            return 1  # 1 กล่อง (Area ใหญ่แต่อยู่อยู่ใกล้กล้องมากลุ่มล่าง)
        elif area_norm > 0.05:
            # ค่าประมาณจากความคิดเห็น 1 กล่องต่อ 6 กล่อง
            return 21  # 21 กล่อง (ค่าประมาณสำหรับพาเลทนั่นไกล้หลัก Area ไม่ใหญ่มาก 0.10)
        elif area_norm > 0.05:  # 5 > 0.05 (เพื่อเติม 6 กล่อง Area 0.057)
            return 6  # 6 กล่อง
        elif area_norm > 0.01:
            return 10  # 10 กล่อง (ค่าประมาณ)
        elif area_norm > 0.007:  # 5 > 0.007 (เพื่อรับ 10 กล่อง Area 0.0077)
            return 10  # 10 กล่อง
        elif area_norm > 0.004:
            return 6  # 6 กล่อง (ค่าประมาณ)
        else:
            return 0  # กล่องเล็กมากไม่นับไม่นำมาแสดง


# --- 3. VIDEO PROCESSING SETUP ---
cap = cv2.VideoCapture(input_video)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
writer = cv2.VideoWriter(output_video, fourcc, fps, (w, h))

frame_idx = 0

# --- 4. MAIN PROCESSING LOOP ---
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # pallet_lists จะเก็บจำนวน Cases ที่ตรวจพบในเฟรมนี้ (ใช้สำหรับแสดงผล Cases ของเฟรมนั้นๆ)
    pallet_lists = defaultdict(list)
    current_time_s = frame_idx / fps  # คำนวณเวลาจริงเป็นวินาที

    # ใช้ model.track() เรียกใช้วิธี ID การติดตาม (Tracker ID)
    results = model.track(
        source=frame,
        conf=0.88,
        imgsz=640,
        stream=False,
        verbose=False,
        persist=True,
        tracker="bytetrack.yaml"
    )

    # สำเนาเฟรมสำหรับวาดเส้นในฟังก์ชัน
    im_with_box = frame.copy()

    # วาด Speed Reference Lines (เส้น Start Line และ End Line)
    x_start_pixel = int(SPEED_START_X_NORM * w)  # ใช้ w สำหรับเส้นเริ่มต้น X
    x_end_pixel = int(SPEED_END_X_NORM * w)      # ใช้ w สำหรับเส้นสิ้นสุด X

    # Line 1 (Start - ขวา, X=0.80)
    # วาดเส้นแนวตั้งจาก (x, 0) ถึง (x, h)
    cv2.line(im_with_box, (x_start_pixel, 0), (x_start_pixel, h), SPEED_LINE_COLOR, 2)
    cv2.putText(im_with_box, "SPEED START LINE (X=0.80)", (x_start_pixel - 300, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, SPEED_LINE_COLOR, 2, cv2.LINE_AA)

    # Line 2 (End - ซ้าย, X=0.20)
    # วาดเส้นแนวตั้งจาก (x, 0) ถึง (x, h)
    cv2.line(im_with_box, (x_end_pixel, 0), (x_end_pixel, h), SPEED_LINE_COLOR, 2)
    cv2.putText(im_with_box, "SPEED END LINE (X=0.20)", x_end_pixel + 10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, SPEED_LINE_COLOR, 2, cv2.LINE_AA)

    for result in results:
        # result.plot() วาด Bounding Box และแสดง Track ID
        im_with_box = result.plot(img=im_with_box)

        # ตรวจสอบว่าผลการตรวจจับแสดง Track ID หรือไม่
        if result.boxes.id is not None:
            track_ids = result.boxes.id.cpu().numpy()

            # วนลูปผ่านแต่ละการตรวจจับ (Class (ดาวเข้าง) และตำแหน่ง Normalized)
            for cls, xywhn, track_id in zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist(), track_ids):
                class_name = CLASSES[int(cls)]
                x_center, y_center, w_norm, h_norm = xywhn  # ค่าดิบ Normalized

                # --- SPEED CALCULATION LOGIC ---
                # Check 1: Crosses Start Line (เมื่อกล่องข้ามเส้นเริ่มต้น, X center ผ่าน)
                # เมื่อ X center ลดลงผ่านการเริ่มนับ (X=0.80) ให้บันทึก
                if x_center <= SPEED_START_X_NORM and track_id not in pallet_start_time:
                    pallet_start_time[track_id] = current_time_s

                # Check 2: Crosses End Line (เมื่อกล่องข้ามเส้นสิ้นสุด, X=0.20) ให้คำนวณเวลา
                # เมื่อ X center ลดลงผ่านการสิ้นสุด (X=0.20) ให้คำนวณความเร็ว
                if x_center <= SPEED_END_X_NORM and track_id in pallet_start_time and track_id not in pallet_speeds:
                    start_time = pallet_start_time[track_id]
                    time_taken = current_time_s - start_time
                    pallet_speeds[track_id] = time_taken

                # --- A. Case Counting Logic (Determines 'n' for this pallet) ---
                if class_name == 'Ruengkaw':
                    # คำนวณ N_norm, H_norm, Y_center_norm เข้าไป
                    n = ruengkaw_count(w_norm, h_norm, y_center_norm)
                else:
                    n = FIXED_PALLET.get(class_name, 0)

                # 1. เพิ่ม track_id เข้าไปใน set() ของ class นั้น เพื่อติดตามพาเลททั้งหมดที่เห็น
                unique_pallet_ids[class_name].add(track_id)

                # 2. อัพเดต ID ที่ไม่ซ้ำถูกนับรวม Cases เข้าไปในผลรวมสะสม และจำนวนกล่อง > 0:
                if track_id not in processed_track_ids and n > 0:
                    # อัปเดต Cases รวมให้กับวิธีการรวมผลรวมสะสม
                    total_estimated_cases[class_name] += n
                    # ทำเครื่องหมายรายการ ID นี้แล้ว เพื่อไม่ให้ถูกนับไปในเฟรมหลังต่อไป
                    processed_track_ids.add(track_id)

                # --- C. Per-Frame Case Counting (for display) ---
                # สำนี้จะแสดงจำนวนกล่อง (Cases) ที่ตรวจพบในปัจจุบัน ตามที่ตัดผลต่อเฟรม
                if n > 0:
                    pallet_lists[class_name].append(n)

    # --- Display Text (Updated Layout and Size) ---
    # >> BOTTOM LEFT DISPLAY (ตัวอักษรใหญ่ - และแสดงผลรวมสะสมเพิ่ม) <<
    main_font_scale = 2.0  # ปรับเพิ่มเป็น 2.0
    main_thickness = 4     # ปรับเพิ่มความหนาเส้นตัวอักษร
    main_line_height = 100 # ปรับระยะห่างบรรทัดใหม่ลดลง

    # ตำแหน่งเริ่มต้น (ซ้ายล่าง) - ขยับขึ้นมาเพื่อให้ตรวจรวมถึงมุมล่าง
    y_start_bottom = h - 400

    # 1. แสดงหัวข้อผลรวมจำนวนกล่องสะสม
    cv2.putText(
        im_with_box, "--- TOTAL CASES (ACCUMULATED) ---", (40, y_start_bottom),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2, cv2.LINE_AA
    )
    # ปรับตำแหน่งเริ่มต้นของข้อมูลให้เริ่มจากบรรทัดถัดไป
    y_position = y_start_bottom + main_line_height

    for i, (k, total_cases) in enumerate(total_estimated_cases.items()):
        text = f'{k} Cases: {total_cases}'
        cv2.putText(
            im_with_box, text, (40, y_position + main_line_height * i),
            main_font_scale, (0, 255, 255), main_thickness, lineType=cv2.LINE_AA
        )

    # >> TOP LEFT DISPLAY (ตัวอักษรกลาง - และแสดงข้อมูลเฟรม) <<
    # 3. แสดงหมายเลขเฟรม
    cv2.putText(
        im_with_box, f"Frame: {frame_idx}", (40, 80),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA
    )

    # 4. แสดงจำนวนพาเลทสะกรนด์ไว้เฉพาะ (Unique Pallet Count)
    y_start_unique = 120  # หมุนเลื่อนลงมาจากเฟรมตัวแสดงสิ้น
    cv2.putText(
        im_with_box, "--- UNIQUE PALLET COUNT ---", (40, y_start_unique),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA
    )

    y_position_unique = y_start_unique + 30

    for i, (k, id_set) in enumerate(unique_pallet_ids.items()):
        count = len(id_set)
        text = f'{k}: {count} Pallets'
        cv2.putText(
            im_with_box, text, (40, y_position_unique + 30 * i),
            0.7, (0, 255, 255), 2, lineType=cv2.LINE_AA
        )

    # 5. แสดงจำนวนกลอมตะตรวจพบในเฟรมปัจจุบัน (CURRENT FRAME CASES)
    y_start_cases_frame = y_position_unique + 30 * (len(unique_pallet_ids) + 1)
    cv2.putText(
        im_with_box, "--- CURRENT FRAME CASES ---", (40, y_start_cases_frame),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA
    )

    for i, (k, vlist) in enumerate(pallet_lists.items()):
        text = f'Cases ({k}): {sum(vlist)}'
        y_position_cases_frame = y_start_cases_frame + 30 * (i + 1)
        cv2.putText(
            im_with_box, text, (40, y_position_cases_frame),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA
        )

    # >> TOP RIGHT DISPLAY (แสดงความเร็ว - ปรับขนาดตัวอักษร) <<
    y_start_speed = 80
    x_start_speed = w - 450
    speed_font_scale = 1.5
    speed_thickness = 4

    cv2.putText(
        im_with_box, "--- TIME TAKEN (SPEED) ---", (x_start_speed, y_start_speed),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, SPEED_LINE_COLOR, 2, cv2.LINE_AA
    )

    y_position_speed = y_start_speed + 50  # เริ่มแสดงผลจากบรรทัด

    for i, (track_id, time_taken) in enumerate(pallet_speeds.items()):
        text = f'Pallet ID {track_id}: {time_taken:.2f} s'

        # เน้นสีแดงสำหรับพาเลทที่เคลื่อนที่ช้าเกินไป (ใช้เกณฑ์มากกว่า 1.0 วินาที)
        display_color = (0, 0, 255) if time_taken < 1.0 else SPEED_TEXT_COLOR

        cv2.putText(
            im_with_box, text, (x_start_speed, y_position_speed + 60 * i),
            speed_font_scale, display_color, speed_thickness, lineType=cv2.LINE_AA
        )

    writer.write(im_with_box)
    cv2.imshow('Filtered Pallet Detection', im_with_box)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_idx += 1

# --- 5. Cleanup ---
cap.release()
writer.release()
cv2.destroyAllWindows()

print("\n" + "=" * 60)
print("PROCESSING COMPLETE")
print("=" * 60)
print(f"Output video saved: {output_video}")
print(f"Total frames processed: {frame_idx}")
print("\nFinal Results:")
for class_name, total in total_estimated_cases.items():
    print(f"  {class_name}: {total} cases")
print("=" * 60)
