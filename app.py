import cv2
import sys
from ultralytics import YOLO

# --- 1. 전역 변수 설정 ---
target_ids = set() 
is_paused = True   
boxes_info = []    
last_boxes_info = [] # 프레임 건너뛰기용 이전 좌표 저장

# --- 2. 마우스 클릭 이벤트 함수 ---
def select_target(event, x, y, flags, param):
    global target_ids, boxes_info
    if event == cv2.EVENT_LBUTTONDOWN:
        for box, t_id in boxes_info:
            x1, y1, x2, y2 = box
            if x1 <= x <= x2 and y1 <= y <= y2:
                if t_id in target_ids:
                    target_ids.remove(t_id)
                    print(f"❌ 타겟 ID [{t_id}] 선택 해제! (현재 타겟: {target_ids})")
                else:
                    target_ids.add(t_id)
                    print(f"🎯 타겟 ID [{t_id}] 추가 완료! (현재 타겟: {target_ids})")
                break

# --- 3. 메인 실행 블록 ---
def main():
    global is_paused, boxes_info, target_ids, last_boxes_info

    print("⏳ AI 모델을 불러오는 중입니다...")
    model = YOLO('yolov8n.pt') 

    # 🔴 [중요] 실제 영상 파일 이름으로 수정하세요.
    video_path = "cctv_sample.avi" 
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"\n❌ 에러: '{video_path}' 파일을 찾을 수 없거나 열 수 없습니다!")
        sys.exit() 

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 🌟 [추가] 초당 2프레임 연산을 위한 주기 계산 (예: 30fps 영상이면 15프레임마다 1번 실행)
    process_every_n_frames = max(1, fps // 5)

    fourcc = cv2.VideoWriter_fourcc(*'XVID') 
    output_path = 'result_final_fast.avi'  
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    cv2.namedWindow("Video")
    cv2.setMouseCallback("Video", select_target)

    print("\n✅ 영상 로드 성공!")
    print(f"⚡ [속도 최적화] 초당 2프레임(약 {process_every_n_frames}프레임당 1번) 연산이 적용되었습니다.")
    print("⏸️ 영상이 멈춰있습니다. 대상을 마우스로 클릭하세요. (상위 25%만 모자이크)")
    print("💡 조작법: [클릭] 대상 추가/해제 | [스페이스바] 재생/일시정지 | [q] 종료\n")

    current_frame = None
    frame_count = 0

    while True:
        if not is_paused:
            success, frame = cap.read()
            if not success:
                print("🎬 영상 재생이 끝났습니다. 파일 저장을 완료합니다.")
                break
            current_frame = frame.copy()
            frame_count += 1
        else:
            if current_frame is None: 
                success, current_frame = cap.read()
                if not success: break
            frame = current_frame.copy()

        # 🌟 AI 탐지 실행 (일시정지 상태이거나, 계산된 주기마다 실행)
        if is_paused or frame_count % process_every_n_frames == 0:
            results = model.track(frame, persist=True, classes=[0], verbose=False)
            boxes_info = [] 
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                ids = results[0].boxes.id.cpu().numpy().astype(int)
                
                for box, track_id in zip(boxes, ids):
                    boxes_info.append((box, track_id)) 
            
            last_boxes_info = boxes_info 
        else:
            # 연산을 건너뛰는 프레임은 이전 프레임의 좌표를 그대로 가져옴
            boxes_info = last_boxes_info

        # 🌟 모니터 출력용 복사본 생성 (글자는 여기에만 그림)
        display_frame = frame.copy()
        
        for box, track_id in boxes_info:
            x1, y1, x2, y2 = box
            
            if track_id in target_ids:
                # 🌟 바운딩 박스에서 상위 25% 영역 계산
                w = x2 - x1
                h = y2 - y1
                
                # 좌우 여백을 약간 남기고, 위에서부터 25%까지만 지정
                fx1 = x1 + int(w * 0.15)
                fx2 = x2 - int(w * 0.15)
                fy1 = max(0, y1 - int(h * 0.02)) # 정수리가 잘리지 않게 약간의 여유
                fy2 = y1 + int(h * 0.25)
                
                # 화면 테두리 밖으로 좌표가 넘어가지 않도록 보정
                fx1, fy1 = max(0, fx1), max(0, fy1)
                fx2, fy2 = min(width, fx2), min(height, fy2)
                
                # 유효한 영역일 경우에만 모자이크 적용
                if fx2 > fx1 and fy2 > fy1:
                    face_roi = frame[fy1:fy2, fx1:fx2]
                    blurred_face = cv2.GaussianBlur(face_roi, (51, 51), 0)
                    
                    # 모자이크는 원본(저장용)과 출력용(모니터용) 모두에 덮어쓰기
                    frame[fy1:fy2, fx1:fx2] = blurred_face
                    display_frame[fy1:fy2, fx1:fx2] = blurred_face
                
                # 🌟 타겟 표시 글자는 출력용 복사본(display_frame)에만 추가
                cv2.putText(display_frame, "Target", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                # 🌟 일반 ID 글자도 출력용 복사본에만 추가
                cv2.putText(display_frame, f"ID: {track_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # 모니터 화면에는 글자가 포함된 버전을 출력
        cv2.imshow("Video", display_frame)
        
        # 파일 저장 시에는 글자가 없는 원본 프레임(모자이크만 된 상태)을 기록
        if not is_paused:
            out.write(frame)
        
        key = cv2.waitKey(1 if not is_paused else 30) & 0xFF
        
        if key == ord('q'): 
            break
        elif key == ord(' '): 
            is_paused = not is_paused
            if is_paused:
                print(f"⏸️ 일시정지됨. (현재 타겟: {target_ids})")
            else:
                print("▶️ 재생 및 저장 중...")

    cap.release()
    out.release() 
    cv2.destroyAllWindows()
    print(f"\n✅ 처리가 완료되었습니다. '{output_path}' 파일을 확인해 주세요.")

if __name__ == "__main__":
    main()
