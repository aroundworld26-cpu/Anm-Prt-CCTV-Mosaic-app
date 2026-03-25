import cv2
import sys
from ultralytics import YOLO

# --- 1. 전역 변수 설정 (여러 명을 저장하기 위해 set 자료형 사용) ---
target_ids = set() # 여러 개의 ID를 담을 바구니
is_paused = True   # 처음 시작 시 정지 상태로 대상을 선택하도록 함
boxes_info = []    # 현재 화면의 사람 위치와 ID 저장용

# --- 2. 마우스 클릭 이벤트 함수 (다중 선택 및 취소 기능) ---
def select_target(event, x, y, flags, param):
    global target_ids
    if event == cv2.EVENT_LBUTTONDOWN:
        for box, t_id in boxes_info:
            x1, y1, x2, y2 = box
            # 클릭한 좌표가 바운딩 박스 안에 있는지 확인
            if x1 <= x <= x2 and y1 <= y <= y2:
                # 이미 선택된 사람이면 모자이크 해제 (토글)
                if t_id in target_ids:
                    target_ids.remove(t_id)
                    print(f"❌ 타겟 ID [{t_id}] 선택 해제! (현재 타겟: {target_ids})")
                # 선택되지 않은 사람이면 모자이크 대상에 추가
                else:
                    target_ids.add(t_id)
                    print(f"🎯 타겟 ID [{t_id}] 추가 완료! (현재 타겟: {target_ids})")
                break

# --- 3. 메인 실행 블록 ---
def main():
    global is_paused, boxes_info, target_ids

    # 모델 로드 (최초 실행 시 다운로드로 인해 몇 초 걸릴 수 있습니다)
    print("⏳ AI 모델을 불러오는 중입니다...")
    model = YOLO('yolov8n.pt') 

    # 🔴 [중요] 여기에 실제 가지고 계신 .avi 파일 이름을 정확히 적어주세요.
    video_path = "cctv_sample.avi" 
    
    cap = cv2.VideoCapture(video_path)

    # 🚨 파일 인식 에러 방지 로직
    if not cap.isOpened():
        print(f"\n❌ 에러: '{video_path}' 파일을 찾을 수 없거나 열 수 없습니다!")
        print("파이썬 파일(.py)과 동영상 파일(.avi)이 같은 폴더에 있는지, 이름이 정확한지 확인해 주세요.")
        sys.exit() # 프로그램 강제 종료

    # 영상 저장을 위한 설정 (.avi 및 XVID 코덱 사용)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'XVID') 
    output_path = 'result_mosaic_multi.avi'  
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 윈도우 창 생성 및 마우스 이벤트 연결
    cv2.namedWindow("Video")
    cv2.setMouseCallback("Video", select_target)

    print("\n✅ 영상 로드 성공!")
    print("⏸️ 영상이 멈춰있습니다. 모자이크할 대상을 마우스로 클릭하고 [스페이스바]를 눌러 재생하세요.")
    print("💡 조작법: [클릭] 대상 추가/해제 | [스페이스바] 재생/일시정지 | [q] 프로그램 종료\n")

    current_frame = None

    while True:
        # 재생 상태일 때만 프레임을 읽어옴
        if not is_paused:
            success, frame = cap.read()
            if not success:
                print("🎬 영상 재생이 끝났습니다. 파일 저장을 완료합니다.")
                break
            current_frame = frame.copy()
        else:
            # 일시정지 상태에서는 프레임을 새로 읽지 않고 멈춰있음
            if current_frame is None: 
                success, current_frame = cap.read()
                if not success: break
            frame = current_frame.copy()

        # 객체 탐지 및 추적 적용
        results = model.track(frame, persist=True, classes=[0], verbose=False)
        boxes_info = [] # 매 프레임마다 클릭 판별용 정보 초기화
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for box, track_id in zip(boxes, ids):
                boxes_info.append((box, track_id)) 
                x1, y1, x2, y2 = box
                
                # 모자이크 처리 (클릭한 대상들만)
                if track_id in target_ids:
                    roi = frame[y1:y2, x1:x2]
                    # 가우시안 블러 (51, 51) 숫자가 클수록 강력한 모자이크 (홀수만 가능)
                    roi = cv2.GaussianBlur(roi, (51, 51), 0)
                    frame[y1:y2, x1:x2] = roi
                    
                    cv2.putText(frame, "Target", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                else:
                    cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # 화면 출력
        cv2.imshow("Video", frame)
        
        # 영상이 재생 중일 때만 결과 파일(.avi)에 프레임 기록
        if not is_paused:
            out.write(frame)
        
        # 키보드 입력 처리
        key = cv2.waitKey(1 if not is_paused else 30) & 0xFF
        
        if key == ord('q'): 
            print("🛑 사용자가 강제로 종료했습니다.")
            break
        elif key == ord(' '): 
            is_paused = not is_paused
            if is_paused:
                print(f"⏸️ 일시정지됨. (장면이 바뀌었다면 대상을 다시 클릭하세요. 현재 타겟: {target_ids})")
            else:
                print("▶️ 재생 및 저장 중...")

    # 자원 해제
    cap.release()
    out.release() 
    cv2.destroyAllWindows()
    print(f"\n✅ 처리가 완료되었습니다. 같은 폴더에 생성된 '{output_path}' 파일을 확인해 주세요.")

if __name__ == "__main__":
    main()
