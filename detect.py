import math
import os
import cv2

IMG_PATH = "my.jpg"
os.makedirs("output/sweep", exist_ok=True)

# 사진을 가로 800px로 줄이기
src = cv2.imread(IMG_PATH)
if src is None:
    raise FileNotFoundError(f"{IMG_PATH} 를 못 찾았어요. 파일명/경로 확인!")
scale = 800 / src.shape[1]
src = cv2.resize(src, None, fx=scale, fy=scale)
gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

# ---------- 직선 검출 파라미터 ----------
CANNY_LOW, CANNY_HIGH = 50, 150
HOUGH_THRESHOLD = 100     # 올리면 선이 줄어요
MIN_LINE_LENGTH = 100     # 짧은 선(글씨, 그림) 제거
MAX_LINE_GAP = 10

# ---------- 원 검출 파라미터 ----------
PARAM1 = 100
PARAM2 = 30               # 올리면 원이 줄어요 (아래 sweep 결과 보고 선택)
MIN_RADIUS = 45           # 시계 얼굴 반지름(약 51)에 맞춤
MAX_RADIUS = 60
MIN_DIST = 150            # 원 중심 사이 최소 거리

# 선 검출
canny = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH, apertureSize=3, L2gradient=True)
lines = cv2.HoughLinesP(canny, 1, math.pi / 180, HOUGH_THRESHOLD,
                        minLineLength=MIN_LINE_LENGTH, maxLineGap=MAX_LINE_GAP)
print("Number of detected lines =", 0 if lines is None else len(lines))

# 원 검출
blur = cv2.medianBlur(gray, 5)

def find_circles(p2):
    return cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, 1, MIN_DIST,
                            param1=PARAM1, param2=p2,
                            minRadius=MIN_RADIUS, maxRadius=MAX_RADIUS)

# param2를 바꿔가며 비교용 이미지 저장 (output/sweep 폴더)
for p2 in (20, 25, 30, 35, 40, 50):
    c = find_circles(p2)
    img = src.copy()
    n = 0
    if c is not None:
        n = len(c[0])
        for x, y, r in c[0]:
            cv2.circle(img, (int(x), int(y)), int(r), (0, 255, 0), 3)
    print(f"param2={p2}: circles={n}")
    cv2.imwrite(f"output/sweep/circles_param2_{p2}.jpg", img)

# 최종 결과: 선 + 원을 한 장에 그리기
result = src.copy()
if lines is not None:
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        cv2.line(result, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
circles = find_circles(PARAM2)
if circles is not None:
    for x, y, r in circles[0]:
        cv2.circle(result, (int(x), int(y)), int(r), (0, 255, 0), 3)
print("Number of detected circles =", 0 if circles is None else len(circles[0]))
cv2.imwrite("output/result_lines_circles.jpg", result)
cv2.imwrite("output/canny.jpg", canny)
