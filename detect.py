import math
import os
import cv2

IMG_PATH = "my.jpg"
print("현재 폴더 파일 목록:", os.listdir("."))
print("my.jpg 존재 여부:", os.path.exists(IMG_PATH))
print("my.jpg 파일 크기(bytes):", os.path.getsize(IMG_PATH) if os.path.exists(IMG_PATH) else None)
os.makedirs("output", exist_ok=True)

# 큰 사진은 파라미터 조정이 어려워서 가로 800px로 줄여요
src = cv2.imread(IMG_PATH)
if src is None:
    raise FileNotFoundError(f"{IMG_PATH} 를 못 찾았어요. 파일명/경로 확인!")
scale = 800 / src.shape[1]
src = cv2.resize(src, None, fx=scale, fy=scale)
gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

# ---------- 직선 검출 (슬라이드 18쪽) ----------
CANNY_LOW, CANNY_HIGH = 50, 150        # 낮추면 edge가 더 많이 잡혀요
HOUGH_THRESHOLD = 90                   # 높이면 선이 줄어요
MIN_LINE_LENGTH = 50                   # 짧은 선 제거
MAX_LINE_GAP = 10                      # 끊긴 선 연결

dst_lines = src.copy()
canny = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH, apertureSize=3, L2gradient=True)
lines = cv2.HoughLinesP(canny, 1, math.pi / 180, HOUGH_THRESHOLD,
                        minLineLength=MIN_LINE_LENGTH, maxLineGap=MAX_LINE_GAP)
print("Number of detected lines =", 0 if lines is None else len(lines))
if lines is not None:
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        cv2.line(dst_lines, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
cv2.imwrite("output/lines.jpg", dst_lines)
cv2.imwrite("output/canny.jpg", canny)

# ---------- 원 검출 (슬라이드 17쪽) ----------
PARAM1 = 150        # Canny 상한값
PARAM2 = 40         # 낮추면 원이 더 많이(가짜 포함) 잡혀요
MIN_RADIUS = 20
MAX_RADIUS = 150
MIN_DIST = 50       # 원 중심 사이 최소 거리

dst_circles = src.copy()
blur = cv2.medianBlur(gray, 5)   # 노이즈 줄이면 정확해져요
circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, 1, MIN_DIST,
                           param1=PARAM1, param2=PARAM2,
                           minRadius=MIN_RADIUS, maxRadius=MAX_RADIUS)
print("Number of detected circles =", 0 if circles is None else len(circles[0]))
if circles is not None:
    for c in circles[0]:
        x, y, r = int(c[0]), int(c[1]), int(c[2])
        cv2.circle(dst_circles, (x, y), r, (0, 255, 0), 3)
cv2.imwrite("output/circles.jpg", dst_circles)
