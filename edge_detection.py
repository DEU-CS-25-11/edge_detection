import cv2
import numpy as np

def detect_edges(img, method="canny"):
    """
    엣지 검출 함수
    img: 전처리된 이미지(BGR or Gray)
    method: "canny" 또는 "sobel"
    return: 엣지 이미지
    """

    # 컬러면 Gray 변환
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # 노이즈 제거
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny 방식
    if method == "canny":
        edges = cv2.Canny(blur, 70, 150)

    # Sobel 방식
    elif method == "sobel":
        sobel_x = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
        mag = cv2.magnitude(sobel_x, sobel_y)
        edges = cv2.convertScaleAbs(mag)

    else:
        raise ValueError("지원하지 않는 method")

    return edges

# 단독 실행 테스트용 코드
if __name__ == "__main__":
    img = cv2.imread("test.jpg")
    edges = detect_edges(img, "canny")

    cv2.imshow("edges", edges)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
