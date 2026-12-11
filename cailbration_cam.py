import cv2
import numpy as np
import glob

def calibrate_camera():
    # 네가 인쇄한 패턴: 10x7 squares → 9x6 내부 코너
    chessboard_size = (9, 6)      # 가로 9, 세로 6 코너
    square_size = 28.0            # 한 칸 28 mm (원하면 cm로 2.8 써도 됨)

    # 3D 상의 코너 좌표 (Z=0 평면)
    objp = np.zeros((chessboard_size[0]*chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0],
                           0:chessboard_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = []
    imgpoints = []

    images = glob.glob("cailbration_cam/*.jpg")
    print("Calib images:", len(images))

    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ret, corners = cv2.findChessboardCorners(
            gray, chessboard_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE +
            cv2.CALIB_CB_FAST_CHECK
        )

        if ret:
            corners2 = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1),
                criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                          30, 0.001)
            )
            objpoints.append(objp)
            imgpoints.append(corners2)
        else:
            print("코너 못 찾음:", fname)

    if len(objpoints) == 0:
        print("코너를 찾은 이미지가 없습니다.")
        return

    ret, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, gray.shape[::-1], None, None
    )

    print("Calibration RMS error:", ret)
    print("cameraMatrix:\n", cameraMatrix)
    print("distCoeffs:\n", distCoeffs)

    np.save("cameraMatrix.npy", cameraMatrix)
    np.save("distCoeffs.npy", distCoeffs)

if __name__ == "__main__":
    calibrate_camera()