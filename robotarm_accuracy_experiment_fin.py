import csv
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import robotarm_4dof_IK_fin as arm


# ============================================================
# 0. EXPERIMENT CONFIG
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "accuracy_logs"
LOG_DIR.mkdir(exist_ok=True)

# 사용자가 정한 5개 시험점 [mm] - 작업공간 경계에서의 마커 가림과 기계적 간섭을 배제하기 위하여 경계로부터 50 mm 안쪽의 대표 지점을 선정
TEST_POINTS = {
    "P1":       (50, 50),
    "P2":     (350, 50),
    "P3":   (200, 200),
    "P4":   (350, 350),
    "P5":     (50, 350),
}

TEST_Z_MM = 200.0
TEST_PHI_DEG = 0.0
TEST_ELBOW = "down"

# Stage 1: 기존 5초보다 충분히 기다리고, 순간 통신 누락은 실패로 보지 않음
REACH_TIMEOUT_SEC = 8.0
REACH_RETRY_SEC = 4.0       # 첫 8초 실패 시 같은 goal 1회 재전송 후 추가 대기
POSITION_TOL_COUNT = 8
STABLE_READS_REQUIRED = 3   # tolerance 안에 연속 3번 들어와야 도달 판정
SETTLE_SEC = 0.30

# 반복 횟수
REPEAT_N = 30
LOAD_REPEAT_N = 15
BACKLASH_REPEAT_N = 20

# Stage 4: 자세 비교용 대표 위치
LOAD_TEST_POINTS = {
    "near": (200.0, 200.0),
    "far":  (350.0, 350.0),
}

# Stage 5: 같은 목표에 좌/우에서 접근
BACKLASH_TARGET = (200.0, 200.0)
BACKLASH_APPROACH_DELTA_MM = 80.0

# 카메라
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
CAMERA_INDEX = 0
CAMERA_MATRIX_FILE = BASE_DIR / "cameraMatrix.npy"
DIST_COEFFS_FILE = BASE_DIR / "distCoeffs.npy"
WORLD_POSE_FILE = BASE_DIR / "aruco_world_pose.npz"

# ArUco: ID 0~3 = 작업판 기준점, ID 4 = 엔드이펙터
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50
REF_MARKERS_WORLD_MM = {
    0: np.array([0.0,   400.0,   0.0], dtype=np.float32),
    1: np.array([400.0, 400.0,   0.0], dtype=np.float32),
    2: np.array([400.0,   0.0, 0.0], dtype=np.float32),
    3: np.array([0.0, 0.0, 0.0], dtype=np.float32),
} #마커가 정중앙에 위치한 경우 
'''REF_MARKERS_WORLD_MM = {
    0: np.array([15.0,  385.0, 0.0], dtype=np.float32),
    1: np.array([385.0, 385.0,  0.0], dtype=np.float32),
    2: np.array([385.0,  15.0, 0.0], dtype=np.float32),
    3: np.array([15.0, 15.0, 0.0], dtype=np.float32),
} # 마커를 좌상단 꼭짓점에 위치시킨 경우'''
EE_MARKER_ID = 4
EE_MARKER_SIZE_MM = 40.0     # 실제 출력한 ID4 한 변 길이에 맞게 수정
REF_MARKER_SIZE_MM = 30.0    #ID 0~3 크기
CALIBRATION_FRAMES = 20
MEASURE_SAMPLES = 15
MEASURE_TIMEOUT_SEC = 4.0


# ============================================================
# 1. BASIC HELPERS
# ============================================================
def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_csv(path, rows, fieldnames=None):
    if not rows:
        print(f"[CSV] 저장할 데이터 없음: {path.name}")
        return

    if fieldnames is None:
        fieldnames = list(rows[0].keys())

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[CSV] {path}")


def summarize_xy(rows, group_keys):
    """외부 ArUco XY 측정값의 그룹별 평균/표준편차/오차를 계산."""
    groups = {}
    for row in rows:
        if row.get("measured_x_mm") in (None, ""):
            continue
        key = tuple(row[k] for k in group_keys)
        groups.setdefault(key, []).append(row)

    out = []
    for key, items in groups.items():
        xs = np.array([float(r["measured_x_mm"]) for r in items], dtype=float)
        ys = np.array([float(r["measured_y_mm"]) for r in items], dtype=float)
        tx = float(items[0]["target_x_mm"])
        ty = float(items[0]["target_y_mm"])

        ex = xs - tx
        ey = ys - ty
        er = np.sqrt(ex**2 + ey**2)

        cx = xs - xs.mean()
        cy = ys - ys.mean()
        repeat_rms = float(np.sqrt(np.mean(cx**2 + cy**2)))

        summary = {k: v for k, v in zip(group_keys, key)}
        summary.update({
            "n_valid": len(items),
            "mean_x_mm": float(xs.mean()),
            "mean_y_mm": float(ys.mean()),
            "std_x_mm": float(xs.std(ddof=1)) if len(xs) > 1 else 0.0,
            "std_y_mm": float(ys.std(ddof=1)) if len(ys) > 1 else 0.0,
            "mean_error_x_mm": float(ex.mean()),
            "mean_error_y_mm": float(ey.mean()),
            "mean_radial_error_mm": float(er.mean()),
            "max_radial_error_mm": float(er.max()),
            "repeatability_2d_rms_mm": repeat_rms,
        })
        out.append(summary)

    return out


# ============================================================
# 2. ROBOT CONNECTION / ROBUST REACH CHECK
# ============================================================
ROBOT = {
    "inited": False,
    "portHandler": None,
    "packetHandler": None,
    "groupSyncWrite": None,
}


def robot_init():
    if ROBOT["inited"]:
        return

    port = arm.PortHandler(arm.DEVICENAME)
    packet = arm.PacketHandler(arm.PROTOCOL_VERSION)

    if not port.openPort():
        raise RuntimeError(f"포트 열기 실패: {arm.DEVICENAME}")
    if not port.setBaudRate(arm.BAUDRATE):
        port.closePort()
        raise RuntimeError(f"baudrate 설정 실패: {arm.BAUDRATE}")

    sync = arm.init_sync_write(port, packet)
    arm.setup_motors(packet, port)

    ROBOT.update({
        "inited": True,
        "portHandler": port,
        "packetHandler": packet,
        "groupSyncWrite": sync,
    })

    home_with_wait()
    
    # 정확도 실험 중 그리퍼는 항상 닫힌 상태로 유지
    arm.control_gripper(
        ROBOT["packetHandler"],
        ROBOT["portHandler"],
        close=True
    )
    time.sleep(0.5)
    print("[ROBOT] init OK")


def safe_read_position_skip_comm(dxl_id):
    """
    순간적인 status packet 누락은 None으로 반환하고 실험을 중단하지 않는다.
    실제 반복되는 통신 문제는 timeout 과정에서 자연스럽게 드러난다.
    """
    try:
        return arm.safe_read_position(
            ROBOT["packetHandler"],
            ROBOT["portHandler"],
            dxl_id,
        )
    except Exception as e:
        print(f"[COMM SKIP] ID{dxl_id}: {e}")
        return None


def wait_until_reach_robust(goals, timeout=REACH_TIMEOUT_SEC):
    t0 = time.time()
    stable_count = 0
    last_positions = {}
    last_errors = {}
    best_max_error = float("inf")

    while time.time() - t0 < timeout:
        positions = {}
        errors = {}
        complete_read = True

        for dxl_id in arm.IK_IDS:
            p = safe_read_position_skip_comm(dxl_id)
            if p is None:
                complete_read = False
                break

            positions[dxl_id] = int(p)
            errors[dxl_id] = abs(int(goals[dxl_id]) - int(p))

        # 통신 누락 프레임은 그냥 건너뜀: 도달 실패로 판정하지 않음
        if not complete_read:
            time.sleep(0.05)
            continue

        last_positions = positions
        last_errors = errors
        max_error = max(errors.values())
        best_max_error = min(best_max_error, max_error)

        if max_error <= POSITION_TOL_COUNT:
            stable_count += 1
            if stable_count >= STABLE_READS_REQUIRED:
                return True, time.time() - t0, positions, errors, best_max_error
        else:
            stable_count = 0

        time.sleep(0.05)

    return False, time.time() - t0, last_positions, last_errors, best_max_error


def read_actual_pose_robust(retries=8):
    for _ in range(retries):
        positions = {}
        ok = True

        for dxl_id in arm.IK_IDS:
            p = safe_read_position_skip_comm(dxl_id)
            if p is None:
                ok = False
                break
            positions[dxl_id] = int(p)

        if ok:
            q = {i: arm.ax_to_joint(i, positions[i]) for i in arm.IK_IDS}
            x, y, z, phi = arm.forward_kinematics(q[1], q[2], q[3], q[4])
            return {
                "ax": positions,
                "pose": {"x": x, "y": y, "z": z, "phi": phi},
            }

        time.sleep(0.05)

    return None


def home_with_wait():
    if not ROBOT["inited"]:
        return

    home_goals = {
    dxl_id: int(arm.INITIAL_POSITIONS[idx])
    for idx, dxl_id in enumerate(arm.IK_IDS)
    }

    arm.send_sync_positions(
        ROBOT["groupSyncWrite"],
        home_goals
    )
    wait_until_reach_robust(home_goals, timeout=REACH_TIMEOUT_SEC)
    time.sleep(SETTLE_SEC)


def go_experiment(x, y, z=TEST_Z_MM, phi=TEST_PHI_DEG, elbow=TEST_ELBOW,
                  verbose=False):
    """
    arm.send_ik_goal() 대신 실험용 robust reach 판정을 사용한다.
    - timeout 8초
    - 순간 통신 누락 skip
    - tolerance 내 연속 3회 확인
    - 첫 timeout 시 같은 goal 1회 재전송
    """
    robot_init()

    res = arm.inverse_kinematics(x, y, z, phi_deg=phi, elbow=elbow)
    if verbose:
        arm.print_ik_result(res)

    goals = res["ax_position"]
    arm.send_sync_positions(ROBOT["groupSyncWrite"], goals)

    reached, elapsed, pos, errors, best = wait_until_reach_robust(
        goals, timeout=REACH_TIMEOUT_SEC
    )

    retried = False
    if not reached:
        retried = True
        print("[REACH RETRY] 8초 내 안정 도달하지 않아 동일 goal 1회 재전송")
        arm.send_sync_positions(ROBOT["groupSyncWrite"], goals)
        reached, elapsed2, pos, errors, best2 = wait_until_reach_robust(
            goals, timeout=REACH_RETRY_SEC
        )
        elapsed += elapsed2
        best = min(best, best2)

    time.sleep(SETTLE_SEC)
    actual = read_actual_pose_robust()

    if reached:
        print(f"[REACHED] ({x:.1f},{y:.1f},{z:.1f}, phi={phi:.1f}) "
              f"{elapsed:.2f}s | max AX err <= {POSITION_TOL_COUNT}")
    else:
        print(f"[NOT REACHED] ({x:.1f},{y:.1f},{z:.1f}, phi={phi:.1f}) "
              f"| last errors={errors} | best max error={best}")

    return {
        "ik": res,
        "reached": reached,
        "elapsed_sec": elapsed,
        "retried": retried,
        "last_ax": pos,
        "last_ax_errors": errors,
        "best_max_ax_error": best,
        "actual": actual,
    }


def precheck_points(points):
    print("\n[IK PRECHECK]")
    all_ok = True
    for name, (x, y) in points.items():
        try:
            res = arm.inverse_kinematics(
                x, y, TEST_Z_MM,
                phi_deg=TEST_PHI_DEG,
                elbow=TEST_ELBOW,
            )
            print(f"  {name:12s} ({x:6.1f},{y:6.1f}) -> OK | AX={res['ax_position']}")
        except Exception as e:
            all_ok = False
            print(f"  {name:12s} ({x:6.1f},{y:6.1f}) -> FAIL: {e}")

    if not all_ok:
        raise RuntimeError("IK precheck 실패. FAIL 지점을 수정한 뒤 실행하세요.")


# ============================================================
# 3. ARUCO EXTERNAL MEASUREMENT
# ============================================================
def make_aruco_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)

    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(dictionary, params)

        def detect(gray):
            return detector.detectMarkers(gray)
    else:
        params = cv2.aruco.DetectorParameters_create()

        def detect(gray):
            return cv2.aruco.detectMarkers(gray, dictionary, parameters=params)

    return detect


ARUCO_DETECT = make_aruco_detector()


def open_camera():
    if not CAMERA_MATRIX_FILE.exists() or not DIST_COEFFS_FILE.exists():
        raise FileNotFoundError(
            "cameraMatrix.npy / distCoeffs.npy가 실험 코드와 같은 폴더에 필요합니다."
        )

    camera_matrix = np.load(CAMERA_MATRIX_FILE)
    dist_coeffs = np.load(DIST_COEFFS_FILE)

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("웹캠을 열 수 없습니다.")

    return cap, camera_matrix, dist_coeffs


def detect_aruco(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = ARUCO_DETECT(gray)

    detected = {}
    if ids is not None:
        ids_flat = ids.flatten().tolist()
        for marker_id, c in zip(ids_flat, corners):
            pts = c.reshape(4, 2).astype(np.float32)
            detected[int(marker_id)] = pts

    return detected, corners, ids


def calibrate_world_pose(cap, camera_matrix, dist_coeffs, force=False):
    """
    ID0~3의 각 4개 corner = 총 16점을 이용해
    작업판 world(mm) -> camera 외부파라미터를 계산.
    """

    if WORLD_POSE_FILE.exists() and not force:
        data = np.load(WORLD_POSE_FILE)
        print(f"[ARUCO] 저장된 world pose 사용: {WORLD_POSE_FILE.name}")
        return data["rvec_world"], data["tvec_world"]

    print("\n[ARUCO CALIBRATION]")
    print("ID 0,1,2,3이 모두 보이도록 하세요.")
    print("카메라와 작업판은 움직이지 마세요.")
    print("ESC: 취소")

    samples = {i: [] for i in REF_MARKERS_WORLD_MM}
    valid_frames = 0

    while valid_frames < CALIBRATION_FRAMES:
        ret, frame = cap.read()
        if not ret:
            continue

        detected, corners, ids = detect_aruco(frame)

        visible = all(
            marker_id in detected
            for marker_id in REF_MARKERS_WORLD_MM
        )

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        if visible:
            for marker_id in REF_MARKERS_WORLD_MM:
                # 각 marker의 4개 corner 전부 저장
                samples[marker_id].append(
                    detected[marker_id].copy()
                )

            valid_frames += 1

        cv2.putText(
            frame,
            f"World calib: {valid_frames}/{CALIBRATION_FRAMES}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if visible else (0, 0, 255),
            2,
        )

        cv2.imshow("ArUco world calibration", frame)

        if (cv2.waitKey(1) & 0xFF) == 27:
            cv2.destroyWindow("ArUco world calibration")
            raise KeyboardInterrupt

    cv2.destroyWindow("ArUco world calibration")

    half = REF_MARKER_SIZE_MM / 2.0

    object_points = []
    image_points = []

    # 모든 기준 마커가 작업판에 같은 방향으로 붙어 있다는 전제
    for marker_id in [0, 1, 2, 3]:

        cx, cy, cz = REF_MARKERS_WORLD_MM[marker_id]

        # ArUco corner 순서:
        # top-left, top-right, bottom-right, bottom-left
        marker_world_corners = np.array([
            [cx - half, cy + half, cz],
            [cx + half, cy + half, cz],
            [cx + half, cy - half, cz],
            [cx - half, cy - half, cz],
        ], dtype=np.float32)

        # 여러 frame에서 얻은 각 corner 위치의 median
        marker_samples = np.array(
            samples[marker_id],
            dtype=np.float32
        )

        median_corners = np.median(
            marker_samples,
            axis=0
        )

        object_points.extend(marker_world_corners)
        image_points.extend(median_corners)

    object_points = np.array(
        object_points,
        dtype=np.float32
    )

    image_points = np.array(
        image_points,
        dtype=np.float32
    )

    ok, rvec_world, tvec_world = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not ok:
        raise RuntimeError(
            "ID0~3 16-corner 기반 world pose solvePnP 실패"
        )

    # LM refinement
    if hasattr(cv2, "solvePnPRefineLM"):
        rvec_world, tvec_world = cv2.solvePnPRefineLM(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            rvec_world,
            tvec_world
        )

    # calibration reprojection error 확인
    projected, _ = cv2.projectPoints(
        object_points,
        rvec_world,
        tvec_world,
        camera_matrix,
        dist_coeffs
    )

    projected = projected.reshape(-1, 2)

    reproj_error = np.sqrt(
        np.mean(
            np.sum(
                (projected - image_points) ** 2,
                axis=1
            )
        )
    )

    print(
        f"[ARUCO] calibration reprojection RMS = "
        f"{reproj_error:.3f} px"
    )

    np.savez(
        WORLD_POSE_FILE,
        rvec_world=rvec_world,
        tvec_world=tvec_world,
        reprojection_error_px=reproj_error,
    )

    print(
        f"[ARUCO] world pose 저장: "
        f"{WORLD_POSE_FILE.name}"
    )

    return rvec_world, tvec_world


def marker4_camera_center(marker_corners, camera_matrix, dist_coeffs):
    half = EE_MARKER_SIZE_MM / 2.0
    marker_obj = np.array([
        [-half,  half, 0.0],
        [ half,  half, 0.0],
        [ half, -half, 0.0],
        [-half, -half, 0.0],
    ], dtype=np.float32)

    img = marker_corners.astype(np.float32)

    flag = cv2.SOLVEPNP_IPPE_SQUARE if hasattr(cv2, "SOLVEPNP_IPPE_SQUARE") else cv2.SOLVEPNP_ITERATIVE
    ok, rvec_m, tvec_m = cv2.solvePnP(
        marker_obj,
        img,
        camera_matrix,
        dist_coeffs,
        flags=flag,
    )

    if not ok:
        return None

    return tvec_m.reshape(3, 1)


def camera_point_to_world(point_cam, rvec_world, tvec_world):
    # solvePnP의 world -> camera: Pc = Rcw * Pw + tcw
    Rcw, _ = cv2.Rodrigues(rvec_world)
    tcw = tvec_world.reshape(3, 1)
    Pw = Rcw.T @ (point_cam.reshape(3, 1) - tcw)
    return Pw.reshape(3)

def flush_camera(cap, frames=15):
    for _ in range(frames):
        cap.grab()

    time.sleep(0.2)

def measure_ee_marker(cap, camera_matrix, dist_coeffs,
                      rvec_world, tvec_world,
                      samples=MEASURE_SAMPLES,
                      timeout=MEASURE_TIMEOUT_SEC):
    xyz_samples = []
    t0 = time.time()

    while len(xyz_samples) < samples and time.time() - t0 < timeout:
        ret, frame = cap.read()
        if not ret:
            continue

        detected, corners, ids = detect_aruco(frame)

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        if EE_MARKER_ID in detected:
            point_cam = marker4_camera_center(
                detected[EE_MARKER_ID], camera_matrix, dist_coeffs
            )
            if point_cam is not None:
                pw = camera_point_to_world(point_cam, rvec_world, tvec_world)
                xyz_samples.append(pw)
                cv2.putText(
                    frame,
                    f"ID4 X={pw[0]:.1f} Y={pw[1]:.1f} Z={pw[2]:.1f} mm",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )

        cv2.putText(
            frame,
            f"samples {len(xyz_samples)}/{samples}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        cv2.imshow("EE ArUco measurement", frame)

        if (cv2.waitKey(1) & 0xFF) == 27:
            raise KeyboardInterrupt

    if not xyz_samples:
        return None

    xyz = np.array(xyz_samples, dtype=float)
    return np.median(xyz, axis=0)


# ============================================================
# 4. ONE MEASURED TRIAL
# ============================================================
def measured_trial(cap, camera_matrix, dist_coeffs, rvec_world, tvec_world,
                   stage, condition, point_name, x, y, repeat_idx):
    move = go_experiment(x, y, TEST_Z_MM, TEST_PHI_DEG)
    flush_camera(cap, frames=15) # 로봇이 이동하기 전에 카메라 버퍼에 남아 있던 오래된 ID4 프레임을 읽는 문제 줄이기
    measurement = measure_ee_marker(
        cap, camera_matrix, dist_coeffs, rvec_world, tvec_world
    )

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stage": stage,
        "condition": condition,
        "point": point_name,
        "repeat": repeat_idx,
        "target_x_mm": x,
        "target_y_mm": y,
        "robot_target_z_mm": TEST_Z_MM,
        "phi_deg": TEST_PHI_DEG,
        "reached": int(move["reached"]),
        "reach_time_sec": round(move["elapsed_sec"], 4),
        "reach_retried": int(move["retried"]),
        "best_max_ax_error_count": move["best_max_ax_error"],
        "measured_x_mm": "",
        "measured_y_mm": "",
        "marker_world_z_mm": "",
        "error_x_mm": "",
        "error_y_mm": "",
        "radial_error_mm": "",
    }

    if measurement is None:
        print(f"[ARUCO MISS] {point_name} repeat={repeat_idx}: ID4 측정 실패")
        return row

    mx, my, mz = map(float, measurement)
    ex = mx - x
    ey = my - y
    er = math.hypot(ex, ey)

    row.update({
        "measured_x_mm": round(mx, 4),
        "measured_y_mm": round(my, 4),
        # robot z=0과 작업판 ArUco world z=0은 같은 기준면이 아니므로 진단용만 기록
        "marker_world_z_mm": round(mz, 4),
        "error_x_mm": round(ex, 4),
        "error_y_mm": round(ey, 4),
        "radial_error_mm": round(er, 4),
    })

    print(
        f"[MEASURE] {point_name} target=({x:.1f},{y:.1f}) "
        f"measured=({mx:.2f},{my:.2f}) err=({ex:+.2f},{ey:+.2f}) "
        f"Rerr={er:.2f} mm"
    )

    return row


# ============================================================
# 5. STAGES
# ============================================================
def stage1_reach_test():
    """Stage 1: WARN/reached 안정화 확인. 카메라 없이 5점 1회씩."""
    precheck_points(TEST_POINTS)
    robot_init()

    rows = []
    print("\n=== STAGE 1: ROBUST REACH TEST ===")

    for name, (x, y) in TEST_POINTS.items():
        print(f"\n[{name}] target=({x:.1f},{y:.1f},{TEST_Z_MM:.1f}), phi={TEST_PHI_DEG:.1f}")
        home_with_wait()
        result = go_experiment(x, y, TEST_Z_MM, TEST_PHI_DEG, verbose=True)

        actual = result["actual"]
        row = {
            "point": name,
            "target_x_mm": x,
            "target_y_mm": y,
            "target_z_mm": TEST_Z_MM,
            "phi_deg": TEST_PHI_DEG,
            "reached": int(result["reached"]),
            "elapsed_sec": round(result["elapsed_sec"], 4),
            "retried": int(result["retried"]),
            "best_max_ax_error_count": result["best_max_ax_error"],
            "actual_fk_x_mm": "",
            "actual_fk_y_mm": "",
            "actual_fk_z_mm": "",
            "actual_fk_phi_deg": "",
        }

        if actual is not None:
            p = actual["pose"]
            row.update({
                "actual_fk_x_mm": round(p["x"], 4),
                "actual_fk_y_mm": round(p["y"], 4),
                "actual_fk_z_mm": round(p["z"], 4),
                "actual_fk_phi_deg": round(p["phi"], 4),
            })

        rows.append(row)

    home_with_wait()
    save_csv(LOG_DIR / f"stage1_reach_{timestamp()}.csv", rows)


def prepare_camera_world(force_calibration=False):
    cap, camera_matrix, dist_coeffs = open_camera()
    rvec_world, tvec_world = calibrate_world_pose(
        cap, camera_matrix, dist_coeffs, force=force_calibration
    )
    return cap, camera_matrix, dist_coeffs, rvec_world, tvec_world


def stage2_aruco_accuracy_once():
    """Stage 2: 5개 목표점 1회씩 이동 + ID4 외부 XY 측정."""
    precheck_points(TEST_POINTS)
    robot_init()
    cap, K, D, rw, tw = prepare_camera_world(force_calibration=False)

    rows = []
    try:
        print("\n=== STAGE 2: ARUCO EXTERNAL XY, ONE PASS ===")
        for name, (x, y) in TEST_POINTS.items():
            home_with_wait()
            rows.append(measured_trial(
                cap, K, D, rw, tw,
                "stage2", "single", name, x, y, 1
            ))
    finally:
        cap.release()
        cv2.destroyAllWindows()
        home_with_wait()

    path = LOG_DIR / f"stage2_aruco_once_{timestamp()}.csv"
    save_csv(path, rows)
    save_csv(
        LOG_DIR / f"stage2_summary_{timestamp()}.csv",
        summarize_xy(rows, ["point"]),
    )


def stage3_repeatability():
    """Stage 3: 사용자가 선택한 한 지점만 반복정밀도 측정."""

    precheck_points(TEST_POINTS)

    print("\n측정할 지점을 선택하세요.")
    for name, (x, y) in TEST_POINTS.items():
        print(f"  {name}: ({x:.0f}, {y:.0f})")

    point_name = input("측정 지점 입력 (예: P1): ").strip().upper()

    if point_name not in TEST_POINTS:
        print("[ERROR] 잘못된 지점입니다.")
        return

    x, y = TEST_POINTS[point_name]

    repeat_input = input(
        f"반복 횟수 (Enter = {REPEAT_N}회): "
    ).strip()

    repeat_n = REPEAT_N if repeat_input == "" else int(repeat_input)

    robot_init()

    cap, K, D, rw, tw = prepare_camera_world(
        force_calibration=False
    )

    rows = []

    # 큰 관절 오차가 연속 발생할 경우 자동 중지
    abnormal_count = 0
    ABNORMAL_AX_ERROR = 25
    ABNORMAL_LIMIT = 2

    try:
        print(
            f"\n=== STAGE 3: {point_name} "
            f"({x:.0f},{y:.0f}) x {repeat_n}회 ==="
        )

        for i in range(1, repeat_n + 1):

            print(f"\n[{point_name}] {i}/{repeat_n}")

            home_with_wait()

            row = measured_trial(
                cap, K, D, rw, tw,
                "stage3",
                "repeatability",
                point_name,
                x, y,
                i
            )

            rows.append(row)

            ax_error = row.get(
                "best_max_ax_error_count",
                0
            )

            if ax_error != "" and float(ax_error) >= ABNORMAL_AX_ERROR:
                abnormal_count += 1

                print(
                    f"[AX WARNING] 큰 관절 오차 발생: "
                    f"{ax_error} count "
                    f"({abnormal_count}/{ABNORMAL_LIMIT})"
                )

            else:
                abnormal_count = 0

            # P2에서 발생했던 54 count 같은 상태가 계속되면
            # 모터 보호 및 데이터 오염 방지를 위해 종료
            if abnormal_count >= ABNORMAL_LIMIT:
                print(
                    "\n[SAFETY STOP] 큰 AX 오차가 연속 발생했습니다."
                )
                print(
                    "모터 상태/온도/전원/기계적 하중을 확인한 뒤 "
                    "다시 실험하세요."
                )
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        home_with_wait()

    tag = timestamp()

    save_csv(
        LOG_DIR /
        f"stage3_{point_name}_raw_{tag}.csv",
        rows
    )

    summaries = summarize_xy(
        rows,
        ["point"]
    )

    save_csv(
        LOG_DIR /
        f"stage3_{point_name}_summary_{tag}.csv",
        summaries
    )

    print("\n[STAGE 3 SUMMARY]")

    for s in summaries:
        print(
            f"{s['point']}: "
            f"std=({s['std_x_mm']:.2f},"
            f"{s['std_y_mm']:.2f}) mm, "
            f"2D repeat RMS="
            f"{s['repeatability_2d_rms_mm']:.2f} mm, "
            f"mean radial error="
            f"{s['mean_radial_error_mm']:.2f} mm"
        )


def run_load_condition(cap, K, D, rw, tw, condition, rows):
    for pose_name, (x, y) in LOAD_TEST_POINTS.items():
        for i in range(1, LOAD_REPEAT_N + 1):
            print(f"\n[{condition}/{pose_name}] {i}/{LOAD_REPEAT_N}")
            home_with_wait()
            rows.append(measured_trial(
                cap, K, D, rw, tw,
                "stage4", condition, pose_name, x, y, i
            ))


def stage4_load_and_posture():
    """Stage 4: 사용자가 선택한 posture/load 조건 하나만 반복 측정."""

    print("\n=== STAGE 4: LOAD x POSTURE ===")
    print("자세 선택:")
    print("  1 : near")
    print("  2 : far")

    pose_sel = input("> ").strip()

    if pose_sel == "1":
        pose_name = "near"
    elif pose_sel == "2":
        pose_name = "far"
    else:
        print("[ERROR] 잘못된 자세 선택")
        return

    print("\n하중 조건 선택:")
    print("  1 : no_load")
    print("  2 : load")

    load_sel = input("> ").strip()

    if load_sel == "1":
        condition = "no_load"
    elif load_sel == "2":
        condition = "load"
    else:
        print("[ERROR] 잘못된 하중 조건")
        return

    x, y = LOAD_TEST_POINTS[pose_name]

    repeat_input = input(
        f"반복 횟수 (Enter = {LOAD_REPEAT_N}회): "
    ).strip()

    repeat_n = (
        LOAD_REPEAT_N
        if repeat_input == ""
        else int(repeat_input)
    )

    precheck_points({
        pose_name: (x, y)
    })

    robot_init()

    cap, K, D, rw, tw = prepare_camera_world(
        force_calibration=False
    )

    rows = []

    try:
        print(
            f"\n=== STAGE 4: "
            f"{condition} / {pose_name} "
            f"({x:.0f},{y:.0f}) x {repeat_n}회 ==="
        )

        input(
            f"[{condition.upper()}] "
            f"조건을 준비한 뒤 Enter: "
        )

        for i in range(1, repeat_n + 1):

            print(
                f"\n[{condition}/{pose_name}] "
                f"{i}/{repeat_n}"
            )

            home_with_wait()

            rows.append(
                measured_trial(
                    cap, K, D, rw, tw,
                    "stage4",
                    condition,
                    pose_name,
                    x, y,
                    i
                )
            )

    finally:
        cap.release()
        cv2.destroyAllWindows()
        home_with_wait()

    tag = timestamp()

    save_csv(
        LOG_DIR /
        f"stage4_{condition}_{pose_name}_raw_{tag}.csv",
        rows
    )

    summaries = summarize_xy(
        rows,
        ["condition", "point"]
    )

    save_csv(
        LOG_DIR /
        f"stage4_{condition}_{pose_name}_summary_{tag}.csv",
        summaries
    )

    print("\n[STAGE 4 SUMMARY]")

    for s in summaries:
        print(
            f"{s['condition']} / {s['point']}: "
            f"std=({s['std_x_mm']:.2f},"
            f"{s['std_y_mm']:.2f}) mm, "
            f"repeat RMS="
            f"{s['repeatability_2d_rms_mm']:.2f} mm, "
            f"mean Rerr="
            f"{s['mean_radial_error_mm']:.2f} mm"
        )

def stage5_backlash():
    """Stage 5: 동일 목표를 -X / +X 방향에서 접근해 위치 편향 비교."""
    tx, ty = BACKLASH_TARGET
    left = (tx - BACKLASH_APPROACH_DELTA_MM, ty)
    right = (tx + BACKLASH_APPROACH_DELTA_MM, ty)

    points = {
        "target": BACKLASH_TARGET,
        "left_pre": left,
        "right_pre": right,
    }
    precheck_points(points)

    robot_init()
    cap, K, D, rw, tw = prepare_camera_world(force_calibration=False)

    rows = []
    try:
        print("\n=== STAGE 5: BACKLASH / APPROACH DIRECTION ===")
        print(f"target={BACKLASH_TARGET}, approach delta={BACKLASH_APPROACH_DELTA_MM} mm")

        for direction, pre in [("from_left", left), ("from_right", right)]:
            for i in range(1, BACKLASH_REPEAT_N + 1):
                print(f"\n[{direction}] {i}/{BACKLASH_REPEAT_N}")
                home_with_wait()

                # 최종 접근 방향을 명확하게 만들기 위한 pre-point
                go_experiment(pre[0], pre[1], TEST_Z_MM, TEST_PHI_DEG)

                rows.append(measured_trial(
                    cap, K, D, rw, tw,
                    "stage5", direction, "backlash_target", tx, ty, i
                ))
    finally:
        cap.release()
        cv2.destroyAllWindows()
        home_with_wait()

    tag = timestamp()
    save_csv(LOG_DIR / f"stage5_backlash_raw_{tag}.csv", rows)
    summaries = summarize_xy(rows, ["condition", "point"])
    save_csv(LOG_DIR / f"stage5_backlash_summary_{tag}.csv", summaries)

    # 좌/우 접근 평균 중심 차이
    by_cond = {s["condition"]: s for s in summaries}
    if "from_left" in by_cond and "from_right" in by_cond:
        L = by_cond["from_left"]
        R = by_cond["from_right"]
        dx = float(R["mean_x_mm"]) - float(L["mean_x_mm"])
        dy = float(R["mean_y_mm"]) - float(L["mean_y_mm"])
        shift = math.hypot(dx, dy)

        print("\n[BACKLASH RESULT]")
        print(f"left approach mean : ({L['mean_x_mm']:.3f}, {L['mean_y_mm']:.3f}) mm")
        print(f"right approach mean: ({R['mean_x_mm']:.3f}, {R['mean_y_mm']:.3f}) mm")
        print(f"mean shift          : dX={dx:+.3f}, dY={dy:+.3f}, |d|={shift:.3f} mm")


# ============================================================
# 6. MENU
# ============================================================
def print_config():
    print("\n================ EXPERIMENT CONFIG ================")
    print(f"z={TEST_Z_MM:.1f} mm, phi={TEST_PHI_DEG:.1f} deg, elbow={TEST_ELBOW}")
    print(f"reach timeout={REACH_TIMEOUT_SEC:.1f}s + retry {REACH_RETRY_SEC:.1f}s")
    print(f"AX tolerance={POSITION_TOL_COUNT} count, stable reads={STABLE_READS_REQUIRED}")
    print(f"EE ArUco: DICT_4X4_50 / ID={EE_MARKER_ID} / size={EE_MARKER_SIZE_MM:.1f} mm")
    print("points:")
    for name, p in TEST_POINTS.items():
        print(f"  {name:12s}: {p}")
    print("===================================================\n")


def main():
    print_config()

    while True:
        print("실험 단계:")
        print("  1 : WARN/reached 안정화 테스트 (카메라 없음)")
        print("  2 : ArUco 외부 XY 정확도 - 5점 1회")
        print(f"  3 : 반복정밀도 - 선택한 1점 x {REPEAT_N}회")
        print("  4 : 하중/자세 2x2 - near/far x no_load/load")
        print("  5 : 백래시 - 같은 목표를 좌/우 방향에서 접근")
        print("  c : ArUco world pose 다시 캘리브레이션")
        print("  q : 종료")

        cmd = input("> ").strip().lower()

        try:
            if cmd == "1":
                stage1_reach_test()
            elif cmd == "2":
                stage2_aruco_accuracy_once()
            elif cmd == "3":
                stage3_repeatability()
            elif cmd == "4":
                stage4_load_and_posture()
            elif cmd == "5":
                stage5_backlash()
            elif cmd == "c":
                cap, K, D = open_camera()
                try:
                    calibrate_world_pose(cap, K, D, force=True)
                finally:
                    cap.release()
                    cv2.destroyAllWindows()
            elif cmd == "q":
                if ROBOT["inited"]:
                    home_with_wait()
                    ROBOT["portHandler"].closePort()
                break
            else:
                print("1~5, c, q 중 하나를 입력하세요.")

        except KeyboardInterrupt:
            print("\n[ABORT] 사용자 중단")
            cv2.destroyAllWindows()
            if ROBOT["inited"]:
                try:
                    arm.emergency_stop(ROBOT["packetHandler"], ROBOT["portHandler"])
                except Exception:
                    pass
                ROBOT["inited"] = False
            break
        except Exception as e:
            print(f"[ERROR] {e}")


if __name__ == "__main__":
    main()
