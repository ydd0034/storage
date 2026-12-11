import cv2
import numpy as np
import os
import time
import math

# =========================
# Vision config
# =========================

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

WORLD_PTS = np.array([
    [0, 40],
    [40, 40],
    [40, 0],
    [0, 0]
], dtype=np.float32)

EX_X_MIN, EX_X_MAX = 12.0, 28.0
EX_Y_MIN, EX_Y_MAX = 0.0, 10.0

COLOR_RANGES = {

    "red": [
        (np.array([0, 50, 50]), np.array([10, 255, 255])),
        (np.array([170, 50, 50]), np.array([180, 255, 255]))
    ],

    #"green": [(np.array([35, 50, 50]), np.array([85, 255, 255]))],
    #"blue":  [(np.array([100, 60, 50]), np.array([140, 255, 255]))],
    #수정
    "green": [(np.array([35, 80, 40]), np.array([85, 255, 255]))],
    # 수정
    "blue": [(np.array([95, 80, 40]), np.array([145, 255, 255]))],
    "yellow":[(np.array([15, 50, 70]), np.array([35, 255, 255]))]
}

clicked_pts = []

def mouse_callback(event, x, y, flags, param):
    global clicked_pts
    if event == cv2.EVENT_LBUTTONDOWN and len(clicked_pts) < 4:
        clicked_pts.append([x, y])
        print(f"-> 코너 {len(clicked_pts)} 선택됨: 픽셀({x}, {y})")



def find_objects_centers_rotated(mask, min_area=450):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (size_w, size_h), angle = rect
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        objects.append({"rotated_box": box, "center": (int(cx), int(cy)), "area": area, "contour": cnt})
    return objects

def select_workspace_corners(cap, cameraMatrix, distCoeffs):
    global clicked_pts
    clicked_pts = []
    window_name = "Select 4 Workspace Corners (Click in Order)"

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n==================================================")
    print("작업 영역의 4개 모서리를 순서대로 클릭하세요:")
    print(" 1. 좌상단 (0, 40) cm")
    print(" 2. 우상단 (40, 40) cm")
    print(" 3. 우하단 (40, 0) cm")
    print(" 4. 좌하단 (0, 0) cm")
    print("('r' 키: 다시 찍기, 'ESC' 키: 취소)")
    print("==================================================\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("프레임을 읽을 수 없습니다.")
            break

        frame_undistorted = cv2.undistort(frame, cameraMatrix, distCoeffs)

        for idx, pt in enumerate(clicked_pts):
            cv2.circle(frame_undistorted, (pt[0], pt[1]), 6, (0, 0, 255), -1)
            cv2.putText(frame_undistorted, f"P{idx+1}", (pt[0] + 8, pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if len(clicked_pts) > 1:
            for i in range(len(clicked_pts) - 1):
                cv2.line(frame_undistorted, tuple(clicked_pts[i]), tuple(clicked_pts[i+1]), (0, 255, 0), 2)


        if len(clicked_pts) == 4:
            cv2.line(frame_undistorted, tuple(clicked_pts[3]), tuple(clicked_pts[0]), (0, 255, 0), 2)
            cv2.putText(frame_undistorted, "Press ENTER / SPACE to Confirm", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow(window_name, frame_undistorted)
        key = cv2.waitKey(20) & 0xFF

        if key in (13, 32):
            if len(clicked_pts) == 4:
                break
            print("4개 점을 모두 찍어야 합니다!")

        elif key in (ord('r'), ord('R')):
            clicked_pts = []
            print("선택 좌표가 초기화되었습니다. 다시 클릭하세요.")

        elif key == 27:
            cv2.destroyWindow(window_name)
            return None

    cv2.destroyWindow(window_name)
    img_pts = np.array(clicked_pts, dtype=np.float32)
    np.save("corner_pts.npy", img_pts)
    print("모서리 픽셀 좌표가 'corner_pts.npy'로 저장되었습니다.")
    return img_pts


# =========================
# Robot import (no modification)
# =========================

import robotarm_4dof_IK_fin as arm

# =========================
# Pick & place config (GO ONLY)
# =========================

CM_TO_MM = 10.0

# 물체 안정 트리거
STABLE_TIME_SEC = 3.0
STABLE_EPS_CM = 2.0

# 한 사이클 종료 후 재인식 대기시간
CYCLE_COOLDOWN_SEC = 1.0


# 실제 물체 단면은 약 2 x 2 cm = 4 cm^2.
# 5 cm^2를 넘는 작은 색 영역은 물체로 집지 않는다.
OBJ_MIN_AREA_CM2 = 1.0
OBJ_MAX_AREA_CM2 = 10.0
OBJ_MIN_SIDE_CM = 0.8
OBJ_MAX_SIDE_CM = 3.5
OBJ_MAX_ASPECT_RATIO = 2.5

# 분류통(baseplate)은 8.3 x 8.3 cm ~= 68.9 cm^2.
BASEPLATE_MIN_AREA_CM2 = 45.0
BASEPLATE_MAX_AREA_CM2 = 120.0
BASEPLATE_MIN_SIDE_CM = 6.0
BASEPLATE_MAX_SIDE_CM = 11.0
BASEPLATE_HALF_SIZE_CM = 8.3 / 2.0
BASEPLATE_IGNORE_MARGIN_CM = 0.8

MIN_CONTOUR_AREA_PX = 200

# 이동 중에는 손목을 세운다.
# 130 mm는 6 cm 높이 분류통 위에서 손목/링크가 회전하기에 여유가 작아서
# 기본 이동 높이를 160 mm로 올렸다. IK가 되지 않는 위치는 아래의
# choose_reachable_travel_z()가 더 낮은 안전 후보를 자동 선택한다.
Z_TRAVEL_MM = 160.0
TRAVEL_Z_CANDIDATES_MM = [180.0, 170.0, 160.0, 150.0, 140.0, 130.0]
PHI_TRAVEL_DEG = 0.0

# 바닥 물체 집기 자세
Z_PICK_MM = -30.0
PHI_PICK_DEG = -45.0
PICK_PHI_CANDIDATES = [-45.0, -30.0, -15.0, 0.0]

# DROP은 집기 성공률보다 통과의 충돌 회피가 우선이다.
# 0도를 먼저 시도하고, IK가 안 될 때만 조금씩 숙인다.
DROP_PHI_CANDIDATES = [0.0, -15.0, -30.0]

# 물체를 집어 올린 직후 해당 색 분류통만 짧게 재확인한다.
# 전체 비전/트래킹 루프를 다시 돌리지 않으므로 지연이 매우 작다.
DROP_RECHECK_TIMEOUT_SEC = 0.8
DROP_RECHECK_REQUIRED_HITS = 2
DROP_RECHECK_EPS_CM = 1.5
DROP_RECHECK_FLUSH_FRAMES = 2

# 실제 분류통 높이는 60 mm.
# 분류통에서는 손목을 숙이지 않고(phi=0) 110 mm에서 놓아
# y~=400 mm의 먼 위치에서도 통 가장자리와 손목/링크 간섭을 줄인다.
Z_DROP_MM = 110.0
PHI_DROP_DEG = 0.0

# (중요) 비전 좌표 -> 로봇 좌표 오프셋 (환경에 맞게 조정)
# 예시로 성공한 go가 (200,200,...) 라서 일단 기본값 0으로 두고,
# 필요하면 여기만 조정하면 됨.

X_OFFSET_MM = 0.0
Y_OFFSET_MM = 0.0

# =========================
# Helper
# =========================

def dist_cm(p):
    x, y = float(p[0]), float(p[1])
    return math.sqrt(x*x + y*y)



def near_cm(p1, p2, eps_cm):
    return (abs(p1[0]-p2[0]) <= eps_cm) and (abs(p1[1]-p2[1]) <= eps_cm)



class StableTracker:
    """색상별 *여러 개*의 물체를 동시에 추적한다.

    기존 코드는 color 하나당 state 하나만 두어서 같은 색 물체가 2개 이상이면
    가장 원점에 가까운 물체 하나만 추적했다. 이 클래스는 위치별 track을 여러 개 둔다.
    """

    LOST_SEC = 0.9

    def __init__(self):
        self.state = {}  # color -> list[track]

    @staticmethod
    def _distance(p1, p2):
        return math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1]))

    def update(self, color, candidates_cm, now):
        tracks = self.state.setdefault(color, [])

        # 오래 보이지 않은 track 제거
        tracks[:] = [t for t in tracks if (now - t["last_seen"]) <= self.LOST_SEC]

        if not candidates_cm:
            return []

        stable_positions = []
        unmatched_track_ids = set(range(len(tracks)))

        # 원점에 가까운 순으로 매칭하되, 모든 후보를 각각 추적한다.
        for pos in sorted(candidates_cm, key=dist_cm):
            best_idx = None
            best_dist = float("inf")

            for idx in unmatched_track_ids:
                d = self._distance(pos, tracks[idx]["pos"])
                if d < best_dist:
                    best_dist = d
                    best_idx = idx

            if best_idx is not None and best_dist <= STABLE_EPS_CM:
                t = tracks[best_idx]
                unmatched_track_ids.remove(best_idx)
                t["pos"] = pos
                t["last_seen"] = now

                if (now - t["t0"]) >= STABLE_TIME_SEC:
                    stable_positions.append(pos)
            else:
                tracks.append({"pos": pos, "t0": now, "last_seen": now})

        return stable_positions

    def remove_near(self, color, pos, eps_cm=2.5):
        """방금 집은 위치의 track만 제거하고, 다른 색/다른 물체 track은 유지한다."""
        tracks = self.state.get(color, [])
        self.state[color] = [
            t for t in tracks
            if self._distance(t["pos"], pos) > eps_cm
        ]

    def compensate_pause(self, dt):
        """로봇이 움직이는 동안 카메라 추적이 멈춘 시간을 안정시간에 포함하지 않는다."""
        for tracks in self.state.values():
            for t in tracks:
                t["t0"] += dt
                t["last_seen"] += dt


def vision_cm_to_robot_mm(x_cm, y_cm):
    # (0~40cm)->(0~400mm) + offset
    return x_cm * CM_TO_MM + X_OFFSET_MM, y_cm * CM_TO_MM + Y_OFFSET_MM



def contour_world_info(contour, H):
    """픽셀 contour를 작업판(cm) 좌표로 변환한 뒤 회전 사각형(minAreaRect) 기준으로 면적과 중심 계산. 통이 수평/수직/사선이어도 동일하게 처리."""

    world_contour = cv2.perspectiveTransform(contour.astype(np.float32), H)

    # 실제 작업판 좌표에서 회전 사각형 계산
    rect = cv2.minAreaRect(world_contour)
    (cx_cm, cy_cm), (w_cm, h_cm), angle = rect

    # 회전 여부에 관계없이 사각형 면적
    area_cm2 = float(w_cm * h_cm)
    return area_cm2, (float(cx_cm), float(cy_cm)), (float(w_cm), float(h_cm))


def valid_object_geometry(area_cm2, w_cm, h_cm):
    """2x2 cm 물체에 맞는 면적/형상만 OBJ로 허용."""
    if not (OBJ_MIN_AREA_CM2 <= area_cm2 <= OBJ_MAX_AREA_CM2):
        return False

    short_side = max(min(w_cm, h_cm), 1e-6)
    long_side = max(w_cm, h_cm)
    aspect = long_side / short_side

    return (
        OBJ_MIN_SIDE_CM <= short_side <= OBJ_MAX_SIDE_CM
        and long_side <= OBJ_MAX_SIDE_CM
        and aspect <= OBJ_MAX_ASPECT_RATIO
    )


def valid_baseplate_geometry(area_cm2, w_cm, h_cm):
    """8.3x8.3 cm 분류통에 가까운 큰 사각형만 BASE로 허용."""
    if not (BASEPLATE_MIN_AREA_CM2 <= area_cm2 <= BASEPLATE_MAX_AREA_CM2):
        return False
    short_side = min(w_cm, h_cm)
    long_side = max(w_cm, h_cm)
    return (
        BASEPLATE_MIN_SIDE_CM <= short_side
        and long_side <= BASEPLATE_MAX_SIDE_CM
    )


def inside_same_color_baseplate(pos_cm, plate_center_cm):
    """분류통 내부/테두리에서 생긴 작은 색 조각을 새 물체로 재인식하지 않게 한다."""
    if plate_center_cm is None:
        return False
    half = BASEPLATE_HALF_SIZE_CM + BASEPLATE_IGNORE_MARGIN_CM
    return (
        abs(pos_cm[0] - plate_center_cm[0]) <= half
        and abs(pos_cm[1] - plate_center_cm[1]) <= half
    )


# =========================
# Robot init + GO wrapper
# =========================

ROBOT = {"inited": False, "portHandler": None, "packetHandler": None, "groupSyncWrite": None}

def robot_init_if_needed():

    if ROBOT["inited"]:

        return


    ROBOT["portHandler"] = arm.PortHandler(arm.DEVICENAME)
    ROBOT["packetHandler"] = arm.PacketHandler(arm.PROTOCOL_VERSION)

    if (not ROBOT["portHandler"].openPort()) or (not ROBOT["portHandler"].setBaudRate(arm.BAUDRATE)):
        raise RuntimeError("로봇 포트 연결/baudrate 설정 실패 (COM 포트 확인)")

    ROBOT["groupSyncWrite"] = arm.init_sync_write(ROBOT["portHandler"], ROBOT["packetHandler"])

    arm.setup_motors(ROBOT["packetHandler"], ROBOT["portHandler"])
    arm.go_home(ROBOT["packetHandler"], ROBOT["portHandler"])
    time.sleep(0.5)


    ROBOT["inited"] = True
    print("[ROBOT] init OK")

def robot_go(x_mm, y_mm, z_mm, phi_deg, elbow="down"):

    """    CLI의 go와 동일한 방식: send_ik_goal 사용.&#x20;    """

    robot_init_if_needed()

    return arm.send_ik_goal(
        ROBOT["packetHandler"],
        ROBOT["portHandler"],
        ROBOT["groupSyncWrite"],

        float(x_mm), float(y_mm), float(z_mm),
        elbow=elbow,
        phi_deg=float(phi_deg)
    )



def robot_grab():

    robot_init_if_needed()

    if hasattr(arm, "control_gripper"):
        arm.control_gripper(ROBOT["packetHandler"], ROBOT["portHandler"], close=True)

    else:
        raise RuntimeError("robotarm_4dof_IK_0929.py에 control_gripper가 없습니다.")



def robot_release():

    robot_init_if_needed()

    if hasattr(arm, "control_gripper"):
        arm.control_gripper(ROBOT["packetHandler"], ROBOT["portHandler"], close=False)

    else:
        raise RuntimeError("robotarm_4dof_IK_0929.py에 control_gripper가 없습니다.")



def robot_home():

    robot_init_if_needed()

    arm.go_home(ROBOT["packetHandler"], ROBOT["portHandler"])
    time.sleep(0.5)



def choose_pick_pose(x_mm, y_mm, z_mm):
    """PICK은 -45도를 최우선한다.
    중요: 먼저 travel_z를 고른 뒤 phi를 고르면, 높은 z에서 -45도가 안 된다는 이유로
    -30/-15로 넘어갈 수 있다. 여기서는 반대로 phi를 먼저 고정하고 가능한 travel_z를
    찾으므로, -45도가 어느 안전 높이에서든 가능하면 반드시 -45도를 사용한다.
    """
    for phi in PICK_PHI_CANDIDATES:
        for travel_z_mm in TRAVEL_Z_CANDIDATES_MM:
            try:
                # 0도로 해당 XY 안전높이에 진입 가능해야 함
                arm.inverse_kinematics(
                    x_mm, y_mm, travel_z_mm,
                    phi_deg=PHI_TRAVEL_DEG, elbow="down"
                )
                # 같은 안전높이에서 집기 각도로 회전 가능해야 함
                arm.inverse_kinematics(
                    x_mm, y_mm, travel_z_mm,
                    phi_deg=phi, elbow="down"
                )
                # 선택한 각도를 유지한 채 실제 집기 높이까지 내려갈 수 있어야 함
                arm.inverse_kinematics(
                    x_mm, y_mm, z_mm,
                    phi_deg=phi, elbow="down"
                )
                print(
                    f"[PICK POSE] ({x_mm:.1f}, {y_mm:.1f}) "
                    f"-> phi={phi:.1f}, travel_z={travel_z_mm:.1f}"
                )
                return phi, travel_z_mm
            except Exception:
                continue

    raise RuntimeError(
        f"집기 위치에서 가능한 자세가 없습니다: "
        f"({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f})"
    )


def choose_drop_pose(x_mm, y_mm, z_mm):
    """DROP은 충돌 회피를 위해 0도를 우선한다.

    집기는 -45도가 유리하지만, 놓기는 이미 물체를 쥔 상태이므로 같은 기준을 쓸 필요가 없다.
    0 -> -15 -> -30 순으로 시도하며 -45도는 통 가장자리 충돌 위험 때문에 제외한다.
    """
    for phi in DROP_PHI_CANDIDATES:
        for travel_z_mm in TRAVEL_Z_CANDIDATES_MM:
            try:
                arm.inverse_kinematics(
                    x_mm, y_mm, travel_z_mm,
                    phi_deg=PHI_TRAVEL_DEG, elbow="down"
                )
                arm.inverse_kinematics(
                    x_mm, y_mm, travel_z_mm,
                    phi_deg=phi, elbow="down"
                )
                arm.inverse_kinematics(
                    x_mm, y_mm, z_mm,
                    phi_deg=phi, elbow="down"
                )
                print(
                    f"[DROP POSE] ({x_mm:.1f}, {y_mm:.1f}) "
                    f"-> phi={phi:.1f}, travel_z={travel_z_mm:.1f}"
                )
                return phi, travel_z_mm
            except Exception:
                continue

    raise RuntimeError(
        f"놓기 위치에서 가능한 자세가 없습니다: "
        f"({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f})"
    )


def detect_baseplate_center_one_frame(frame, cameraMatrix, distCoeffs, H, color):
    """한 프레임에서 특정 색 BASE만 찾는다. OBJ/다른 색은 처리하지 않아 빠르다."""
    frame_undistorted = cv2.undistort(frame, cameraMatrix, distCoeffs)
    hsv = cv2.cvtColor(frame_undistorted, cv2.COLOR_BGR2HSV)

    mask_total = None
    for lower, upper in COLOR_RANGES[color]:
        mask = cv2.inRange(hsv, lower, upper)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        mask_total = mask if mask_total is None else cv2.bitwise_or(mask_total, mask)

    objects = find_objects_centers_rotated(mask_total, min_area=MIN_CONTOUR_AREA_PX)
    candidates = []

    for obj in objects:
        area_cm2, (x_cm, y_cm), (w_cm, h_cm) = contour_world_info(obj["contour"], H)

        # 작업영역 40 x 40 cm 밖이면 무조건 무시
        if not (0.0 <= x_cm <= 40.0 and 0.0 <= y_cm <= 40.0):
            print(
                f"({x_cm:.1f}, {y_cm:.1f}) cm -> ignored"
            )
            continue

        # 로봇 베이스 주변은 BASE 후보에서도 제외
        if EX_X_MIN <= x_cm <= EX_X_MAX and EX_Y_MIN <= y_cm <= EX_Y_MAX:
            continue
        
        if valid_baseplate_geometry(area_cm2, w_cm, h_cm):
            candidates.append((area_cm2, (x_cm, y_cm)))

    if not candidates:
        return None

    # 동일 색 BASE가 여럿 잡히면 가장 넓은 것을 사용
    _, center = max(candidates, key=lambda item: item[0])
    return center


def quick_recheck_baseplate(cap, cameraMatrix, distCoeffs, H, color):
    """PICK 후 DROP 직전에 해당 색 BASE만 짧게 재확인한다.

    전체 main 비전 루프/StableTracker를 다시 켜지 않는다.
    오래된 카메라 버퍼 프레임을 몇 장 버린 뒤, 서로 가까운 최신 검출 2회를 얻으면 즉시 반환한다.
    과거 baseplate 좌표로 fallback하지 않는다.
    """
    for _ in range(DROP_RECHECK_FLUSH_FRAMES):
        cap.read()

    t0 = time.time()
    last_center = None
    hits = 0

    while (time.time() - t0) < DROP_RECHECK_TIMEOUT_SEC:
        ret, frame = cap.read()
        if not ret:
            continue

        center = detect_baseplate_center_one_frame(
            frame, cameraMatrix, distCoeffs, H, color
        )

        if center is None:
            hits = 0
            last_center = None
            continue

        if last_center is not None and near_cm(center, last_center, DROP_RECHECK_EPS_CM):
            hits += 1
        else:
            hits = 1

        last_center = center

        if hits >= DROP_RECHECK_REQUIRED_HITS:
            print(
                f"[BASE RECHECK] {color}: "
                f"({center[0]:.2f}, {center[1]:.2f}) cm / hits={hits}"
            )
            return center

    raise RuntimeError(
        f"DROP 직전 {color} baseplate 최신 위치를 확인하지 못했습니다. "
        f"과거 좌표는 사용하지 않습니다."
    )


def return_object_to_pick(x_mm, y_mm, pick_travel_z, pick_phi):
    """PICK 후 DROP 준비가 실패하면 물체를 원래 위치에 되돌려 놓는다."""
    print("[SAFE RECOVERY] 최신 baseplate/DROP 자세 확보 실패 -> 물체를 원위치로 반환")

    # 현재는 pick XY / safe height / phi=0 상태다.
    robot_go(x_mm, y_mm, pick_travel_z, pick_phi, elbow="down")
    robot_go(x_mm, y_mm, Z_PICK_MM, pick_phi, elbow="down")
    robot_release()
    time.sleep(0.3)
    robot_go(x_mm, y_mm, pick_travel_z, pick_phi, elbow="down")
    robot_go(x_mm, y_mm, pick_travel_z, PHI_TRAVEL_DEG, elbow="down")


def pick_and_place_go_only(color, pick_xy_cm, cap, cameraMatrix, distCoeffs, H):
    # -------------------------------------------------
    # PICK
    # -------------------------------------------------
    x_mm, y_mm = vision_cm_to_robot_mm(pick_xy_cm[0], pick_xy_cm[1])

    # -45 -> -30 -> -15 -> 0 순서를 반드시 우선한다.
    # -45가 조금 낮은 travel_z에서 가능하면 -30으로 넘어가지 않고 -45를 사용한다.
    pick_phi, pick_travel_z = choose_pick_pose(x_mm, y_mm, Z_PICK_MM)

    print(
        f"[PICK] {color}: ({x_mm:.1f},{y_mm:.1f}) mm, "
        f"phi={pick_phi:.1f}, travel_z={pick_travel_z:.1f}"
    )

    # 1) 손목 0도로 물체 XY의 안전 높이까지 이동
    robot_go(x_mm, y_mm, pick_travel_z, PHI_TRAVEL_DEG, elbow="down")

    # 2) 안전 높이에서 선택된 집기 각도로 변경
    robot_go(x_mm, y_mm, pick_travel_z, pick_phi, elbow="down")

    # 3) 그 각도를 그대로 유지하여 하강
    robot_go(x_mm, y_mm, Z_PICK_MM, pick_phi, elbow="down")
    time.sleep(0.2)

    # 4) 집기
    robot_grab()
    time.sleep(0.8)

    # 5) -45/-30/... 각도를 유지한 채 먼저 안전 높이까지 상승
    #    물체를 잡은 직후 낮은 위치에서 0도로 펴지 않는다.
    robot_go(x_mm, y_mm, pick_travel_z, pick_phi, elbow="down")

    # 6) 충분히 올라온 뒤에만 0도로 복귀
    robot_go(x_mm, y_mm, pick_travel_z, PHI_TRAVEL_DEG, elbow="down")

    # -------------------------------------------------
    # BASEPLATE QUICK RECHECK
    # 로봇이 안전 높이에 정지한 이 순간에만 카메라를 잠깐 사용한다.
    # -------------------------------------------------
    try:
        drop_xy_cm = quick_recheck_baseplate(
            cap, cameraMatrix, distCoeffs, H, color
        )
        dx_mm, dy_mm = vision_cm_to_robot_mm(drop_xy_cm[0], drop_xy_cm[1])

        # -------------------------------------------------
        # DROP
        # -------------------------------------------------
        drop_phi, drop_travel_z = choose_drop_pose(dx_mm, dy_mm, Z_DROP_MM)
    except Exception:
        # 과거 baseplate 좌표로 가지 않는다.
        # 아직 pick 위치의 안전 높이에 있으므로 원래 자리에 반환 가능하다.
        return_object_to_pick(x_mm, y_mm, pick_travel_z, pick_phi)
        raise

    print(
        f"[DROP] {color}: latest base=({dx_mm:.1f},{dy_mm:.1f}) mm, "
        f"phi={drop_phi:.1f}, travel_z={drop_travel_z:.1f}"
    )

    # 7) 손목 0도로 최신 baseplate 중심의 안전 높이까지 이동
    robot_go(dx_mm, dy_mm, drop_travel_z, PHI_TRAVEL_DEG, elbow="down")

    # 8) 0도가 가능하면 그대로 사용. 안 될 때만 -15/-30으로 안전 높이에서 변경
    if abs(drop_phi - PHI_TRAVEL_DEG) > 1e-6:
        robot_go(dx_mm, dy_mm, drop_travel_z, drop_phi, elbow="down")

    # 9) 선택한 DROP 각도를 유지하면서 통 위까지 하강
    robot_go(dx_mm, dy_mm, Z_DROP_MM, drop_phi, elbow="down")

    # 10) 놓기
    robot_release()
    time.sleep(0.3)

    # 11) 놓은 각도를 유지한 채 먼저 상승
    robot_go(dx_mm, dy_mm, drop_travel_z, drop_phi, elbow="down")

    # 12) 충분히 상승한 뒤 0도로 복귀
    if abs(drop_phi - PHI_TRAVEL_DEG) > 1e-6:
        robot_go(dx_mm, dy_mm, drop_travel_z, PHI_TRAVEL_DEG, elbow="down")

    # 13) 초기 자세
    robot_home()



# =========================

# Main

# =========================

def main():

    if not os.path.exists("cameraMatrix.npy") or not os.path.exists("distCoeffs.npy"):

        print("[오류] cameraMatrix.npy 또는 distCoeffs.npy 파일이 없습니다.")
        return

    cameraMatrix = np.load("cameraMatrix.npy")
    distCoeffs = np.load("distCoeffs.npy")


    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)


    if not cap.isOpened():
        print("[오류] 웹캠을 열 수 없습니다.")
        return



    img_pts = None

    if os.path.exists("corner_pts.npy"):

        use_saved = input("기존에 저장된 모서리 좌표(corner_pts.npy)를 사용할까요? (y/n): ").strip().lower()

        if use_saved == "y":

            img_pts = np.load("corner_pts.npy")

            print("저장된 모서리 좌표를 로드했습니다.")



    if img_pts is None:

        img_pts = select_workspace_corners(cap, cameraMatrix, distCoeffs)

        if img_pts is None:

            print("모서리 선택이 취소되었습니다. 종료합니다.")

            cap.release()

            return



    H, _ = cv2.findHomography(img_pts, WORLD_PTS)

    print("\n[Homography H 행렬 변환 완료]")


    # 프로그램 시작 시 4DOF 로봇을 INITIAL_POSITIONS로 이동
    robot_init_if_needed()


    tracker = StableTracker()
    # 분류통은 고정되어 있으므로 한 번 안정적으로 검출된 중심을 기억한다.
    # 특정 프레임에서 파란 통 검출이 순간적으로 끊겨도 blue OBJ가 task에서 빠지지 않는다.

    print("\n비전 인식을 시작합니다.")
    print(" - 안정 조건: 동일 위치(±2cm) 3초 유지 시 pick 트리거 (동일 색 여러 개 동시 추적)")
    print(" - 종료: ESC, 코너 재설정: 'r'\n")


    busy = False
    cooldown_until = 0.0

    while True:

        ret, frame = cap.read()

        if not ret:

            print("프레임을 읽을 수 없습니다.")

            break

        now = time.time()
        frame_undistorted = cv2.undistort(frame, cameraMatrix, distCoeffs)
        hsv = cv2.cvtColor(frame_undistorted, cv2.COLOR_BGR2HSV)



        # ====== ADD: 로봇 동작 중에는 비전 인식/트래킹 자체를 중단 ======

        if busy:

            cv2.imshow("Pick & Place Workspace", frame_undistorted)

            key = cv2.waitKey(1) & 0xFF

            if key == 27:

                break

            elif key == ord('r') or key == ord('R'):

                img_pts = select_workspace_corners(cap, cameraMatrix, distCoeffs)

                if img_pts is not None:

                    H, _ = cv2.findHomography(img_pts, WORLD_PTS)

            continue

        # ================================================================

        detections_cm = {c: [] for c in COLOR_RANGES.keys()}
        baseplates_cm = {c: [] for c in COLOR_RANGES.keys()}

        for color_name, ranges in COLOR_RANGES.items():

            mask_total = None

            for lower, upper in ranges:
                mask = cv2.inRange(hsv, lower, upper)

                # 작은 노이즈 제거
                kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

                # 통 내부의 색 끊김/반사 영역 연결
                kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
                mask_total = mask if mask_total is None else cv2.bitwise_or(mask_total, mask)



            objects = find_objects_centers_rotated(mask_total, min_area=MIN_CONTOUR_AREA_PX)

            for obj in objects:

                box = obj["rotated_box"]

                contour = obj["contour"]

                area_cm2, (x_cm, y_cm), (w_cm, h_cm) = contour_world_info(contour, H)

                # 작업영역 40 x 40 cm 밖이면 무조건 무시
                if not (0.0 <= x_cm <= 40.0 and 0.0 <= y_cm <= 40.0):
                    continue

                # 로봇 베이스 주변은 검출 대상에서 제외
                if EX_X_MIN <= x_cm <= EX_X_MAX and EX_Y_MIN <= y_cm <= EX_Y_MAX:
                    continue



                is_baseplate = valid_baseplate_geometry(area_cm2, w_cm, h_cm)
                is_object = valid_object_geometry(area_cm2, w_cm, h_cm)

                if is_baseplate:
                    baseplates_cm[color_name].append((area_cm2, (x_cm, y_cm)))
                    label = f"BASE {color_name} {area_cm2:.1f}cm2"
                    draw_color = (0, 255, 255)
                elif is_object:
                    detections_cm[color_name].append((x_cm, y_cm))
                    label = (
                        f"OBJ {color_name} {area_cm2:.1f}cm2 "
                        f"({x_cm:.1f},{y_cm:.1f})cm"
                    )
                    draw_color = (255, 255, 255)
                else:
                    # 5 cm^2 초과의 작은 영역, 지나치게 긴 그리퍼 조각,
                    # 5~45 cm^2의 애매한 영역은 task 후보에서 제외한다.
                    label = f"IGNORE {color_name} {area_cm2:.1f}cm2"
                    draw_color = (128, 128, 128)


                cx, cy = obj["center"]

                cv2.drawContours(frame_undistorted, [box], 0, draw_color, 2)
                cv2.circle(frame_undistorted, (cx, cy), 5, (0, 0, 255), -1)

                cv2.putText(
                    frame_undistorted,
                    label,
                    (cx - 45, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    draw_color,
                    2
                )



        # 같은 색 baseplate가 여러 개면 현재 프레임에서 가장 넓은 것을 사용한다.
        # 과거 좌표를 기억하지 않는다. 플레이트가 움직일 수 있기 때문이다.
        baseplate_targets_cm = {}
        for color, candidates in baseplates_cm.items():
            if candidates:
                _, center = max(candidates, key=lambda item: item[0])
                baseplate_targets_cm[color] = center
            else:
                baseplate_targets_cm[color] = None

        # 이미 분류통 안에 놓인 물체나 통 표면의 작은 색 조각은
        # 다시 OBJ로 집지 않도록 같은 색 통 영역 내부 후보를 제거한다.
        for color in detections_cm.keys():
            plate_center = baseplate_targets_cm[color]
            detections_cm[color] = [
                p for p in detections_cm[color]
                if not inside_same_color_baseplate(p, plate_center)
            ]

        pts_int = img_pts.astype(np.int32)

        cv2.polylines(frame_undistorted, [pts_int], True, (0, 255, 0), 1)


        # 쿨다운 중에도 카메라/트래커는 갱신하되 task만 실행하지 않음

        stable_candidates = []

        for color in detections_cm.keys():

            # 해당 색 분류통이 없으면 그 색 물체는 아직 task 후보가 아님

            candidates = detections_cm[color] if baseplate_targets_cm[color] is not None else []

            stable_positions = tracker.update(color, candidates, now)

            for stable_pos in stable_positions:
                d = dist_cm(stable_pos)
                stable_candidates.append((d, color, stable_pos))


        if now < cooldown_until:

            remain = cooldown_until - now

            cv2.putText(
                frame_undistorted,
                f"COOLDOWN {remain:.1f}s",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2
            )

        elif stable_candidates:
            stable_candidates.sort(key=lambda x: x[0])
            _, chosen_color, chosen_pos = stable_candidates[0]
            chosen_drop_pos = baseplate_targets_cm[chosen_color]

            busy = True

            print(
                f"\n[TRIGGER] {chosen_color} object=({chosen_pos[0]:.1f},{chosen_pos[1]:.1f}) cm, "
                f"baseplate(initial)=({chosen_drop_pos[0]:.1f},{chosen_drop_pos[1]:.1f}) cm"
            )

            task_started = time.time()
            task_success = False

            try:
                pick_and_place_go_only(
                    chosen_color, chosen_pos, cap, cameraMatrix, distCoeffs, H
                )
                task_success = True
                print(f"[DONE] 1 cycle 완료. {CYCLE_COOLDOWN_SEC:.1f}초 후 다음 후보 확인.")
            except Exception as e:
                print(f"[오류] 로봇 동작 실패: {e}")

            task_elapsed = time.time() - task_started
            tracker.compensate_pause(task_elapsed)

            if task_success:
                # 방금 집은 track만 삭제. 같은 색의 다른 물체와 다른 색 물체의
                # 안정 상태는 유지하므로 처음부터 다시 3초를 기다리지 않는다.
                tracker.remove_near(chosen_color, chosen_pos)

            cooldown_until = time.time() + CYCLE_COOLDOWN_SEC
            busy = False



        cv2.imshow("Pick & Place Workspace (GO only)", frame_undistorted)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break

        elif key in (ord('r'), ord('R')):
            img_pts = select_workspace_corners(cap, cameraMatrix, distCoeffs)
            if img_pts is not None:
                H, _ = cv2.findHomography(img_pts, WORLD_PTS)

    cap.release()
    cv2.destroyAllWindows()



if __name__ == "__main__":

    main()