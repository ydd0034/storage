from dynamixel_sdk import *
import math
import time

# ============================================================
# 0. AX-12A / PORT
# ============================================================

ADDR_TORQUE_ENABLE     = 24
ADDR_GOAL_POSITION     = 30
ADDR_MOVING_SPEED      = 32
ADDR_TORQUE_LIMIT      = 34
ADDR_PRESENT_POSITION  = 36

PROTOCOL_VERSION = 1.0
BAUDRATE = 1000000
DEVICENAME = "COM5"

DXL_IDS = [1, 2, 3, 4, 5, 6]
IK_IDS  = [1, 2, 3, 4]

# "안전한 시작 자세"일 뿐, 기구학적 0도는 아님.
INITIAL_POSITIONS = [512, 239, 717, 754, 512, 550]

SAFE_SPEED = 50
MAX_TORQUE_VAL = 800
GRIPPER_CLOSE_POS = 492

# ============================================================
# 1. ROBOT GEOMETRY [mm]
#    z=0은 ID2 회전축 높이
# ============================================================

BASE_X = 200.0
BASE_Y = 0.0
BASE_Z = 0.0

A  = 70.0
B  = 140.0
L2 = 190.0
L3 = 160.0

L1 = math.hypot(A, B)
BETA = math.atan2(B, A)

# ============================================================
# 2. COMMAND COORDINATE FRAME
#
# 입력 명령:
#   x : left(-) / right(+)
#   y : front(+)
#   z : up(+), ID2 회전축 높이 = 0
#
# IK 내부:
#   forward : 로봇 정면 방향
#   right   : 로봇 오른쪽 방향
#   height  : 위 방향
#
# 즉 현재 입력계에서는 right = +x
# 이 값은 "좌표축 정의"이며 모터 방향(SERVO_SIGN)과 별개임에 유의
# ============================================================

CMD_X_TO_RIGHT_SIGN = +1.0

# ============================================================
# 3. AX-12A ANGLE CONVERSION
#
# q_i = 0 deg <-> AX position 512
# 기구학적 영점도 실제 조립에서 512로 맞췄다고 가정.
# ============================================================

ZERO_POSITION = 512
AX_MIN = 0
AX_MAX = 1023
COUNT_PER_RAD = 1023.0 / math.radians(300.0)
# 1라디안 당 다이나믹셀 위치값이 몇 칸 변하는지

# +1 : AX position 증가 == 수학적 q 증가
# -1 : AX position 증가 == 수학적 q 감소
SERVO_SIGN = {
    1: -1,
    2: -1,
    3: -1,
    4: -1,
}

# ============================================================
# 4. SAFETY
# ============================================================

Z_MIN = -100.0
Z_MAX =  300.0
R_MIN =   60.0
R_MAX =  480.0
PHI_MIN = -120.0
PHI_MAX =   80.0

# ============================================================
# 5. COORDINATE CONVERSION
# ============================================================
'''
def command_to_robot(x, y, z):
    """사용자 명령 좌표 -> 로봇 내부 좌표."""
    forward = y
    right = CMD_X_TO_RIGHT_SIGN * x
    height = z
    return forward, right, height'''

def command_to_robot(x, y, z):
    x_local = x - BASE_X
    y_local = y - BASE_Y
    z_local = z - BASE_Z

    forward = y_local
    right = CMD_X_TO_RIGHT_SIGN * x_local
    height = z_local

    return forward, right, height

'''
def robot_to_command(forward, right, height):
    """로봇 내부 좌표 -> 사용자 명령 좌표."""
    x = right / CMD_X_TO_RIGHT_SIGN
    y = forward
    z = height
    return x, y, z'''

def robot_to_command(forward, right, height):
    x = right / CMD_X_TO_RIGHT_SIGN + BASE_X
    y = forward + BASE_Y
    z = height + BASE_Z
    return x, y, z


# ============================================================
# 6. JOINT <-> AX POSITION
# ============================================================

def joint_to_ax(dxl_id, q_rad):
    pos = ZERO_POSITION + SERVO_SIGN[dxl_id] * q_rad * COUNT_PER_RAD
    pos = int(round(pos))

    if not (AX_MIN <= pos <= AX_MAX):
        raise ValueError(
            f"ID{dxl_id}: AX range 초과 "
            f"(q={math.degrees(q_rad):.2f} deg, pos={pos})"
        )
    return pos


def ax_to_joint(dxl_id, pos):
    return (pos - ZERO_POSITION) / (SERVO_SIGN[dxl_id] * COUNT_PER_RAD)


# ============================================================
# 7. FORWARD KINEMATICS
#
# 아주 중요:
# IK 결과를 다시 FK에 넣어서 목표 XYZ와 일치하는지 수학적으로 검사.
# ============================================================

def forward_kinematics(q1, q2, q3, q4):
    """반환: command frame의 (x, y, z, phi_deg)"""

    phi = q2 + q3 + q4

    # ID2 기준 수직 평면에서 radial distance / height
    R = (
        A * math.cos(q2)
        - B * math.sin(q2)
        + L2 * math.cos(q2 + q3)
        + L3 * math.cos(phi)
    )

    height = (
        A * math.sin(q2)
        + B * math.cos(q2)
        + L2 * math.sin(q2 + q3)
        + L3 * math.sin(phi)
    )

    forward = R * math.cos(q1)
    right   = R * math.sin(q1)

    x, y, z = robot_to_command(forward, right, height)
    return x, y, z, math.degrees(phi)


# ============================================================
# 8. IK CORE
# ============================================================

def check_target(x, y, z, phi_deg):
    forward, right, _ = command_to_robot(x, y, z) # _ : command_to_robot로 반환한 3번째 값을 버림
    R = math.hypot(forward, right)

    if not (Z_MIN <= z <= Z_MAX):
        raise ValueError(f"z={z:.1f} out of range [{Z_MIN}, {Z_MAX}]")

    if not (R_MIN <= R <= R_MAX):
        raise ValueError(f"R={R:.1f} out of range [{R_MIN}, {R_MAX}]")

    if not (PHI_MIN <= phi_deg <= PHI_MAX):
        raise ValueError(
            f"phi={phi_deg:.1f} out of range [{PHI_MIN}, {PHI_MAX}]"
        )


def inverse_kinematics(x, y, z, phi_deg=0.0, elbow="down"):
    """
    입력 좌표:
        x : left(-), right(+)
        y : front(+)
        z : ID2 기준 높이. 
        phi_deg : tool pitch.
                  +phi = tool tip이 위로 올라가는 방향.

    목표 XYZ를 고정한 채 phi를 바꾸면
    ID2/3/4가 함께 바뀌어 XYZ를 보상한다.
    """

    check_target(x, y, z, phi_deg)

    forward, right, height = command_to_robot(x, y, z)

    R = math.hypot(forward, right)
    q1 = 0.0 if R < 1e-12 else math.atan2(right, forward)

    phi = math.radians(phi_deg)

    # End-effector가 아니라 ID4(wrist axis)의 목표 위치
    Rw = R - L3 * math.cos(phi)
    Yw = height - L3 * math.sin(phi)

    D = (
        Rw**2 + Yw**2 - L1**2 - L2**2
    ) / (2.0 * L1 * L2)

    if D < -1.0 - 1e-9 or D > 1.0 + 1e-9:
        raise ValueError(
            f"도달 불가: D={D:.6f}, wrist=(R={Rw:.1f}, H={Yw:.1f})"
        )

    D = max(-1.0, min(1.0, D))
    s = math.sqrt(max(0.0, 1.0 - D * D)) # sin(theta3)의 크기

    if elbow == "down":
        theta3 = math.atan2(-s, D)
    elif elbow == "up":
        theta3 = math.atan2(+s, D)
    else:
        raise ValueError("elbow는 'down' 또는 'up'")

    theta2 = (
        math.atan2(Yw, Rw)
        - math.atan2(
            L2 * math.sin(theta3),
            L1 + L2 * math.cos(theta3)
        )
    )

    # theta2=q2+beta, theta3=q3-beta
    q2 = theta2 - BETA
    q3 = theta3 + BETA

    # phi = q2 + q3 + q4
    q4 = phi - q2 - q3

    q = {1: q1, 2: q2, 3: q3, 4: q4}
    ax = {i: joint_to_ax(i, q[i]) for i in IK_IDS}

    # -----------------------------
    # 수학적 IK -> FK 자체 검증
    # -----------------------------
    fx, fy, fz, fphi = forward_kinematics(q1, q2, q3, q4)

    err_xyz = math.sqrt(
        (fx - x)**2 + (fy - y)**2 + (fz - z)**2
    )
    err_phi = abs(fphi - phi_deg)

    if err_xyz > 1e-5 or err_phi > 1e-5:
        raise RuntimeError(
            "IK/FK 내부 검증 실패: "
            f"xyz_err={err_xyz:.6f} mm, phi_err={err_phi:.6f} deg"
        )

    return {
        "target": {"x": x, "y": y, "z": z, "phi": phi_deg},
        "joint_rad": q,
        "joint_deg": {i: math.degrees(q[i]) for i in IK_IDS},
        "ax_position": ax,
        "debug": {
            "R": R,
            "Rw": Rw,
            "Yw": Yw,
            "D": D,
            "fk": (fx, fy, fz, fphi),
            "xyz_error_mm": err_xyz,
            "phi_error_deg": err_phi,
        }
    }


# ============================================================
# 9. DYNAMIXEL HELPERS
# ============================================================

def safe_read_position(packetHandler, portHandler, dxl_id):
    pos, comm_result, error = packetHandler.read2ByteTxRx(
        portHandler, dxl_id, ADDR_PRESENT_POSITION
    )

    if comm_result != COMM_SUCCESS:
        print(
            f"[WARN] ID{dxl_id} read failed: "
            f"{packetHandler.getTxRxResult(comm_result)}"
        )
        return None

    if error != 0:
        print(
            f"[WARN] ID{dxl_id} packet error: "
            f"{packetHandler.getRxPacketError(error)}"
        )
        return None

    return pos



def wait_until_reach(packetHandler, portHandler, goals,
                     timeout=5.0, pos_tol=8):
    """
    ID1~4가 목표 AX position 근처에 실제로 도달할 때까지(최대5초) 기다린다.
    pos_tol=8 count는 약 2.35 deg에 해당.
    """
    t0 = time.time()

    while time.time() - t0 < timeout:
        ok = True

        for dxl_id in IK_IDS:
            p = safe_read_position(packetHandler, portHandler, dxl_id)

            if p is None:
                ok = False
                break

            if abs(int(goals[dxl_id]) - int(p)) > pos_tol:
                ok = False
                break

        if ok:
            return True

        time.sleep(0.05)

    return False


def setup_motors(packetHandler, portHandler):
    for dxl_id in DXL_IDS:
        packetHandler.write1ByteTxRx(
            portHandler, dxl_id, ADDR_TORQUE_ENABLE, 1
        )
        packetHandler.write2ByteTxRx(
            portHandler, dxl_id, ADDR_MOVING_SPEED, SAFE_SPEED
        )
        packetHandler.write2ByteTxRx(
            portHandler, dxl_id, ADDR_TORQUE_LIMIT, MAX_TORQUE_VAL
        )


def go_home(packetHandler, portHandler):
    for dxl_id, target in zip(DXL_IDS, INITIAL_POSITIONS):
        packetHandler.write2ByteTxRx(
            portHandler, dxl_id, ADDR_GOAL_POSITION, int(target)
        )
    print("[HOME] safe home goal sent")


def init_sync_write(portHandler, packetHandler):
    # ID 데이터 묶어서 한 번에 보냄
    return GroupSyncWrite(
        portHandler, packetHandler, ADDR_GOAL_POSITION, 2
    )


def send_sync_positions(groupSyncWrite, goals):
    groupSyncWrite.clearParam()

    for dxl_id, pos in goals.items():
        param = [
            DXL_LOBYTE(int(pos)),
            DXL_HIBYTE(int(pos))
        ]

        if not groupSyncWrite.addParam(dxl_id, param):
            raise RuntimeError(f"SyncWrite addParam failed: ID{dxl_id}")

    comm_result = groupSyncWrite.txPacket()

    if comm_result != COMM_SUCCESS:
        raise RuntimeError("GroupSyncWrite txPacket failed")


def emergency_stop(packetHandler, portHandler):
    for dxl_id in DXL_IDS:
        packetHandler.write1ByteTxRx(
            portHandler, dxl_id, ADDR_TORQUE_ENABLE, 0
        )
    portHandler.closePort()
    print("EMERGENCY STOP: torque OFF + port closed")


# ============================================================
# 10. SIGN DIAGNOSTIC
#
# 모터값을 직접 +delta count 움직였다가 원래 위치로 되돌린다.
# SERVO_SIGN을 전혀 사용하지 않는 RAW 검사이므로
# 실제 장착 방향 판정에 사용 가능.
# ============================================================

POSITIVE_DIRECTION_TEXT = {
    1: "q1+ : 팔이 로봇의 +right 방향으로 yaw",
    2: "q2+ : ID3(팔꿈치)가 위로 올라감",
    3: "q3+ : ID4가 ID3 기준으로 위로 올라감",
    4: "q4+ : 손목 기준 tool tip이 위로 올라감",
}


def raw_sign_test(packetHandler, portHandler, dxl_id, delta_counts=12):
    if dxl_id not in IK_IDS:
        raise ValueError("sign test는 ID1~4만 가능")

    current = safe_read_position(packetHandler, portHandler, dxl_id)

    if current is None:
        raise RuntimeError("현재 위치를 읽지 못했습니다.")

    test_pos = current + int(delta_counts)

    if not (AX_MIN <= test_pos <= AX_MAX):
        raise ValueError("테스트 위치가 AX 범위를 벗어납니다.")

    print()
    print(f"[RAW TEST] ID{dxl_id}")
    print(f"  Present AX : {current}")
    print(f"  AX +{delta_counts} -> {test_pos}")
    print(f"  수학적 +q 방향 기준: {POSITIVE_DIRECTION_TEXT[dxl_id]}")
    print()
    print("관찰법:")
    print("  AX 값을 증가시켰을 때 위의 +q 방향으로 움직이면 SERVO_SIGN=+1")
    print("  반대로 움직이면 SERVO_SIGN=-1")

    packetHandler.write2ByteTxRx(portHandler, dxl_id, ADDR_GOAL_POSITION, test_pos)
    time.sleep(1.0)

    packetHandler.write2ByteTxRx(portHandler, dxl_id, ADDR_GOAL_POSITION, current)
    time.sleep(1.0)

    print(f"[RAW TEST] ID{dxl_id} 원위치 복귀 명령 완료")


# ============================================================
# 11. CURRENT POSE ESTIMATION
#
# 현재 SERVO_SIGN 설정이 맞다는 전제에서
# AX encoder -> q : 모터의 현재 각도 -> FK로 현재 XYZ/phi를 추정.
# ============================================================

def read_current_pose(packetHandler, portHandler):
    positions = {}

    for dxl_id in IK_IDS:
        p = safe_read_position(packetHandler, portHandler, dxl_id)
        if p is None:
            raise RuntimeError(f"ID{dxl_id} position read failed")
        positions[dxl_id] = p

    q = {
        i: ax_to_joint(i, positions[i])
        for i in IK_IDS
    } # 모터의 현재 각도 구함

    x, y, z, phi = forward_kinematics(q[1], q[2], q[3], q[4])

    return {
        "ax": positions,
        "joint_deg": {
            i: math.degrees(q[i])
            for i in IK_IDS
        },
        "pose": {
            "x": x,
            "y": y,
            "z": z,
            "phi": phi
        }
    }


# ============================================================
# 12. RESULT PRINT
# ============================================================

def print_ik_result(res):
    t = res["target"]
    d = res["debug"]

    print("\n========== IK RESULT ==========")
    print(
        f"Target: x={t['x']:.2f}, y={t['y']:.2f}, "
        f"z={t['z']:.2f}, phi={t['phi']:.2f}"
    )

    print("\nJoint angles [deg]")
    for i in IK_IDS:
        print(f"ID{i}: {res['joint_deg'][i]: .3f}")

    print("\nAX goal")
    for i in IK_IDS:
        print(f"ID{i}: {res['ax_position'][i]}")

    fx, fy, fz, fphi = d["fk"]
    print("\nFK CHECK")
    print(
        f"FK: x={fx:.3f}, y={fy:.3f}, "
        f"z={fz:.3f}, phi={fphi:.3f}"
    )
    print(
        f"xyz error={d['xyz_error_mm']:.9f} mm, "
        f"phi error={d['phi_error_deg']:.9f} deg"
    )


# ============================================================
# 13. SINGLE CARTESIAN GOAL
# ============================================================

def send_ik_goal(packetHandler, portHandler, groupSyncWrite, x, y, z, elbow="down", phi_deg=0.0):
   
    res = inverse_kinematics(x, y, z, phi_deg=phi_deg, elbow=elbow)

    print_ik_result(res)
    send_sync_positions(groupSyncWrite, res["ax_position"])

    reached = wait_until_reach(
        packetHandler,
        portHandler,
        res["ax_position"],
        timeout=5.0,
        pos_tol=8
    )

    actual = read_current_pose(packetHandler, portHandler)

    print("\n--- ACTUAL AFTER GO ---")
    print(f"AX: {actual['ax']}")
    print(
        "Pose: "
        f"x={actual['pose']['x']:.2f}, "
        f"y={actual['pose']['y']:.2f}, "
        f"z={actual['pose']['z']:.2f}, "
        f"phi={actual['pose']['phi']:.2f}"
    )

    if reached:
        print("[OK] ID1~4 reached goal tolerance.")
    else:
        print("[WARN] 목표값에 충분히 도달하지 못했습니다.")
        print("       부하, 토크, 속도 또는 기계적 간섭을 확인하세요.")

    return res, reached, actual


# ============================================================
# 14. GRIPPER
# ============================================================

def control_gripper(packetHandler, portHandler, close=True):
    target = (
        GRIPPER_CLOSE_POS
        if close
        else INITIAL_POSITIONS[5]
    )

    packetHandler.write2ByteTxRx(portHandler, 6, ADDR_GOAL_POSITION, target)

    print(f"[GRIPPER] {'CLOSE' if close else 'OPEN'} -> {target}")

# ============================================================
# 15. MAIN
# ============================================================

if __name__ == "__main__":

    print(
        f"[GEOM] L1={L1:.3f} mm, "
        f"beta={math.degrees(BETA):.3f} deg"
    )

    print(
        "[FRAME] command: "
        "x=left(-)/right(+), y=front(+), "
        "z=up(+), ID2 height=0"
    )

    print(f"[SERVO_SIGN] {SERVO_SIGN}")

    portHandler = PortHandler(DEVICENAME)
    packetHandler = PacketHandler(PROTOCOL_VERSION)

    if (not portHandler.openPort() or not portHandler.setBaudRate(BAUDRATE)):
        print("포트 연결 또는 보드레이트 설정 실패!")
        quit()

    groupSyncWrite = init_sync_write(portHandler, packetHandler)

    setup_motors(packetHandler, portHandler)
    go_home(packetHandler, portHandler)

    try:
        while True:
            print("\n명령:")
            print("  test ID [delta]      : raw AX+ 방향 검사")
            print("                         예) test 2 12")
            print("  sign ID +/-1         : 런타임 SERVO_SIGN 변경")
            print("                         예) sign 2 -1")
            print("  pose                  : 현재 encoder 기반 XYZ/phi 추정")
            print("  go x y z elbow phi    : 단일 IK 목표")
            print("                         예) go 0 150 -100 down 0")
            print("  grab / rele")
            print("  q                     : emergency stop")

            s = input("> ").strip()

            if not s:
                continue

            if s.lower() == "q":
                emergency_stop(
                    packetHandler,
                    portHandler
                )
                break

            parts = s.split()
            cmd = parts[0].lower()

            try:
                if cmd == "test":
                    dxl_id = int(parts[1])
                    delta = (
                        int(parts[2])
                        if len(parts) >= 3
                        else 12
                    )
                    raw_sign_test(packetHandler, portHandler, dxl_id, delta)

                elif cmd == "sign":
                    dxl_id = int(parts[1])
                    sign = int(parts[2])

                    if dxl_id not in IK_IDS:
                        raise ValueError("ID1~4만 설정 가능")
                    if sign not in (-1, +1):
                        raise ValueError("sign은 +1 또는 -1")

                    SERVO_SIGN[dxl_id] = sign
                    print(f"[SERVO_SIGN] {SERVO_SIGN}")

                elif cmd == "pose":
                    cur = read_current_pose(packetHandler, portHandler)

                    print("\n--- CURRENT ESTIMATE ---")
                    print(f"AX: {cur['ax']}")
                    print(f"Joint deg: {cur['joint_deg']}")
                    print(
                        "Pose: "
                        f"x={cur['pose']['x']:.2f}, "
                        f"y={cur['pose']['y']:.2f}, "
                        f"z={cur['pose']['z']:.2f}, "
                        f"phi={cur['pose']['phi']:.2f}"
                    )

                elif cmd == "go":
                    if len(parts) != 6:
                        raise ValueError(
                            "예: go 0 150 -100 down 0"
                        )

                    x = float(parts[1])
                    y = float(parts[2])
                    z = float(parts[3])
                    elbow = parts[4].lower()
                    phi = float(parts[5])

                    res, reached, actual = send_ik_goal(
                        packetHandler,
                        portHandler,
                        groupSyncWrite,
                        x, y, z,
                        elbow=elbow,
                        phi_deg=phi
                    )

                elif cmd == "grab":
                    control_gripper(packetHandler, portHandler, close=True)

                elif cmd == "rele":
                    control_gripper(packetHandler, portHandler, close=False)

                else:
                    print("알 수 없는 명령입니다.")

            except Exception as e:
                print(f"[ERROR] {e}")

    except KeyboardInterrupt:
        emergency_stop(packetHandler, portHandler)