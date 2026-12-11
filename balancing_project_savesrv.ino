// fixing_code3_csv_autocal.ino
// *** 3RPS Ball Balancer Code (PD) + CSV Logger + Auto Center Calib ***
// --------------------------------------------------

#include <AccelStepper.h>
#include <InverseKinematics.h>
#include <stdint.h>
#include <TouchScreen.h>
#include <math.h>

Machine machine(2, 3.125, 1.75, 3.669291339);
TouchScreen ts = TouchScreen(A1, A0, A3, A2, 0);

// Stepper motors (STEP, DIR)
AccelStepper stepperA(AccelStepper::DRIVER, 1, 2);
AccelStepper stepperB(AccelStepper::DRIVER, 3, 4);
AccelStepper stepperC(AccelStepper::DRIVER, 5, 6);

int pos[3];
int ENA = 0;
double angOrig = 206.662752199;

// =================================================================
// ⚙️ [반응성 튜닝 매개변수 모음 - 이곳의 값을 변경하세요]
// =================================================================
double kp = 2.5E-4;     // P
double ki = 0.0;        // I (미사용)
double kd = 6.0E-3;     // D

double ks = 8.0;        // speed gain
double maxTilt = 0.09;  // max platform tilt command
// =================================================================

double speed[3] = {0, 0, 0}, speedPrev[3];

// Touch center offsets (raw units) - 부팅 시 자동으로 덮어씀
double Xoffset = 520;
double Yoffset = 533;

double error[2] = {0, 0}, errorPrev[2] = {0, 0}, deriv[2] = {0, 0}, out[2] = {0, 0};

double angToStep = 3200.0 / 360.0;
bool detected = 0;

// ---------- CSV logging ----------
static bool headerPrinted = false;
static uint32_t logCounter = 0;
const uint32_t LOG_EVERY_N = 5;  // 5주기마다 로깅 (제어 주기 지연 방지)

static int16_t last_px = 0, last_py = 0, last_pz = 0;
static double spX = 0, spY = 0;


// =======================================================
// Auto Center Calibration (Median)
// =======================================================

int medianOf(int *arr, int n) {
  // 삽입정렬(작은 n에 충분히 빠름)
  for (int i = 1; i < n; i++) {
    int key = arr[i];
    int j = i - 1;
    while (j >= 0 && arr[j] > key) {
      arr[j + 1] = arr[j];
      j--;
    }
    arr[j + 1] = key;
  }
  return arr[n / 2];
}

bool readValidTouch(int &x, int &y, int &z) {
  TSPoint p = ts.getPoint();
  // TouchScreen 라이브러리 사용 후 INPUT 복구
  pinMode(A1, INPUT);
  pinMode(A0, INPUT);
  pinMode(A3, INPUT);
  pinMode(A2, INPUT);

  if (p.z > 80 && p.z < 950 && p.x > 100) {
    x = p.x;
    y = p.y;
    z = p.z;
    return true;
  }
  return false;
}

bool calibrateCenterOffsets(unsigned long duration_ms = 3000) {
  const int NMAX = 101;           // 최대 샘플 수(홀수 권장)
  const unsigned long dt = 20;    // 20ms마다 샘플

  static int xs[NMAX];
  static int ys[NMAX];
  static int xcopy[NMAX];
  static int ycopy[NMAX];

  int n = 0;

  Serial.println("CENTER CALIB: 공을 중앙 표식에 올려두세요 (3초)...");
  unsigned long t0 = millis();
  unsigned long last = 0;

  while (millis() - t0 < duration_ms) {
    if (millis() - last < dt) continue;
    last = millis();

    int x, y, z;
    if (readValidTouch(x, y, z)) {
      if (n < NMAX) {
        xs[n] = x;
        ys[n] = y;
        n++;
      }
    }
  }

  if (n < 15) {
    Serial.print("CENTER CALIB FAIL: valid samples = ");
    Serial.println(n);
    Serial.println("-> 공이 충분히 눌리는지(z), 배선/접촉을 확인하세요.");
    return false;
  }

  for (int i = 0; i < n; i++) {
    xcopy[i] = xs[i];
    ycopy[i] = ys[i];
  }

  int Xmed = medianOf(xcopy, n);
  int Ymed = medianOf(ycopy, n);

  Xoffset = Xmed;
  Yoffset = Ymed;

  Serial.print("CENTER CALIB OK: Xoffset=");
  Serial.print(Xoffset);
  Serial.print("  Yoffset=");
  Serial.println(Yoffset);
  return true;
}


// =======================================================
// CSV logger
// =======================================================

void printHeaderOnce() {
  if (headerPrinted) return;
  headerPrinted = true;
  Serial.println(
    "t_ms,detected,px,py,pz,"
    "spx,spy,rawErrX,rawErrY,err0,err1,der0,der1,out0,out1,"
    "Xoffset,Yoffset,"
    "posA,posB,posC,curA,curB,curC,spdA,spdB,spdC"
  );
}

void logCSV(uint32_t t_ms, double rawErrX, double rawErrY) {
  if ((logCounter++ % LOG_EVERY_N) != 0) return;

  printHeaderOnce();

  long curA = stepperA.currentPosition();
  long curB = stepperB.currentPosition();
  long curC = stepperC.currentPosition();

  Serial.print(t_ms); Serial.print(",");
  Serial.print((int)detected); Serial.print(",");
  Serial.print(last_px); Serial.print(",");
  Serial.print(last_py); Serial.print(",");
  Serial.print(last_pz); Serial.print(",");

  Serial.print(spX, 3); Serial.print(",");
  Serial.print(spY, 3); Serial.print(",");

  Serial.print(rawErrX, 3); Serial.print(",");
  Serial.print(rawErrY, 3); Serial.print(",");

  Serial.print(error[0], 3); Serial.print(",");
  Serial.print(error[1], 3); Serial.print(",");

  Serial.print(deriv[0], 3); Serial.print(",");
  Serial.print(deriv[1], 3); Serial.print(",");

  Serial.print(out[0], 6); Serial.print(",");
  Serial.print(out[1], 6); Serial.print(",");

  Serial.print(Xoffset); Serial.print(",");
  Serial.print(Yoffset); Serial.print(",");

  Serial.print(pos[0]); Serial.print(",");
  Serial.print(pos[1]); Serial.print(",");
  Serial.print(pos[2]); Serial.print(",");

  Serial.print(curA); Serial.print(",");
  Serial.print(curB); Serial.print(",");
  Serial.print(curC); Serial.print(",");

  Serial.print(speed[0], 2); Serial.print(",");
  Serial.print(speed[1], 2); Serial.print(",");
  Serial.print(speed[2], 2);

  Serial.println();
}


// =======================================================
// Motion & Control
// =======================================================

void moveTo(double hz, double nx, double ny) {
  if (detected) {
    for (int i = 0; i < 3; i++) {
      pos[i] = round((angOrig - machine.theta(i, hz, nx, ny)) * angToStep);
    }

    stepperA.setMaxSpeed(speed[0]);
    stepperB.setMaxSpeed(speed[1]);
    stepperC.setMaxSpeed(speed[2]);

    stepperA.setAcceleration(speed[0] * 12);
    stepperB.setAcceleration(speed[1] * 12);
    stepperC.setAcceleration(speed[2] * 12);

    stepperA.moveTo(pos[0]);
    stepperB.moveTo(pos[1]);
    stepperC.moveTo(pos[2]);

    stepperA.run();
    stepperB.run();
    stepperC.run();
  } else {
    for (int i = 0; i < 3; i++) {
      pos[i] = round((angOrig - machine.theta(i, hz, 0, 0)) * angToStep);
    }

    stepperA.setMaxSpeed(300);
    stepperB.setMaxSpeed(300);
    stepperC.setMaxSpeed(300);

    stepperA.setAcceleration(1000);
    stepperB.setAcceleration(1000);
    stepperC.setAcceleration(1000);

    stepperA.moveTo(pos[0]);
    stepperB.moveTo(pos[1]);
    stepperC.moveTo(pos[2]);

    stepperA.run();
    stepperB.run();
    stepperC.run();
  }
}

void PID(double setpointX, double setpointY) {
  spX = setpointX;
  spY = setpointY;

  TSPoint p = ts.getPoint();
  last_px = p.x;
  last_py = p.y;
  last_pz = p.z;

  pinMode(A1, INPUT);
  pinMode(A0, INPUT);
  pinMode(A3, INPUT);
  pinMode(A2, INPUT);

  double rawErrX = 0.0;
  double rawErrY = 0.0;

  if (p.z > 80 && p.z < 950 && p.x > 100) {
    detected = 1;

    errorPrev[0] = error[0];
    errorPrev[1] = error[1];

    rawErrX = (p.x - Xoffset - setpointX);
    rawErrY = (p.y - Yoffset - setpointY);

    if (abs(rawErrX) < 6.0) rawErrX = 0;
    if (abs(rawErrY) < 6.0) rawErrY = 0;

    // axis mapping
    error[0] = -rawErrY;
    error[1] = -rawErrX;

    // PD
    for (int i = 0; i < 2; i++) {
      double dRaw = error[i] - errorPrev[i];
      dRaw = constrain(dRaw, -35.0, 35.0);
      deriv[i] = deriv[i] * 0.7 + dRaw * 0.3;

      out[i] = kp * error[i] + kd * deriv[i];
      out[i] = constrain(out[i], -maxTilt, maxTilt);
    }

    long curPos[3] = {
      stepperA.currentPosition(),
      stepperB.currentPosition(),
      stepperC.currentPosition()
    };

    for (int i = 0; i < 3; i++) {
      speedPrev[i] = speed[i];
      speed[i] = abs(curPos[i] - pos[i]) * ks;

      if (error[0] == 0 && error[1] == 0) speed[i] = 0;

      speed[i] = constrain(speed[i], speedPrev[i] - 110, speedPrev[i] + 110);
      speed[i] = constrain(speed[i], 50, 550);
    }
  } else {
    detected = 0;
    out[0] = 0;
    out[1] = 0;
  }

  // 20ms control window
  uint32_t t0 = millis();
  while (millis() - t0 < 20) {
    moveTo(4.25, out[0], out[1]);
  }

  logCSV(millis(), rawErrX, rawErrY);
}


// =======================================================
// Arduino entry points
// =======================================================

void setup() {
  Serial.begin(250000);
  delay(200);

  pinMode(ENA, OUTPUT);

  // (1) 캘리브레이션 동안 드라이버 OFF: 노이즈/드리프트 감소
  digitalWrite(ENA, HIGH);
  delay(200);

  // (2) 자동 센터 캘리브레이션
  bool ok = calibrateCenterOffsets(3000);
  if (!ok) {
    Serial.println("CENTER CALIB FAILED -> fallback to previous Xoffset/Yoffset");
  }

  // (3) 드라이버 ON
  delay(200);
  digitalWrite(ENA, LOW);

  // (4) 초기 자세로
  detected = 0;
  moveTo(4.25, 0, 0);
}

void loop() {
  PID(0, 0); // center hold
}