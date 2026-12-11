//*** 3RPS Ball Balancer (AutoCal + Tuned PD + Patterns + CSV Logger) ***
//-----------------------------------------------------------------------

#include <AccelStepper.h>
#include <InverseKinematics.h>
#include <stdint.h>
#include <TouchScreen.h>
#include <math.h>

// ================================
// Hardware / Machine
// ================================
Machine machine(2, 3.125, 1.75, 3.669291339);
TouchScreen ts = TouchScreen(A1, A0, A3, A2, 0);

AccelStepper stepperA(AccelStepper::DRIVER, 1, 2);
AccelStepper stepperB(AccelStepper::DRIVER, 3, 4);
AccelStepper stepperC(AccelStepper::DRIVER, 5, 6);

int ENA = 0;

// ================================
// Kinematics / Motion
// ================================
int pos[3];
double angOrig = 206.662752199;
double angToStep = 3200.0 / 360.0;

double speed[3] = {0, 0, 0}, speedPrev[3];

// ================================
// Tuned Control Params
// ================================
double kp = 2.5E-4;
double ki = 1.0E-8;            // not used
double kd = 6.0E-3;

double ks = 8.0;
double maxTilt = 0.09;

double deadband = 6.0;     // raw touch units
double dClamp = 35.0;      // derivative clamp
double dFiltA = 0.7;       // deriv = A*old + (1-A)*new
double dFiltB = 0.3;

double speedMin = 50;
double speedMax = 550;
double accelGain = 12;     // acceleration = speed * accelGain
double speedSlew = 110;    // speed slew limit per cycle

// ================================
// Touch Offsets (AutoCal at boot)
// ================================
double Xoffset = 455;
double Yoffset = 541;

// ================================
// Control state
// ================================
double error[2] = {0, 0}, errorPrev[2] = {0, 0}, deriv[2] = {0, 0}, out[2] = {0, 0};
long timeI;
bool detected = 0;

// ================================
// CSV Logging
// ================================
static bool headerPrinted = false;
static uint32_t logCounter = 0;
const uint32_t LOG_EVERY_N = 5;  // 1=20ms, 5=100ms(추천)

static int16_t last_px = 0, last_py = 0, last_pz = 0;
static double spX = 0, spY = 0;

// ================================
// Auto Center Calibration (Median)
// ================================
int medianOf(int *arr, int n) {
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

  pinMode(A1, INPUT);
  pinMode(A0, INPUT);
  pinMode(A3, INPUT);
  pinMode(A2, INPUT);

  if (p.z > 80 && p.z < 950 && p.x > 100) {
    x = p.x; y = p.y; z = p.z;
    return true;
  }
  return false;
}

bool calibrateCenterOffsets(unsigned long duration_ms = 3000) {
  const int NMAX = 101;
  const unsigned long dt = 20;

  static int xs[NMAX], ys[NMAX], xcopy[NMAX], ycopy[NMAX];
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

  Xoffset = medianOf(xcopy, n);
  Yoffset = medianOf(ycopy, n);

  Serial.print("CENTER CALIB OK: Xoffset=");
  Serial.print(Xoffset);
  Serial.print("  Yoffset=");
  Serial.println(Yoffset);

  return true;
}

// ================================
// CSV logger
// ================================
void printHeaderOnce() {
  if (headerPrinted) return;
  headerPrinted = true;

  Serial.println(
    "t_ms,detected,px,py,pz,"
    "Xoffset,Yoffset,"
    "spx,spy,"
    "err0,err1,der0,der1,out0,out1,"
    "posA,posB,posC,curA,curB,curC,spdA,spdB,spdC"
  );
}

void logCSV(uint32_t t_ms) {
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

  Serial.print((int)Xoffset); Serial.print(",");
  Serial.print((int)Yoffset); Serial.print(",");

  Serial.print(spX, 2); Serial.print(",");
  Serial.print(spY, 2); Serial.print(",");

  Serial.print(error[0], 2); Serial.print(",");
  Serial.print(error[1], 2); Serial.print(",");
  Serial.print(deriv[0], 2); Serial.print(",");
  Serial.print(deriv[1], 2); Serial.print(",");
  Serial.print(out[0], 5); Serial.print(",");
  Serial.print(out[1], 5); Serial.print(",");

  Serial.print(pos[0]); Serial.print(",");
  Serial.print(pos[1]); Serial.print(",");
  Serial.print(pos[2]); Serial.print(",");

  Serial.print(curA); Serial.print(",");
  Serial.print(curB); Serial.print(",");
  Serial.print(curC); Serial.print(",");

  Serial.print(speed[0], 1); Serial.print(",");
  Serial.print(speed[1], 1); Serial.print(",");
  Serial.print(speed[2], 1);

  Serial.println();
}

// ================================
// Motion core
// ================================
void moveTo(double hz, double nx, double ny) {
  if (detected) {
    for (int i = 0; i < 3; i++) {
      pos[i] = round((angOrig - machine.theta(i, hz, nx, ny)) * angToStep);
    }

    stepperA.setMaxSpeed(speed[0]);
    stepperB.setMaxSpeed(speed[1]);
    stepperC.setMaxSpeed(speed[2]);

    stepperA.setAcceleration(speed[0] * accelGain);
    stepperB.setAcceleration(speed[1] * accelGain);
    stepperC.setAcceleration(speed[2] * accelGain);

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

// ================================
// PD Controller
// ================================
void PID(double setpointX, double setpointY) {
  // log용 setpoint 저장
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

  if (p.z > 80 && p.z < 950 && p.x > 100) {
    detected = 1;

    errorPrev[0] = error[0];
    errorPrev[1] = error[1];

    double rawErrX = (p.x - Xoffset - setpointX);
    double rawErrY = (p.y - Yoffset - setpointY);

    if (abs(rawErrX) < deadband) rawErrX = 0;
    if (abs(rawErrY) < deadband) rawErrY = 0;

    // axis mapping (너가 쓰던 매핑)
    error[0] = -rawErrY;
    error[1] = -rawErrX;

    for (int i = 0; i < 2; i++) {
      double dRaw = error[i] - errorPrev[i];
      dRaw = constrain(dRaw, -dClamp, dClamp);
      deriv[i] = deriv[i] * dFiltA + dRaw * dFiltB;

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

      speed[i] = constrain(speed[i], speedPrev[i] - speedSlew, speedPrev[i] + speedSlew);
      speed[i] = constrain(speed[i], speedMin, speedMax);
    }
  } else {
    detected = 0;
    out[0] = 0;
    out[1] = 0;
  }

  // 20ms control window
  timeI = millis();
  while (millis() - timeI < 20) {
    moveTo(4.25, out[0], out[1]);
  }

  // log at end of cycle
  logCSV(millis());
}

void moveToPID(double setpointX, double setpointY, unsigned long wait_ms) {
  unsigned long t0 = millis();
  while (millis() - t0 < wait_ms) {
    PID(setpointX, setpointY);
  }
}

// ================================
// Patterns
// ================================

void linePattern(double rx, double ry, unsigned long wait_ms, int num) {
  for (int i = 0; i < num; i++) {
    moveToPID(rx, ry, wait_ms);
    moveToPID(-rx, -ry, wait_ms);
  }
}

void trianglePattern(int num) {
  double s = 150.0;                  
  double H = s * sqrt(3.0) / 2.0;    // 정삼각형의 실제 높이
  unsigned long hold = 2500;        

  for (int i = 0; i < num; i++) {
    moveToPID(+s/2.0, -H/3.0, hold);      // 오른쪽 아래
    moveToPID(0.0, +2.0*H/3.0, hold);     // 위쪽
    moveToPID(-s/2.0, -H/3.0, hold);      // 왼쪽 아래
  }
}

void squarePattern(int num) {
  double s = 150.0;
  unsigned long hold = 2500;

  for (int i = 0; i < num; i++) {
    moveToPID(+s/2.0, -s/2.0, hold);
    moveToPID(+s/2.0, +s/2.0, hold);
    moveToPID(-s/2.0, +s/2.0, hold);
    moveToPID(-s/2.0, -s/2.0, hold);
  }
}

void pinBallPattern(double Y, unsigned long wait_ms) {
  Y *= -1;
  for (double X = 150; X >= -150; X -= 100) {
    moveToPID(X, Y, wait_ms);
    Y *= -1;
  }
  for (double X = -150; X <= 150; X += 100) {
    moveToPID(X, Y, wait_ms);
    Y *= -1;
  }
}

void ellipsePattern(double rx, double ry, double start, unsigned long wait_ms, int num) {
  for (int i = 0; i < num; i++) {
    double theta = start;
    for (double j = 0; j <= 2 * PI; j += 0.1) {
      unsigned long t0 = millis();
      while (millis() - t0 < wait_ms) {
        double x = rx * cos(theta);
        double y = ry * sin(theta);
        PID(x, y);
      }
      if (start == 0) theta += 0.1;
      else if (start == 2 * PI) theta -= 0.1;
    }
  }
}

void sinusoidalPattern(double ampli, double freq, unsigned long wait_ms) {
  for (double X = 150; X >= -150; X -= 3) {
    unsigned long t0 = millis();
    while (millis() - t0 < wait_ms) {
      double Y = ampli * sin(X / freq);
      PID(X, Y);
    }
  }
  for (double X = -150; X <= 150; X += 3) {
    unsigned long t0 = millis();
    while (millis() - t0 < wait_ms) {
      double Y = ampli * sin(X / freq);
      PID(X, Y);
    }
  }
}

void figure8Pattern(double r, double start, unsigned long wait_ms, int num) {
  const double step = 0.03;

  for (int i = 0; i < num; i++) {
    double theta = start;
    for (double j = 0; j < 2 * PI; j += step) {
      unsigned long t0 = millis();
      double scale = r * (2.0 / (3.0 - cos(2.0 * theta)));
      while (millis() - t0 < wait_ms) {
        double x = scale * cos(theta);
        double y = (scale * sin(2.0 * theta)) / 1.5;
        PID(x, y);
      }
      if (start == 0) theta -= step;
      else if (start == -2 * PI) theta += step;
    }
  }
}

// ================================
// DEMO
// ================================
void DEMO() {
  moveToPID(0, 0, 5000);

  linePattern(120, 0, 600, 2);

  trianglePattern(2);
  squarePattern(2);

  pinBallPattern(80, 600);

  ellipsePattern(80, 80, 0, 20, 1);
  ellipsePattern(90, 60, 0, 20, 1);

  sinusoidalPattern(40, 40, 20);

  figure8Pattern(90, 0, 25, 1);

  moveToPID(0, 0, 3000);
}

// ================================
// setup / loop
// ================================
void setup() {
  Serial.begin(250000);
  delay(200);

  pinMode(ENA, OUTPUT);

  // Calibration phase: drivers OFF
  digitalWrite(ENA, HIGH);
  delay(200);

  bool ok = calibrateCenterOffsets(3000);
  if (!ok) {
    Serial.println("CENTER CALIB FAILED -> using previous Xoffset/Yoffset");
  }

  // Drivers ON
  delay(200);
  digitalWrite(ENA, LOW);

  detected = 0;
  moveTo(4.25, 0, 0);

  Serial.println("READY: DEMO starts in 2s");
  delay(2000);
}

void loop() {

  moveToPID(0, 0, 5000);  // 시작 전 중앙 안정화 5초
  trianglePattern(1);
  moveToPID(0, 0, 3000);   // 패턴 사이 중앙 복귀 시도
  squarePattern(1);
  moveToPID(0, 0, 5000);  // 종료 후 중앙 복귀 5초
  while (1) {
    PID(0, 0);            // 이후에도 중앙 유지
  }
}