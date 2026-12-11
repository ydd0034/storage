#include <TouchScreen.h>

TouchScreen ts = TouchScreen(A1, A0, A3, A2, 0); // 너가 쓰는 순서 그대로

void setup() {
  Serial.begin(115200);
  // 필요하면 터치패널 핀 모드 설정
  pinMode(A1, INPUT);
  pinMode(A0, INPUT);
  pinMode(A3, INPUT);
  pinMode(A2, INPUT);

  Serial.println("=== Ball Balancer Touch Center Calibration ===");
  Serial.println("볼을 물리적으로 중앙에 올려놓고, 몇 초 동안 출력되는 p.x/p.y를 보고 평균값을 잡아줘.");
}

void loop() {
  TSPoint p = ts.getPoint();

  // 다시 아날로그 핀을 INPUT 모드로 설정 (원래 코드에서도 이렇게 했으니 그대로)
  pinMode(A1, INPUT);
  pinMode(A0, INPUT);
  pinMode(A3, INPUT);
  pinMode(A2, INPUT);

  // 유효 터치 범위 필터 (원래 썼던 조건과 유사하게)
  if (p.z > 80 && p.z < 950 && p.x > 100) {
    Serial.print("p.x = ");
    Serial.print(p.x);
    Serial.print("  p.y = ");
    Serial.print(p.y);
    Serial.print("  p.z = ");
    Serial.println(p.z);
  } else {
    // 필요하면 안 찍어도 됨
    // Serial.println("No valid touch");
  }

  delay(50); // 너무 빠르게 찍지 않도록 약간 딜레이
}