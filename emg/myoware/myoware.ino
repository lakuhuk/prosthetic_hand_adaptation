// Uno: MyoWare ENV on A0. See battery-only precautions in ../README.md.
void setup() {
  Serial.begin(115200);
}

void loop() {
  unsigned long start = millis();
  long sum = 0;
  int count = 0;
  while (millis() - start < 250) {
    sum += analogRead(A0);
    count++;
    delay(5);
  }
  Serial.println(sum / count);
}
