#include <Arduino.h>
#include <esp_timer.h>

// Use conditioned 3.3 V pulses with a shared signal ground.
constexpr uint8_t sensorPins[] = {13, 14, 25, 26, 27, 33};
constexpr size_t channelCount = sizeof(sensorPins) / sizeof(sensorPins[0]);
constexpr int64_t intervalUs = 5000000;
portMUX_TYPE pulseLock = portMUX_INITIALIZER_UNLOCKED;
volatile uint32_t counts[channelCount] = {};
uint8_t channelIndex[channelCount] = {0, 1, 2, 3, 4, 5};
int64_t startedUs;
int64_t takenUs;

void IRAM_ATTR countPulse(void *argument) {
  const uint8_t channel = *static_cast<uint8_t *>(argument);
  portENTER_CRITICAL_ISR(&pulseLock);
  ++counts[channel];
  portEXIT_CRITICAL_ISR(&pulseLock);
}

void setup() {
  Serial.begin(115200);
  Serial.println("time_s,interval_s,f_a_in,f_a_out,f_b_in,f_b_out,f_c_in,f_c_out");
  startedUs = takenUs = esp_timer_get_time();
  for (size_t channel = 0; channel < channelCount; ++channel) {
    pinMode(sensorPins[channel], INPUT);
    attachInterruptArg(sensorPins[channel], countPulse, &channelIndex[channel], RISING);
  }
}

void loop() {
  if (esp_timer_get_time() - takenUs < intervalUs) {
    delay(1);
    return;
  }
  uint32_t snapshot[channelCount];
  portENTER_CRITICAL(&pulseLock);
  const int64_t currentUs = esp_timer_get_time();
  for (size_t channel = 0; channel < channelCount; ++channel) {
    snapshot[channel] = counts[channel];
    counts[channel] = 0;
  }
  portEXIT_CRITICAL(&pulseLock);
  Serial.print((currentUs - startedUs) / 1000000.0, 6);
  Serial.print(',');
  Serial.print((currentUs - takenUs) / 1000000.0, 6);
  for (uint32_t value : snapshot) {
    Serial.print(',');
    Serial.print(value);
  }
  Serial.println();
  takenUs = currentUs;
}
