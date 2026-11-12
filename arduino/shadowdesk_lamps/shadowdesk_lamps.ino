// ShadowDesk lamps: switch relays from the desk.
//
// ShadowDesk sends one line over USB serial ("lamp1 toggle", "lamp2 off") and this
// sketch answers "ok lamp1 on" or "err <why>". Every relay starts OFF when the board
// powers up or resets, so a lamp never switches on by itself.
//
// Wiring: relay module IN1..IN4 to pins 2..5, VCC to 5V, GND to GND.
// MAINS WARNING: the lamp's wire goes through the relay's screw terminals. Use a
// ready-made relay module in a closed box, unplug the lamp while wiring, and don't
// touch mains wiring if you are unsure. A low-voltage LED lamp on its own supply is the
// safe way to try this first.

const byte NAMES = 4;
const char* const NAME[NAMES] = {"lamp1", "lamp2", "lamp3", "lamp4"};
const byte PIN[NAMES] = {2, 3, 4, 5};
const bool ACTIVE_LOW = true;  // most relay boards switch ON when the input is pulled LOW
bool on[NAMES];

void apply(byte i) {
  digitalWrite(PIN[i], (on[i] != ACTIVE_LOW) ? HIGH : LOW);
}

void setup() {
  for (byte i = 0; i < NAMES; i++) {
    on[i] = false;
    apply(i);  // set the level before the pin becomes an output, so it never blips on
    pinMode(PIN[i], OUTPUT);
    apply(i);
  }
  Serial.begin(115200);
  Serial.println("ready");
}

void loop() {
  static char line[40];
  static byte n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c != '\n') {
      if (n < sizeof(line) - 1) line[n++] = c;
      continue;
    }
    line[n] = 0;
    n = 0;
    handle(line);
  }
}

void handle(char* text) {
  char* verb = strchr(text, ' ');
  if (!verb) { Serial.println("err expected: name on|off|toggle"); return; }
  *verb++ = 0;
  for (byte i = 0; i < NAMES; i++) {
    if (strcmp(text, NAME[i]) != 0) continue;
    if (strcmp(verb, "on") == 0) on[i] = true;
    else if (strcmp(verb, "off") == 0) on[i] = false;
    else if (strcmp(verb, "toggle") == 0) on[i] = !on[i];
    else { Serial.println("err verb must be on, off or toggle"); return; }
    apply(i);
    Serial.print("ok ");
    Serial.print(NAME[i]);
    Serial.println(on[i] ? " on" : " off");
    return;
  }
  Serial.println("err unknown name");
}
