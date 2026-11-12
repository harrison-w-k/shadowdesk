ShadowDesk (working name)

A Windows desktop app that turns your desk into a touchless interface. A projector paints controls onto the desk, a camera watches the shadow your hand casts, and that shadow acts as the mouse. Zones you draw on the projected surface can be bound to actions (open an app, send a keystroke, switch scenes).

Status: spec written, no code yet. Start at milestone 0.

Quick start (once milestone 0 exists)

uv sync
uv run python -m shadowdesk --width 1920 --height 1080   # your projector's native resolution


Then work through the four pages (links at the top of each):

Setup (http://127.0.0.1:8000/setup): put the projector page fullscreen on the projector, open the camera, lock its exposure.

Calibrate (/calibrate): show the five markers on the desk, press Auto-find (or drag the numbered handles onto the markers), save. Use click-to-test to check a clicked spot lands on the desk where you expect.

Shadow pointer (/shadow): start, keep hands off for a moment while ShadowDesk photographs the empty desk, then point at the desk. The cursor follows your index finger's shadow (even when another finger reaches farther; with no index found it falls back to the farthest fingertip); shadows without fingers, like your head, are ignored. References are taken automatically (one per scene, retaken after you edit elements) and repair themselves where a hand was in the way; press Retake reference if the room lighting changes.
Only one hand is followed (always the index finger: a visible thumb makes the index certain; with no thumb in view the cursor stays on the finger it was already on, so a longer middle finger can't take it; the first hand to show an open hand; a second hand in view is ignored, and the cursor stays with the first even if the other is bigger). The ball still reacts to every shadow on the desk. Pinch (thumb to finger, so light shines through the ring) is the left click. A C hand shape (thumb and fingers curved round an open space, held sideways to your arm) is recognised too: the Hands readout shows "c", the pointer's messages carry gesture: "c", and the cursor follows your index fingertip, the end of the fingers' side of the gap (the thicker prong; with two alike ends it stays on the one already followed), never the middle of the C. It can also start the pointer, like an open hand. It doesn't trigger an action yet. It is found from the hollow in the shadow's outline, so it needs the arm in the picture and a gap between thumb and fingers; close the gap and it becomes a pinch.

Elements (/elements): put buttons on the desk. Each one does one thing: a media key (play/pause, next, previous, volume up/down, mute), a keyboard shortcut (ctrl+shift+m), a website, an app or file, a switch to another scene, or a call to something in the room ("Call an address", GET or POST: a Shelly or Tasmota plug, a Home Assistant webhook, IFTTT; a failure shows in Recent presses). Rest your fingertip's shadow on one for a moment and it presses; volume keeps stepping while you hold. Drag to arrange, click to edit, "Test now" to try one. Scenes are separate layouts (say Work and Music): pick, create, copy or delete them at the top of the page. Start with --dry-run to have elements log instead of pressing keys.

Widgets: a thin digital clock (h:mm:ss), a Google Calendar ticker that slowly scrolls today's events across the top of the desk (each in its colour, with the location underneath; it stops while a hand or the mouse rests on it, and the event under the pointer is lifted and highlighted while the others fade back), and a "now playing" tile with the cover art on the right (a title or artist too long for the tile scrolls round, like the ticker) (Spotify or any player Windows knows about; pinch it to play or pause). The cover is faded towards white before it is projected, so even a black cover gets over three quarters of full light and never reads as shadow. Volume bars are a widget of their own: they dance while something plays, as tall as the system volume, and rest low when it is paused or muted. The timer is a ring that empties: press it to start, pause or restart (5 to 60 minutes; the server counts, so a page reload keeps it running). The volume slider is a light track: pinch it and drag to set the system volume, and it follows the volume keys too.

Drawn zones (Elements, palette: "Draw a zone"): click the corners of any outline on the desk (Enter or a double-click finishes), choose what touching it does, and that is all: only a pale dashed outline is projected, no button. It takes the same actions as a tile, so a zone around the lamp on your shelf can call its smart plug. Pinch inside the outline to press it; outside it nothing happens.

Son, the voice assistant: add the Son widget (a glowing light blue ring with a line of text beside it, which reacts the same way as on the desktop), then press it (or press Space on the projector page) and talk. The page listens with the browser's speech recognition (Chrome or Edge; allow the microphone once), sends what it heard to POST /api/assistant, and speaks the reply with the browser's voice (click the page once first, as browsers stay silent until then). Behind it is Claude (claude-haiku-5-5, low effort), which can read the weather, the calendar and what's playing, press media keys and switch scenes; nothing else. Media keys honour --dry-run. Claude needs an API key: set ANTHROPIC_API_KEY before starting ShadowDesk. ShadowDesk also finds a key saved with setx even if it was started from an older terminal.

Son on your PC desktop, by voice (LiveKit): three terminals, all in the project folder:

uv run python -m shadowdesk (the server, as always)

uv run python -m shadowdesk.son_agent dev (Son's voice brain; waits for LiveKit Cloud)

uv run python -m shadowdesk.son_desktop (Son himself)

Say "Hey Jarvis" (or click Son), wait for his "Yeah?", and talk. You can interrupt him. He hangs up after about 8 quiet seconds. The wake word runs on this PC for free (openWakeWord), so LiveKit only hears and bills real conversations. Speech-to-text (Deepgram Nova-3) and his voice (Deepgram Aura-2 "Apollo") come from LiveKit Inference; his thinking is Claude Haiku with your Anthropic key. LiveKit settings live in .env.local (lk app env -w --project son writes them; it's gitignored). On the desktop he is a glowing light blue ring that floats along the taskbar and the tops of your windows, rolling as he goes, hops, stretches as he falls when a window under him moves and squashes as he lands, and dims to a slow breath when he naps. The ring shows what he's doing: it brightens and sends out ripples while listening, a bright comet circles while he thinks, it throbs as he talks, and it turns coral when something goes wrong. Every change eases in. Drag him to move him. Right-click to hang up, type to him instead (Wispr Flow types into the box), wake him, make him forget, or quit. The wall's Son tile shows what he's doing.

Conversational Flow & Zero-Chatter Mode: Once triggered, Son stays in an active dialogue session. You can speak back and forth seamlessly without re-invoking the wake word each turn; Son keeps a 5-second silence grace window before hanging up. For direct physical actions (such as adding calendar events, setting notifications, or opening apps), Son operates in zero-chatter mode: he performs the task immediately without conversational filler like "Got it," playing a soft glassy tone and showing a transient light card on the wall instead.

Screen Referencing & Study Assistant: Son can look directly at what you are working on. Say "Look at this problem" or "Explain step 2" to capture the active PC monitor or target window. Claude analyzes equations, code, diagrams, or reading materials via multimodal vision, delivering brief voice explanations while posting formulas or step-by-step breakdowns to your desk.

Contextual Expansions ("Expand this" / "Pull this up"): Say "Can you expand this?" or "Pull this up" while referencing an element or screen subject. Son resolves the target based on what your shadow pointer is touching or what you just spoke about:

Calendar Event Expansion: Dropping down an event from the top ticker reveals descriptions, attendees, virtual links, and a light-mode map card showing routes and transit estimates.

Web Content & Research: Pulls articles, documentation, or search results into an on-the-fly, high-luminance glass card with all dark elements converted to light tones.

Study Board: Pins relevant notes, flashcards, or syllabus items directly to the wall.

High-Key Visual Guarantee: Everything projected by Son or ShadowDesk is rendered in near-white glass, soft frosted cards, and pale accents (minimum 80% luminance). Dark elements and raw dark-mode websites are automatically converted to high-key styles before projection so the camera never confuses UI elements with hand shadows.

Weather: set a place in the Weather card on the Elements page: a town ("Berkeley"), with its state or country ("Berkeley CA", "Paris, France"), or a postcode. The forecast comes from Open-Meteo, which is free and needs no key, and refreshes every 15 minutes; only the place's name and coordinates leave the computer. The widget lays itself out by its shape, like a phone widget. Small (square) shows the temperature and sky, medium (wide) adds the next six hours, and large (tall) adds the next five days.

Customising widgets: select a widget on the Elements page to get its size presets (S, M and L) and its settings. The clock can hide seconds or the date and switch to 24-hour time. The flip clock stacks hours, minutes and seconds as three flip cards that sit straight on the desk with no tile around them, and can switch to 24-hour time. The ticker can hide locations. Now playing can hide the cover, progress bar or volume. Weather can show °F or °C and turn the forecast off. The ball comes in five glass colours. Settings are saved in the scene and checked on load: an unknown setting stops with a clear message.

UI style: each scene has a look, chosen under "UI style" on the Elements page. Wii is the light glass tiles. Drawn is thin hand-drawn ink outlines and handwriting on bare white with a green accent; its strokes are dark but thinner than a finger, and its fills stay white or pale green.

Sounds: the projector page plays soft, glassy bell and bubble tones, made in the page itself with no sound files: a light chime when a hand or the mouse lands on an element, a rising "bloop" with a bell when one is pressed (a low double thud if its action failed), a pick-up and a put-down sound when you drag an element or the ball, and a round thump with a glass ring when the ball is hit or hits the edge of the desk, higher and louder the harder the hit. Browsers keep a page silent until it has had one click or key press, so click once on the projector window (or press F11 or double-click for full screen, which counts); until then the status line says so. Press M to mute or unmute.

Glass ball: a near-white glass ball that rolls freely over the whole desk, over and between the other elements, and bounces off the desk's edges. Everything else on the desk is solid to it: it bounces off the rounded sides and corners of every tile, and balls bounce off each other (a big ball shoves a small one harder than the other way round; a ball in your hand can't be pushed). It passes over a tile only while you hold it. On the Elements page it is just the ball: put it where it should start and size it. It is never pressed or dragged like a tile. Your hand's whole shadow pushes it: while a ball is on the desk, the tracker sends the projector a coarse map of every shadow (64 cells across, up to 30 times a second, only when it changes). A moving shadow shoves the ball along and a still one is a wall it bounces off. The mouse and fingertips flick it too. Pinch it to pick it up and let go to throw it. The ball and the soft spot under it stay well above the shadow threshold, so the camera never reads them as a hand.

Google Calendar: on the Elements page, sign in with Google to read and manage calendar events. In addition to the scrolling ticker, Son can add, edit, reschedule, or cancel events by voice. The integration uses OAuth client credentials in data/google_client.json and data/google_token.json. Every element is drawn as near-white "glass" with thin, light text, so nothing on it reads as shadow.

Starting a hand: open your hand over the desk (fingers spread) to start a pointer; after that any gesture is followed. Windows, icons and text never open a hand, so they never become pointers, and anything dark that sits still on the desk (a window, a mug) is learned into the desk picture after a few seconds by itself.

On the desk: pinch an element to press it (or switch a scene to "touch" to press by resting a fingertip). Pinch the dotted corner of an element and move to drag it somewhere else; let go to drop it.

Apps on the projector. If the projector shows Windows applications rather than ShadowDesk's page, choose "Windows apps" on the Shadow page and pick the projector's display. ShadowDesk then screen-captures that display and predicts how the desk should look, so dark windows aren't mistaken for shadow. Press "Measure projector light" once (with the ShadowDesk projector page fullscreen on top for ~5 s), and again whenever the room lighting changes. Dark parts of apps can't show a shadow; light themes track best. Switch on "Let my hands move and resize windows" to work Windows by hand: pinch a title bar to drag a window or an edge to resize it (the old two-hand pinch to scale a window needs two hands followed, so it is off while only one is). Moving the real mouse always takes over.

To try the pipeline without hardware, play a recorded clip as the camera: uv run python -m shadowdesk --clip desk.mp4.

Tracking accuracy. The shadow is found at a quarter of full size, which cuts the tip short and rounds it, so after that the fingertip is re-measured on a full-resolution crop of the camera frame (page mode): along the finger's centre line and across it at two places, each to a fraction of a pixel, where the shadow's edge crosses halfway between its darkness and the light. This also follows a tilted finger. On simulated shadows with a known tip (tests/accuracy_sim.py, tests/test_accuracy.py) the cursor's error fell from about 5 to 7 px to about 0.15 px, jitter from 1.1 px to 0.03 px, and with the lighter smoothing (steadiness 10, responsiveness 0.1; both still sliders on the Shadow page) the lag behind a finger moving at 600 px/s from 10 px to about 1.4 px. Real accuracy is also limited by things a simulation can't remove: the camera's resolution and noise, and how well the calibration maps camera to desk (check it with click-to-test on the Calibrate page). In Windows apps mode the coarse tip is still used.

## Lamps and other real things, with an Arduino

A drawn zone (or any tile) can switch a normal lamp through an Arduino and a relay board.

1. **Parts:** an Arduino Uno or Nano with a USB cable, and a relay module (1 to 4 channels) in a closed box.
2. **Flash** `arduino/shadowdesk_lamps/shadowdesk_lamps.ino` with the Arduino IDE. Wire relay IN1..IN4 to pins 2..5, VCC to 5V, GND to GND. (If your relay switches the wrong way round, set `ACTIVE_LOW` to `false`.) Every relay starts off at power-up.
3. **Plug it into this PC.** ShadowDesk finds the Arduino by itself; if it picks the wrong port (or finds several), set `SHADOWDESK_ARDUINO_PORT=COM5` before starting.
4. **On the Elements page:** Draw a zone around the lamp (or add a tile), choose *Arduino (lamp or relay)*, and type `lamp1 toggle` (also `lamp1 on` / `lamp1 off`; names are lamp1 to lamp4). Press "Test now" to check it. With `--dry-run` it only logs.

The port is kept open between presses (opening it resets the board for a few seconds), so the first press after starting takes a moment. If the cable is pulled, the next press reconnects and Recent presses shows what went wrong.

**Mains safety.** The lamp's cord goes through the relay's screw terminals, and that is mains voltage. Unplug the lamp while wiring, use a ready-made relay module inside a closed box, switch only the live wire, and don't do it if you aren't comfortable with mains wiring. To start safely, switch a low-voltage LED lamp on its own supply, or use a ready-made relay/power-strip product. A board with Wi-Fi (ESP32 or ESP8266) works with the existing *Call an address* actions and needs no cable.

## Airtouch: swipes in the air, seen by your computer's webcam

Wave a hand across the webcam on your computer (not the projector's camera) to run an action. The **Airtouch** page turns it on and picks the webcam (Find webcams lists them; the projector's camera can't be shared). On the Elements page, the **Airtouch swipes** card under Services binds each of four swipes (left, right, up, down) to any action: a media key, a shortcut, a scene, the lamp...

Left and right are your own, as in a mirror. A swipe has to cross most of the picture quickly in a fairly straight line: slow movement (leaning, turning your head), the whole picture changing (a light switching) and a second swipe within a second of the first are ignored. It uses plain OpenCV on the moving part of the picture, so there is nothing extra to install and no model to download; the cost is that it recognises swipes only, not hand shapes. It works best with the hand moving against a fairly still background and decent light. Settings are saved in `data/settings.json`, and Airtouch starts with ShadowDesk when it is on. `--dry-run` logs the actions instead of doing them; swipes show in Recent presses.

The **Airtouch** page (step 5 in the top bar, or `/airtouch`) shows what the webcam sees while Airtouch is on: the picture mirrored like the swipes, the moving hand's path drawn in light blue, and each swipe in large text as it is recognised. It can also turn Airtouch on and off and pick the webcam. It watches the picture Airtouch already reads, because a webcam can only be open in one place at a time.
