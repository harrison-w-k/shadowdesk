"""Son's ring: state changes ease in smoothly and never jump."""

from shadowdesk.ring import BLUE, CORAL, LOOKS, Look


def run(look: Look, secs: float, fps: int = 60) -> list[float]:
    sizes = []
    for _ in range(int(secs * fps)):
        look.step(1 / fps)
        sizes.append(look.size())
    return sizes


def test_every_state_settles_on_its_targets():
    for state, want in LOOKS.items():
        look = Look()
        look.set(state)
        run(look, 3.0)
        assert abs(look.glow - want["glow"]) < 0.01, state
        assert abs(look.scale - want["scale"]) < 0.01, state
        assert abs(look.arc - want["arc"]) < 0.01, state


def test_a_state_change_moves_a_little_each_frame_never_a_jump():
    look = Look()
    run(look, 1.0)
    look.set("listening")
    sizes = run(look, 1.5)
    steps = [abs(b - a) for a, b in zip(sizes, sizes[1:])]
    assert max(steps) < 0.03                      # no frame moves more than 3% of his size
    glows = []
    look.set("thinking")
    for _ in range(30):
        look.step(1 / 60)
        glows.append(look.glow)
    assert all(b <= a for a, b in zip(glows, glows[1:]))  # eases straight down, no flicker


def test_the_size_spring_overshoots_softly_then_settles():
    look, want = Look(), LOOKS["listening"]["scale"]
    look.set("listening")
    scales = []
    for _ in range(120):
        look.step(1 / 60)
        scales.append(look.scale)
    assert want < max(scales) < want + 0.12   # a lively little overshoot, but only a little
    assert abs(scales[-1] - want) < 0.01      # then settled


def test_a_slow_or_stalled_frame_does_not_make_him_leap():
    smooth, stalled = Look(), Look()
    smooth.set("speaking")
    stalled.set("speaking")
    run(smooth, 0.5)
    stalled.step(5.0)  # the window was dragged or the PC hiccupped
    assert stalled.clock <= 0.1 + 1e-9
    assert 0.5 < stalled.scale < 1.5


def test_changing_breathing_speed_keeps_the_breath_continuous():
    look = Look()
    run(look, 1.3)
    before = look.breath
    look.set("listening")  # breathes faster
    look.step(1 / 60)
    assert abs(look.breath - before) < 0.1


def test_thinking_shows_the_comet_listening_shows_ripples():
    look = Look()
    look.set("thinking")
    run(look, 1.0)
    assert look.arc > 0.95 and look.ripples() == []
    look.set("listening")
    run(look, 1.0)
    assert look.arc < 0.05
    ripples = look.ripples()
    assert len(ripples) == 2 and all(0 <= far < 1 and 0 <= op <= 1 for far, op in ripples)


def test_trouble_turns_him_coral_and_back():
    look = Look()
    look.set("error")
    run(look, 2.0)
    assert look.color() == CORAL
    look.set("idle")
    run(look, 2.0)
    assert look.color() == BLUE


def test_words_make_him_throb_only_while_speaking():
    look = Look()
    look.set("speaking")
    run(look, 1.0)
    quiet = look.width()
    look.word()
    look.step(1 / 60)
    assert look.width() > quiet
    look.set("idle")
    run(look, 2.0)
    assert look.voice() < 0.01


def test_unknown_states_look_idle():
    look = Look()
    look.set("dancing")
    assert look.state == "idle"
