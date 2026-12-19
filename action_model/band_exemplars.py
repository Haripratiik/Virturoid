"""DEVELOPMENT phrasings, written before the held-out test set was read, each with the meanings it carries
(motion_bands ids). They teach the words reader (words_reader.py); the test set (written by an
independent author who never saw this file) scores it. A phrase is one clause of a command.
"""
LEGS = {"fl": ["front left", "left front", "front-left", "left fore", "left foreleg"],
        "fr": ["front right", "right front", "front-right", "right fore", "right foreleg"],
        "hl": ["hind left", "back left", "rear left", "left hind", "left back"],
        "hr": ["hind right", "back right", "rear right", "right hind", "right back"]}

EX = [
    # travel and everyday gait words
    ("walk", ["travels", "grounded"]), ("walk forward", ["travels", "grounded"]), ("go for a walk", ["travels", "grounded"]),
    ("move forward", ["travels"]), ("go ahead", ["travels"]), ("head forward", ["travels"]), ("make your way across", ["travels"]),
    ("get moving", ["travels"]), ("travel across the floor", ["travels"]), ("come over here", ["travels"]),
    ("run", ["travels", "very_fast", "flight"]), ("run forward", ["travels", "very_fast", "flight"]),
    ("sprint", ["travels", "very_fast", "flight"]), ("dash", ["travels", "very_fast", "flight"]),
    ("gallop", ["travels", "very_fast", "flight"]), ("race ahead", ["travels", "very_fast", "flight"]),
    ("jog", ["travels", "fast", "flight"]), ("go for a jog", ["travels", "fast", "flight"]),
    ("stroll", ["travels", "slow", "grounded"]), ("amble along", ["travels", "slow", "grounded"]),
    ("saunter", ["travels", "slow", "grounded"]), ("creep forward", ["travels", "slow", "grounded", "feet_low"]),
    ("sneak along", ["travels", "slow", "grounded", "feet_low"]), ("shuffle forward", ["travels", "slow", "feet_low"]),
    ("trot", ["travels", "pat_trot"]), ("trot along", ["travels", "pat_trot"]),
    ("pace", ["travels", "pat_pace"]), ("amble with a pace gait", ["travels", "pat_pace"]),
    ("bound", ["travels", "pat_bound"]), ("bound forward", ["travels", "pat_bound"]),
    ("pronk", ["travels", "pat_pronk"]), ("hop forward on all fours", ["travels", "pat_pronk", "flight"]),
    ("march", ["travels", "feet_high"]), ("march with high knees", ["travels", "feet_very_high"]),
    ("prance", ["travels", "feet_high", "bouncy"]),
    ("stay where you are", ["stays_put"]), ("stand still", ["stays_put"]), ("don't go anywhere", ["stays_put"]),
    ("in place", ["stays_put"]), ("without moving from the spot", ["stays_put"]), ("on the spot", ["stays_put"]),
    ("go backwards", ["backwards"]), ("back up", ["backwards"]), ("reverse", ["backwards"]),
    ("walk backwards", ["backwards", "grounded"]),
    # speed
    ("slowly", ["slow"]), ("go slow", ["slow"]), ("at a snail's pace", ["slow"]), ("take it easy", ["slow"]),
    ("very gently and slowly", ["slow"]), ("no rush", ["slow"]),
    ("at a medium pace", ["medium"]), ("at a normal speed", ["medium"]), ("at a moderate pace", ["medium"]),
    ("not too fast, not too slow", ["medium"]), ("at an easy, steady speed", ["medium"]), ("at a comfortable pace", ["medium"]),
    ("quickly", ["fast"]), ("fast", ["fast"]), ("at a brisk pace", ["fast"]), ("pick up the pace", ["fast"]),
    ("hurry", ["fast"]), ("briskly", ["fast"]), ("speedily but not flat out", ["fast"]),
    ("as fast as you can", ["very_fast"]), ("flat out", ["very_fast"]), ("at full speed", ["very_fast"]),
    ("very fast", ["very_fast"]), ("at top speed", ["very_fast"]), ("like your life depends on it", ["very_fast"]),
    # flight
    ("never leave the ground", ["grounded"]), ("keep your feet on the ground", ["grounded"]),
    ("always keep a foot on the floor", ["grounded"]), ("no jumping", ["grounded"]), ("don't hop", ["grounded"]),
    ("stay grounded", ["grounded"]), ("without ever being airborne", ["grounded"]),
    ("with a little bounce now and then", ["bouncy"]), ("barely leaving the ground sometimes", ["bouncy"]),
    ("with the odd tiny hop", ["bouncy"]), ("with a slight spring", ["bouncy"]),
    ("leave the ground between steps", ["flight"]), ("with all feet off the ground for a moment each stride", ["flight"]),
    ("with a flight phase", ["flight"]), ("airborne between strides", ["flight"]), ("leaping each stride", ["flight"]),
    ("springing off the ground", ["flight"]),
    # duty
    ("keep your feet down most of the time", ["duty_high"]), ("with long ground contact", ["duty_high"]),
    ("feet planted most of each stride", ["duty_high"]),
    ("feet down a bit over half the time", ["duty_mid"]), ("with moderate ground contact", ["duty_mid"]),
    ("feet down less than half the time", ["duty_low"]), ("with short ground contact", ["duty_low"]),
    ("barely touching the ground with each step", ["duty_low"]),
    # step rate
    ("with slow steps", ["steps_slow"]), ("with long strides", ["steps_slow"]), ("taking big unhurried steps", ["steps_slow"]),
    ("with a slow rhythm", ["steps_slow"]),
    ("with quick steps", ["steps_quick"]), ("with a quick rhythm", ["steps_quick"]), ("with a lively cadence", ["steps_quick"]),
    ("with very quick steps", ["steps_very_quick"]), ("with tiny rapid steps", ["steps_very_quick"]),
    ("with a very fast cadence", ["steps_very_quick"]), ("pitter-patter steps", ["steps_very_quick"]),
    # foot height
    ("with low steps", ["feet_low"]), ("feet barely clearing the ground", ["feet_low"]),
    ("dragging your feet a little", ["feet_low"]), ("keep your feet low", ["feet_low"]),
    ("with high steps", ["feet_high"]), ("lifting your feet well up", ["feet_high"]), ("stepping up nicely", ["feet_high"]),
    ("with very high steps", ["feet_very_high"]), ("knees up high", ["feet_very_high"]),
    ("lifting your feet really high", ["feet_very_high"]),
    # footfall patterns
    ("diagonal feet together", ["pat_trot"]), ("moving opposite corners together", ["pat_trot"]),
    ("left front with right back", ["pat_trot"]),
    ("same side feet together", ["pat_pace"]), ("both left legs then both right legs", ["pat_pace"]),
    ("like a camel", ["pat_pace"]),
    ("front feet together and back feet together", ["pat_bound"]), ("front pair then back pair", ["pat_bound"]),
    ("like a rabbit", ["pat_bound"]),
    ("one foot at a time", ["pat_walk"]), ("four separate footfalls", ["pat_walk"]), ("each foot in turn", ["pat_walk"]),
    ("all four feet together", ["pat_pronk"]), ("all feet at once", ["pat_pronk"]), ("like a springbok", ["pat_pronk"]),
    # body
    ("keep your body level", ["level"]), ("keep the back flat", ["level"]), ("steady torso", ["level"]),
    ("no wobbling", ["level"]), ("smooth and stable body", ["level"]),
    ("rocking nose to tail", ["rocks"]), ("pitching back and forth", ["rocks"]), ("like a rocking horse", ["rocks"]),
    ("rolling side to side", ["sways"]), ("swaying from side to side", ["sways"]), ("waddling", ["sways"]),
    ("bouncing up and down", ["bob_big"]), ("with a big up and down motion", ["bob_big"]), ("bobbing a lot", ["bob_big"]),
    ("gliding smoothly", ["bob_small"]), ("without bobbing", ["bob_small"]), ("keep your height constant", ["bob_small"]),
    # direction
    ("go straight", ["straight"]), ("in a straight line", ["straight"]), ("don't veer", ["straight"]),
    ("turn left", ["turn_left"]), ("curve to the left", ["turn_left"]), ("circle left", ["turn_left"]),
    ("turn right", ["turn_right"]), ("curve to the right", ["turn_right"]), ("circle right", ["turn_right"]),
    # effort
    ("let the front legs do the work", ["front_work"]), ("pull with your front legs", ["front_work"]),
    ("let the back legs do the work", ["hind_work"]), ("push with your hind legs", ["hind_work"]),
    ("drive from the rear", ["hind_work"]),
    # outside the inventory
    ("stand on your hind legs", ["unsupported"]), ("sit down", ["unsupported"]), ("lie down", ["unsupported"]),
    ("jump over the box", ["unsupported"]), ("wag your tail", ["unsupported"]), ("shake hands", ["unsupported"]),
    ("roll over", ["unsupported"]), ("play dead", ["unsupported"]),
    # filler that carries no meaning
    ("please", []), ("now", []), ("ok", []), ("for me", []), ("if you can", []), ("go on", []), ("robot", []),
    ("let's see", []), ("thanks", []), ("right away", []),
]

# single legs: lift / hold up / keep planted, every name for every leg
for lg, names in LEGS.items():
    for i, nm in enumerate(names):
        EX.append((["lift your {} leg", "raise the {} leg", "pick up your {} foot", "hold up the {} paw",
                    "bend your {} leg up"][i].format(nm), [f"lift_{lg}"]))
        EX.append((["keep the {} foot down", "leave your {} leg on the ground", "{} foot stays planted",
                    "don't move the {} leg", "keep weight on the {} foot"][i].format(nm), [f"plant_{lg}"]))

# added after the development run read "hop along on two legs" as "don't hop" (grounded): plain hop words
EX += [("hop", ["flight"]), ("hop along", ["travels", "flight"]), ("hopping", ["flight"]),
       ("skip along", ["travels", "flight"]), ("bounce along", ["travels", "bob_big"])]
