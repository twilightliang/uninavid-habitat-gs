"""Conservative nominal route guidance, independent of simulator and model."""
from dataclasses import asdict, dataclass
from decimal import Decimal
import re

METRIC = re.compile(r"(?<![\w.])(?P<distance>\d+(?:\.\d+)?)\s*(?:meters?|metres?|m)\b", re.I)
NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?", re.I)
MOTION = re.compile(r"\b(?:walk|go|move|head|continue|proceed|advance|travel)\b", re.I)
TURN = re.compile(r"\b(?:turn(?:\s+(?:slightly|sharply|a little|to the))?\s+(left|right)|(?:make|take)\s+(?:a\s+)?(?:(?:slight|sharp)\s+)?(left|right)\s+turn)\b", re.I)
ORDER = re.compile(r"\b(?:then|next|afterwards?|before|followed by)\b", re.I)
OTHER_DIRECTION = re.compile(r"\b(?:veer|bear|pivot|rotate|angle|go|head|walk|move|continue|proceed|take)\s+(?:(?:slightly|sharply|a little|to the|a)\s+)?(?:left|right)\b|\b(?:and|then)\s+(?:then\s+)?(?:left|right)\b", re.I)
DIMENSION = re.compile(r"\s*(?:tall|high|wide|deep|long)\b", re.I)
AMBIGUOUS = re.compile(r"\b(?:or|either|between|half|quarter|one|two|three|four|five|six|seven|eight|nine|ten|feet|foot|yards?|kilometers?|kilometres?|cm|km|inches|turns?)\b", re.I)
TEMPLATE = ("Progress hint (commanded, not measured): first ~{d1} m, then {direction}, final ~{d2} m. "
            "Forward: {total} m. {stage} Recent commands: {recent}. "
            "Check route order and landmarks in video. Stop only if the final clause appears complete.")


@dataclass(frozen=True)
class Route:
    first: str
    direction: str
    second: str
    first_span: str
    turn_span: str
    second_span: str


def parse_route(instruction):
    """Return (route, reason). Require two numeric distances and one ordered turn."""
    if not isinstance(instruction, str) or not instruction.strip():
        return None, "empty_or_invalid"
    distances = list(METRIC.finditer(instruction))
    if len(distances) != 2 or len(list(NUMBER.finditer(instruction))) != 2:
        return None, "requires_two_explicit_metric_distances"
    first, second = distances
    if any(Decimal(m['distance']) <= 0 for m in distances):
        return None, "nonpositive_distance"
    turns = list(TURN.finditer(instruction))
    if len(turns) != 1:
        return None, "requires_one_directional_turn"
    turn = turns[0]
    if not first.end() <= turn.start() < turn.end() <= second.start():
        return None, "turn_not_between_distances"
    # Reject other turn words, quantities, or alternatives outside the matched turn.
    remaining = instruction[:turn.start()] + instruction[turn.end():]
    if AMBIGUOUS.search(remaining) or OTHER_DIRECTION.search(remaining) or re.search(r"[-–—/+~]\s*\d|\d\s*[-–—/]", instruction):
        return None, "ambiguous_or_extra_clause"
    first_motion = list(MOTION.finditer(instruction[:first.start()]))
    second_motion = list(MOTION.finditer(instruction[turn.end():second.start()]))
    connector = ORDER.search(instruction[first.end():turn.start()])
    if not first_motion or not second_motion or not connector:
        return None, "missing_ordered_motion_clause"
    # Distances must describe locomotion, rather than a sized landmark or offset.
    for motion, distance, offset in ((first_motion[-1], first, 0), (second_motion[-1], second, turn.end())):
        between = instruction[offset+motion.end():distance.start()]
        if re.search(r"[.;!?]", between) or DIMENSION.match(instruction[distance.end():]):
            return None, "ambiguous_distance_attachment"
        if not re.fullmatch(r"\s*(?:(?:straight|ahead|forward|onward|another|for|about|roughly|approximately|around)\s+)*", between, re.I) and not re.search(r"\b(?:for|about|roughly|approximately|around|another)\s+(?:(?:about|roughly|approximately)\s+)?$", between, re.I):
            return None, "ambiguous_distance_attachment"
    return Route(first['distance'], (turn[1] or turn[2]).lower(), second['distance'],
                 instruction[first_motion[-1].start():first.end()], turn.group(),
                 instruction[turn.end()+second_motion[-1].start():second.end()]), "eligible"


def number(value):
    return format(value.normalize(), 'f')


class RouteProgress:
    def __init__(self, forward_step, turn_angle):
        self.step = Decimal(str(forward_step))
        self.turn_angle = turn_angle
        self.reset()

    def reset(self):
        self.actions = []

    def submitted(self, action):
        self.actions.append(action)

    def cue(self, instruction):
        route, reason = parse_route(instruction)
        state = {"status": "ABSTAIN", "reason": reason, "route": asdict(route) if route else None,
                 "submitted_count": len(self.actions), "forward_step_m": str(self.step),
                 "turn_increment_deg": self.turn_angle}
        if route is None:
            return "", state
        forward = after = later_turns = 0
        candidate = None
        target = 2 if route.direction == 'left' else 3
        for index, action in enumerate(self.actions, 1):
            if action == 1:
                forward += 1
                if candidate is not None:
                    after += 1
            if candidate is not None:
                later_turns += int(action in (2, 3))
            elif action == target and forward * self.step >= Decimal('0.8') * Decimal(route.first):
                candidate = index
        total = forward * self.step
        if candidate is not None:
            status = "AFTER_CANDIDATE_TURN"
            stage = f"Candidate {route.direction} logged; since then {number(after*self.step)} m, {later_turns} later turns."
        elif total >= Decimal('0.8') * Decimal(route.first):
            status = "CHECK_TRANSITION"
            stage = "No candidate turn; check transition now."
        else:
            status = "BEFORE_TURN_CANDIDATE"
            stage = "No candidate turn; check upcoming transition."
        recent = self.actions[-8:]
        state.update(status=status, nominal_forward_count=forward, nominal_forward_m=number(total),
                     candidate_action_step=candidate, nominal_before_count=forward-after,
                     nominal_before_m=number((forward-after)*self.step),
                     nominal_after_count=after, nominal_after_m=number(after*self.step),
                     later_turn_count=later_turns, recent_actions=recent)
        suffix = TEMPLATE.format(d1=number(Decimal(route.first)), direction=route.direction,
                                 d2=number(Decimal(route.second)), total=number(total), stage=stage,
                                 recent=' '.join(('stop', 'forward', 'left', 'right')[a] for a in recent) or 'none')
        return suffix, state
