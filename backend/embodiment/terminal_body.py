"""Clinical terminal body map and responsive multi-column TUI dashboard.

All readings come directly from a live Brain/body snapshot without mutating state.
Plain ASCII mode (`color=False`) preserves exact width/token compatibility for
piped output and unit tests; interactive ANSI mode (`color=True`) renders clean
Unicode contours, severity-colored meters, and a third world/cognition column on
wide terminals (`width >= 104`).
"""
import re
from backend.embodiment.anatomy import PARENTS

ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')

OVERLAYS = ('anatomy', 'neural', 'pain', 'blood flow', 'temperature',
            'hormonal', 'stress', 'injury', 'immune', 'reproductive')

OUTLINE = (
    '             _____',
    '            /     \\',
    '           |       |',
    '            \\_____/',
    '               |',
    '        .------|------.',
    '       /|             |\\',
    '      / |             | \\',
    '     /  |             |  \\',
    '    |   \\             /   |',
    '    |    |           |    |',
    '    |    /           \\    |',
    '    o   /_____________\\   o',
    '          |  |   |  |',
    '          |  |   |  |',
    '          |  |   |  |',
    '         _|  |_|  |_',
)

COLOR_OUTLINE = (
    '            ╭─────╮            ',
    '           ╱       ╲           ',
    '          │         │          ',
    '           ╲───────╱           ',
    '               │               ',
    '        ╭──────┴──────╮        ',
    '       ╱│             │╲       ',
    '      ╱ │             │ ╲      ',
    '     ╱  │             │  ╲     ',
    '    │   ╲             ╱   │    ',
    '    │    │           │    │    ',
    '    │    ╱           ╲    │    ',
    '  (   ) ╱─────────────╲ (   )  ',
    '         │   │   │   │         ',
    '         │   │   │   │         ',
    '         │   │   │   │         ',
    '        ╘═══╛   ╘═══╛          ',
)

MARKERS = {
    'brain': (2, 14, 'BN'), 'spinal_cord': (4, 14, 'SC'),
    'left_lung': (6, 10, 'LU'), 'right_lung': (6, 18, 'LU'),
    'breasts': (7, 10, 'BT'), 'heart': (7, 18, 'HT'),
    'stomach': (8, 10, 'ST'), 'liver': (8, 18, 'LV'),
    'intestines': (9, 10, 'IN'), 'kidneys': (9, 18, 'KD'),
    'bladder': (10, 14, 'BL'), 'left_ovary': (11, 10, 'OV'),
    'uterus': (11, 14, 'UT'), 'right_ovary': (11, 18, 'OV'),
    'cervix': (12, 10, 'CX'), 'vagina': (12, 14, 'VG'),
    'external_genital_tissue': (12, 18, 'GT'),
    'left_hand': (12, 3, 'LH'), 'right_hand': (12, 25, 'RH'),
    'left_arm': (9, 3, 'LA'), 'right_arm': (9, 25, 'RA'),
    'left_leg': (14, 10, 'LL'), 'right_leg': (14, 17, 'RL'),
}

# Safe interior column slots for `color=True` so 3-char numbers never overwrite
# ribcage, pelvic floor, or leg contour characters.
COLOR_SLOTS = {
    **MARKERS,
    'left_lung': (6, 10, 'LU'), 'right_lung': (6, 17, 'LU'),
    'breasts': (7, 10, 'BT'), 'heart': (7, 17, 'HT'),
    'stomach': (8, 10, 'ST'), 'liver': (8, 17, 'LV'),
    'intestines': (9, 10, 'IN'), 'kidneys': (9, 17, 'KD'),
    'bladder': (10, 14, 'BL'),
    'left_ovary': (11, 10, 'OV'), 'uterus': (11, 14, 'UT'), 'right_ovary': (11, 17, 'OV'),
    'cervix': (12, 10, 'CX'), 'vagina': (12, 14, 'VG'), 'external_genital_tissue': (12, 17, 'GT'),
    'left_arm': (9, 4, 'LA'), 'right_arm': (9, 22, 'RA'),
    'left_hand': (12, 3, 'LH'), 'right_hand': (12, 25, 'RH'),
    'left_leg': (14, 9, 'LL'), 'right_leg': (14, 17, 'RL'),
}

ANATOMY_LABELS = {
    'brain': 'BRAIN', 'spinal_cord': 'SC', 'heart': 'HEART',
    'left_lung': 'LUNG', 'right_lung': 'LUNG', 'breasts': 'BREAST',
    'stomach': 'STOM', 'liver': 'LIVER', 'intestines': 'GUT',
    'kidneys': 'KID', 'bladder': 'BLADDER',
}

REPRODUCTIVE_AXIS = {
    'brain', 'uterus', 'left_ovary', 'right_ovary',
    'cervix', 'vagina', 'external_genital_tissue', 'breasts', 'endocrine_glands',
}


def visible_len(text):
    return len(ANSI_RE.sub('', text))


def ansi_trim(text, max_cols):
    if max_cols <= 0:
        return ''
    if visible_len(text) <= max_cols:
        return text
    out = []
    seen = 0
    idx = 0
    had_ansi = False
    while idx < len(text) and seen < max_cols:
        match = ANSI_RE.match(text, idx)
        if match:
            out.append(match.group(0))
            idx = match.end()
            had_ansi = True
        else:
            out.append(text[idx])
            seen += 1
            idx += 1
    if had_ansi:
        out.append('\x1b[0m')
    return ''.join(out)


def ansi_pad(text, width):
    trimmed = ansi_trim(text, width)
    pad = max(0, width - visible_len(trimmed))
    return trimmed + (' ' * pad)


def meter(value, width=8, color=False, invert=False):
    v = max(0.0, min(1.0, float(value)))
    filled = round(v * width)
    bar = ('▰' * filled + '▱' * (width - filled)) if color else ('#' * filled + '-' * (width - filled))
    if not color:
        return bar
    bad = (1.0 - v) if invert else v
    code = '91' if bad >= 0.65 else ('93' if bad >= 0.35 else '92')
    return f'\x1b[{code}m{bar}\x1b[0m'


def summarize_injuries(injuries):
    if not injuries:
        return 'none'
    grouped = {}
    for item in injuries:
        region = item['region']
        entry = grouped.setdefault(region, {'types': [], 'max_sev': 0.0, 'count': 0})
        if item['type'] not in entry['types']:
            entry['types'].append(item['type'])
        entry['max_sev'] = max(entry['max_sev'], float(item.get('severity', 0.0)))
        entry['count'] += 1
    parts = []
    for region, info in grouped.items():
        kinds = '/'.join(info['types'][:2])
        suffix = f" x{info['count']}" if info['count'] > 1 else ''
        parts.append(f"{region} ({kinds} {info['max_sev']:.0%}{suffix})")
    return ', '.join(parts)


def overlay_value(body, region, overlay):
    tissue = body['regions'][region]
    fields = {'neural': 'nerve_activity', 'pain': 'pain', 'blood flow': 'perfusion',
              'temperature': 'temperature', 'immune': 'inflammation'}
    if overlay in fields:
        return tissue[fields[overlay]]
    if overlay == 'injury':
        return 1 - tissue['integrity']
    if overlay == 'stress':
        return body['stress']['threat']
    if overlay == 'hormonal':
        return max(body['reproductive'].get('hormones', {}).values(), default=0) if body['reproductive']['enabled'] else 0
    if overlay == 'reproductive':
        return tissue['nerve_activity']
    return tissue['integrity']


def _marker_color(name, value, overlay, focused):
    if focused:
        return '1;93;48;5;237'
    if overlay == 'anatomy':
        return '96'
    if overlay == 'reproductive' and name not in REPRODUCTIVE_AXIS:
        return '38;5;240'
    if overlay != 'temperature' and round(value * 100) == 0:
        return '38;5;241'
    if overlay in ('pain', 'injury', 'immune', 'stress'):
        if value >= 0.50:
            return '1;91'
        if value >= 0.20:
            return '93'
        return '96'
    if overlay == 'blood flow':
        return '91' if value < 0.45 else ('93' if value < 0.65 else '92')
    if overlay == 'temperature':
        return '91' if value >= 37.8 else ('93' if value >= 37.3 else '96')
    return '95' if overlay in ('hormonal', 'reproductive') else '96'


def diagram(body, overlay='anatomy', selected='heart', color=False, expanded=False):
    base_outline = COLOR_OUTLINE if color else OUTLINE
    canvas = [list(line.ljust(31)) for line in base_outline]
    slot_map = dict(COLOR_SLOTS if color else MARKERS)
    if selected not in slot_map:
        parent = selected
        while parent not in slot_map and parent in PARENTS:
            parent = PARENTS[parent]
        row, col, _ = slot_map.get(parent, (10, 14, ''))
        slot_map = {name: spot for name, spot in slot_map.items() if spot[:2] != (row, col)}
        slot_map[selected] = (row, col, '**')

    spans = []
    for name, (row, col, label) in slot_map.items():
        if name not in body['regions']:
            continue
        value = overlay_value(body, name, overlay)
        if overlay == 'anatomy':
            text = ANATOMY_LABELS.get(name, label).center(3)
            col -= (len(text) - 3) // 2
            if color:
                # Keep torso borders intact when centering wide anatomy labels.
                for idx, ch in enumerate(text):
                    pos = col + idx
                    if 0 <= pos < 31 and (ch != ' ' or canvas[row][pos] == ' '):
                        canvas[row][pos] = ch
                spans.append((row, col, value, name == selected, len(text), name))
                continue
        else:
            num = round(value if overlay == 'temperature' else value * 100)
            if color:
                # Preserve contour lines under leading padding spaces.
                raw = str(num)
                pad = max(0, 3 - len(raw))
                start = col + pad
                for idx, ch in enumerate(raw):
                    if 0 <= start + idx < 31:
                        canvas[row][start + idx] = ch
                spans.append((row, start, value, name == selected, len(raw), name))
                continue
            text = f'{num:3d}'
        canvas[row][col:col + len(text)] = text
        spans.append((row, col, value, name == selected, len(text), name))

    lines = [''.join(row) for row in canvas]
    if expanded:
        leg_line = ('         │   │   │   │         ' if color else '          |  |   |  |').ljust(31)
        torso_line = ('    │    │           │    │    ' if color else '    |    |           |    |').ljust(31)
        for index in (15, 14, 13):
            lines.insert(index, leg_line)
            spans = [(r + (r >= index), c, v, f, length, nm) for r, c, v, f, length, nm in spans]
        lines.insert(10, torso_line)
        spans = [(r + (r >= 10), c, v, f, length, nm) for r, c, v, f, length, nm in spans]

    if color:
        # Color contour characters subtly first, then highlight live organ spans on top.
        styled = []
        for r_idx, line in enumerate(lines):
            row_spans = sorted([s for s in spans if s[0] == r_idx], key=lambda s: s[1])
            buf = []
            cursor = 0
            for _, col, value, focused, length, name in row_spans:
                if col > cursor:
                    buf.append('\x1b[38;5;242m' + line[cursor:col] + '\x1b[0m')
                code = _marker_color(name, value, overlay, focused)
                buf.append(f'\x1b[{code}m' + line[col:col + length] + '\x1b[0m')
                cursor = col + length
            if cursor < len(line):
                buf.append('\x1b[38;5;242m' + line[cursor:] + '\x1b[0m')
            styled.append(''.join(buf))
        lines = styled
    return lines


def _world_sidebar(state, width, max_rows, color=False, events=()):
    """Render live 7x7 world mini-map, cognition/skill summary, and recent events."""
    def paint(text, code):
        return f'\x1b[{code}m{text}\x1b[0m' if color else text

    world = state.get('world', {})
    drives = state.get('drives', {})
    fabric = state.get('fabric', {})
    skills = state.get('skills', {})
    panel = [paint(f"WORLD {world.get('biome', '?').upper()} · {world.get('weather', '?')} · {world.get('time', '?')}", '1;96')]

    symbol_colors = {'A': '1;93', '@': '1;93', '*': '1;92', '!': '1;91', '#': '38;5;244', 'R': '95'}
    for row in world.get('grid', [])[:7]:
        cells = []
        for ch in row:
            c_code = symbol_colors.get(ch, '38;5;245')
            cells.append(paint(ch, c_code))
        panel.append('  ' + ' '.join(cells))

    pos = world.get('agent', [0, 0])
    panel.append(f"Pos ({pos[0]},{pos[1]}) chunk {tuple(world.get('chunk', (0, 0)))} seed {world.get('seed', 0)}")
    panel.append(
        f"Goal: {state.get('goal', 'explore')}"
    )
    panel.append(
        f"Drives E {drives.get('energy', 0):.0%} C {drives.get('curiosity', 0):.0%} S {drives.get('safety', 0):.0%}"
    )
    panel.append(
        paint('FABRIC ', '1;96')
        + f"{fabric.get('control_mode', 'shadow')} | {fabric.get('neurons', 0)}n {fabric.get('synapses', 0)}s | act {fabric.get('average_activity', 0):.3f}"
    )
    last_gate = skills.get('last_decision')
    gate_str = (
        f"{last_gate['decision']} ({last_gate['applicability_score']:.2f}/{last_gate['threshold']:.2f})"
        if last_gate else 'idle'
    )
    panel.append(
        paint('SKILLS ', '1;96')
        + f"{skills.get('mode', 'shadow')} | {skills.get('candidate_count', 0)} compiled | {gate_str}"
    )
    selected = state.get('selected') or {}
    rew = state.get('reward', 0.0)
    rew_str = paint(f"{rew:+.3f}", '92' if rew > 0.02 else ('91' if rew < -0.02 else '37'))
    panel.append(
        paint('ACTION ', '1;96')
        + f"{selected.get('action', 'none')} -> {fabric.get('executed_action') or selected.get('action') or 'none'} | r={rew_str}"
    )
    if len(panel) < max_rows:
        wm = state.get('working_memory') or []
        panel.append(paint('MEMORY ', '1;96') + (str(wm[-1]) if wm else 'empty'))
    if events and len(panel) + 1 < max_rows:
        panel.append(paint('RECENT STREAM', '1;96'))
        for ev in list(events)[-(max_rows - len(panel)):]:
            tag_color = '92' if ev.get('kind') in ('outcome', 'learn', 'skill_gate') else '38;5;246'
            panel.append(paint(f"[{ev.get('tick', 0)}] {ev.get('kind', '')}: ", tag_color) + str(ev.get('detail', '')))
    while len(panel) < max_rows:
        panel.append('')
    return [ansi_trim(line, width) for line in panel[:max_rows]]


def body_dashboard(state, selected='heart', overlay='anatomy', detail=False,
                   width=80, height=24, color=False, running=True, events=()):
    body = state['body']
    v = body['vitals']
    a = body['autonomic']
    s = body['stress']
    m = body['metabolism']
    r = body['reproductive']
    tissue = body['regions'][selected]
    h = r.get('hormones', {})
    fluid = r.get('cervical_fluid', {})
    location = ','.join(body['pain']['locations']) or 'none'
    injury_summary = summarize_injuries(body['injuries'])

    wide_meters = color and width >= 88
    pain_bar = (' ' + meter(body['pain']['intensity'], 6, True)) if wide_meters else ''
    stress_bar = (' ' + meter(s['threat'], 6, True)) if wide_meters else ''
    energy_bar = (' ' + meter(m['energy'], 6, True, invert=True)) if wide_meters else ''

    rows = [
        f"VITALS {v['heart_rate']:.1f} bpm | O2 {v['oxygenation']:.0%}",
        f"Resp {v['respiratory_rate']:.1f}/min | {v['temperature']:.1f} C",
        f"BP {v['systolic']:.0f}/{v['diastolic']:.0f}",
        f"AUTONOMIC S {a['sympathetic']:.0%} P {a['parasympathetic']:.0%}",
        f"STRESS {s['threat']:.0%} cortisol {s['cortisol']:.0%}{stress_bar}",
        f"PAIN {body['pain']['intensity']:.0%} {location}{pain_bar}",
        'INJURIES ' + injury_summary,
        f"Energy {m['energy']:.0%} water {m['hydration']:.0%}{energy_bar}",
        f"Fatigue {m['fatigue']:.0%} hunger {m['hunger']:.0%}",
        f"CYCLE {r.get('cycle_day', 0):.1f} {r.get('phase', 'disabled')}",
        f"EST {h.get('estradiol', 0):.0%} PROG {h.get('progesterone', 0):.0%} LH {h.get('lh', 0):.0%}",
        f"FLUID {fluid.get('appearance', 'unavailable')} {fluid.get('amount', 0):.0%}",
        f"INTEROCEPTION {len(body['nervous']['delivered'])} delivered",
        f"ENDOCRINE {'active' if body['endocrine']['enabled'] else 'disabled'} IMMUNE {body['immune']['activity']:.0%}",
        f"DECISION {body['posture']['last_action'] or 'awaiting'}",
        'PLEASURE ' + ' '.join(f'{k} {value:.0%}' for k, value in state['pleasure'].items()),
        f"REGION {selected} {tissue['integrity']:.0%} intact",
    ]
    if detail:
        # Physiology first, one contiguous tissue inspector at the bottom.
        rows = rows[:7] + rows[9:14] + [
            rows[14],
            f"REGION {selected}",
            f"Integrity {tissue['integrity']:.0%} | flow {tissue['perfusion']:.0%}",
            f"Nerve {tissue['nerve_activity']:.0%} | pain {tissue['pain']:.0%}",
            f"Temperature {tissue['temperature']:.2f} C | infl {tissue['inflammation']:.0%}",
        ]
    if not r['enabled']:
        offset = 7 if detail else 9
        rows[offset:offset + 3] = ['CYCLE disabled', 'Hormones unavailable', 'FLUID unavailable']

    expanded = (height or 24) >= 28
    figure = diagram(body, overlay, selected, color, expanded)
    if expanded:
        rows += [
            'SELECTED TISSUE: ' + tissue['label'],
            'EXPERIENCE ' + (', '.join(e['sensation'] for e in body['internal_experience']) or 'low internal salience'),
            f"Muscle load {body['muscles']['load']:.0%} | fatigue {m['fatigue']:.0%}",
            f"Neural cycle {body['nervous']['cycle']} | queued {len(body['nervous']['queue'])}",
        ]

    # Compress empty spacing, never cut off the feet on a smaller terminal.
    count = max(1, (height or 24) - 6)
    if count < 17:
        for index in (15, 5, 3):
            if len(figure) > count:
                figure.pop(index)
        for index in ((2, 1, 0) if detail else (15, 2, 1)):
            if len(rows) > len(figure):
                rows.pop(index)

    def paint(text, code):
        return f'\x1b[{code}m{text}\x1b[0m' if color else text

    rate = state.get('tick_rate', 5)
    rate_label = 'MAX' if rate == 0 else f'{rate}/s'
    status_badge = (
        paint('● RUNNING', '1;92') if running else paint('⏸ PAUSED', '1;93')
    ) if color else ('RUNNING' if running else 'PAUSED')
    tabs = '  [b:Body m:Map v:Beliefs f:Fabric c:Cells k:Skills r:Research ?:Help]' if color and width >= 96 else ''
    header_top = f"BRAIN.LINK NANO | TERMINAL + BODY{tabs}"
    header_sub = (
        f"Tick {state['tick']} {status_badge} ({rate_label}) | "
        f"WORLD {state['world']['biome']} ({state['world']['weather']}) | GRID: m map"
    )
    title = f"ANATOMICAL BODY | {overlay.upper()} OVERLAY  [selected: {selected}]" if color else f"ANATOMICAL BODY | {overlay.upper()} OVERLAY"

    lines = [
        paint(ansi_trim(header_top, width - 1), '1;97'),
        ansi_trim(header_sub, width - 1),
        paint(ansi_trim(title, width - 1), '1;96'),
    ]

    show_third_col = color and width >= 108
    sep = paint(' │ ', '38;5;240') if color else ' | '
    if show_third_col:
        mid_width = min(46, max(36, (width - 31 - 7) // 2))
        right_col_width = max(24, width - 1 - 31 - 3 - mid_width - 3)
        sidebar = _world_sidebar(state, right_col_width, len(figure), color=color, events=events)
    else:
        mid_width = max(1, width - 35)
        right_col_width = 0
        sidebar = []

    sections = ('VITALS', 'AUTONOMIC', 'STRESS', 'PAIN', 'INJURIES', 'CYCLE',
                'FLUID', 'INTEROCEPTION', 'ENDOCRINE', 'DECISION', 'PLEASURE', 'REGION', 'SELECTED')

    for idx, (left, right) in enumerate(zip(figure, rows)):
        raw_mid = right[:mid_width] if not color else ansi_trim(right, mid_width)
        if raw_mid.startswith(sections):
            word, space, rest = raw_mid.partition(' ')
            label_color = '1;93' if word == 'REGION' else ('1;91' if word in ('PAIN', 'INJURIES') and body['pain']['intensity'] > 0.35 else '1;96')
            styled_mid = paint(word, label_color) + space + rest
        else:
            styled_mid = raw_mid
        if show_third_col:
            padded_mid = ansi_pad(styled_mid, mid_width)
            lines.append(left + sep + padded_mid + sep + sidebar[idx])
        else:
            lines.append(left + sep + styled_mid)

    legend = 'BODY KEY SC spine OV ovaries UT uterus CX cervix VG vagina GT genital'
    if overlay != 'anatomy':
        legend = 'Cell values: ' + ('degrees C' if overlay == 'temperature' else 'percent')
        if overlay in ('stress', 'hormonal'):
            legend += ' (global state)'
        if overlay == 'reproductive':
            legend += ' reproductive/nerve axis (dim = somatic)'
    if detail:
        legend = 'BODY KEY | Arrows: Up/Down region, Left parent, Right child | F1-F10/o: overlay'

    controls = (
        'q quit  p pause  SPC step  b body  Arrows nav  o overlay  m map  f fabric  k skills  g gate  r research  ? help'
        if width >= 112 else
        'q quit  p pause  b body  Arrows nav  o overlay  Enter/Esc'
    )
    lines.append(paint(ansi_trim(legend, width - 1), '38;5;246') if color else legend[:max(1, width - 1)])
    lines.append(paint(ansi_trim(controls, width - 1), '1;37') if color else controls[:max(1, width - 1)])

    if width < 33:
        lines = [ansi_trim(line, width - 1) for line in lines]
    else:
        lines = [ansi_trim(line, width - 1) for line in lines]
    return '\n'.join(lines[:max(1, (height or 24) - 1)])
