import time
import json
from typing import Optional

import pydirectinput as pdi

from .paths import STATE_PATH

# Map GBA buttons to keyboard keys
GBA_TO_KEY: dict[str, str] = {
    "UP": "up",
    "DOWN": "down",
    "LEFT": "left",
    "RIGHT": "right",
    "A": "j",
    "B": "h",
    "START": "enter",
    "SELECT": "space",
}

# Turn-beginning switch sequences
ACTIONS_SWITCH: dict[str, list[str]] = {
    "switch_2": ["DOWN", "A", "RIGHT", "A", "A"],
    "switch_3": ["DOWN", "A", "RIGHT", "DOWN", "A", "A"],
    "switch_4": ["DOWN", "A", "RIGHT", "DOWN", "DOWN", "A", "A"],
    "switch_5": ["DOWN", "A", "RIGHT", "DOWN", "DOWN", "DOWN", "A", "A"],
    "switch_6": ["DOWN", "A", "RIGHT", "DOWN", "DOWN", "DOWN", "DOWN", "A", "A"],
}

# Own faint sequences 
FAINT_REPLACE = {
    "send_2": ["A", "RIGHT", "A", "A"],
    "send_3": ["A", "RIGHT", "DOWN", "A", "A"],
    "send_4": ["A", "RIGHT", "DOWN", "DOWN", "A", "A"],
    "send_5": ["A", "RIGHT", "DOWN", "DOWN", "DOWN", "A", "A"],
    "send_6": ["A", "RIGHT", "DOWN", "DOWN", "DOWN", "DOWN", "A", "A"],
}

# Opponent faint prompt sequences
OPP_FAINT_PROMPT = {
    "keep": ["A", "B"],
    "yes_send_2": ["A", "A", "RIGHT", "A", "A"],
    "yes_send_3": ["A", "A", "RIGHT", "DOWN", "A", "A"],
    "yes_send_4": ["A", "A", "RIGHT", "DOWN", "DOWN", "A", "A"],
    "yes_send_5": ["A", "A", "RIGHT", "DOWN", "DOWN", "DOWN", "A", "A"],
    "yes_send_6": ["A", "A", "RIGHT", "DOWN", "DOWN", "DOWN", "DOWN", "A", "A"],
}

# Recovery sequences for stuck situations
RECOVERY_SEQUENCES = {
    "FAINT_STUCK": ["B", "B", "B", "DOWN", "A", "A"],
    "SWITCH_STUCK": ["B", "B", "B", "UP"],
    "OPP_FAINT_STUCK": ["B", "B", "B"],
}

# Cursor search order inside the fight menu
FIGHT_SEARCH_STEPS = ["RIGHT", "DOWN", "LEFT", "UP"]


# Read the current scraped state from disk
def read_state() -> dict:
    if not STATE_PATH.exists():
        return {}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


# Check whether it is currently our turn
def is_our_turn(state: dict) -> bool:
    return bool(state.get("beginning_of_our_turn", False))


# Check whether the battle is over
def is_battle_over(state: dict) -> bool:
    return (
        bool(state.get("win", False))
        or bool(state.get("loss", False))
        or int(state.get("battle_outcome_code", 0) or 0) != 0
    )


# Read the current UI state safely
def get_ui_state(state: dict) -> str:
    return str(state.get("ui_state") or "UNKNOWN")


# Normalize a Pokémon name
def _norm_name(name):
    return str(name or "").strip().upper()


# Get the name at a given team position
def _name_at_position(team_order, position):
    if not team_order:
        return None
    if 1 <= int(position) <= len(team_order):
        return _norm_name(team_order[int(position) - 1])
    return None


# Validate and clean a list of available switch positions
def _validated_available_positions(available_positions):
    if available_positions is None:
        return None
    out = []
    for p in available_positions:
        try:
            p = int(p)
        except Exception:
            continue
        if 2 <= p <= 6:
            out.append(p)
    return sorted(set(out))


# Read the currently selected move name in the fight menu
def get_cursor_move_name(state: dict) -> Optional[str]:
    tc = state.get("turn_context") or {}
    name = tc.get("cursor_move_name")
    return str(name) if name else None


# Wait until a target UI state appears
def _wait_for_ui_state(
    target_ui: str,
    timeout: float,
    poll: float = 0.05,
) -> Optional[dict]:
    deadline = time.time() + timeout
    last = None

    while time.time() < deadline:
        s = read_state()
        if s:
            last = s
            if get_ui_state(s) == target_ui:
                return s
        time.sleep(poll)

    if last and get_ui_state(last) == target_ui:
        return last
    return None


# Wait until a fight cursor is detected or changes
def _wait_for_fight_cursor(
    timeout: float,
    previous_cursor: Optional[str] = None,
    poll: float = 0.05,
) -> Optional[str]:
    deadline = time.time() + timeout
    last = None
    previous_cursor = str(previous_cursor) if previous_cursor else None

    while time.time() < deadline:
        s = read_state()
        if s and get_ui_state(s) == "FIGHT_MENU":
            cur = get_cursor_move_name(s)
            if cur:
                cur = str(cur)
                last = cur
                if previous_cursor is None:
                    return cur
                if cur != previous_cursor:
                    return cur
        time.sleep(poll)

    if previous_cursor is not None:
        return None
    return last


# Get all usable move indices based on remaining pp
def get_available_moves(state: dict) -> list[int]:
    own = state.get("own_active") or {}
    moves = own.get("moves") or []
    return [i for i, m in enumerate(moves[:4]) if int(m.get("pp", 0) or 0) > 0]


# Get all valid switch positions
def get_available_switches(state: dict, team_order: Optional[list[str]] = None) -> list[int]:
    if team_order is None:
        team = state.get("team", [])
        own_name = ((state.get("own_active") or {}).get("name") or "").strip().upper()
        out: list[int] = []
        for mon in team:
            pos = int(mon.get("position", 1) or 1)
            hp = int(mon.get("hp_percent", 0) or 0)
            name = str(mon.get("name") or "").strip().upper()
            if hp <= 0:
                continue
            if name == own_name:
                continue
            if pos == 1:
                continue
            out.append(pos)
        return out

    own_name = ((state.get("own_active") or {}).get("name") or "").strip().upper()
    team_by_name = {
        str(mon.get("name") or "").strip().upper(): mon
        for mon in (state.get("team") or [])
    }

    out: list[int] = []
    for pos, name in enumerate(team_order, start=1):
        if pos == 1:
            continue
        norm_name = str(name or "").strip().upper()
        if not norm_name or norm_name == own_name:
            continue
        mon = team_by_name.get(norm_name)
        if mon is None:
            continue
        if int(mon.get("hp_percent", 0) or 0) <= 0:
            continue
        out.append(pos)
    return out


# Press one keyboard key with hold and gap timings
def press_key(key: str, hold: float = 0.05, gap: float = 0.05) -> None:
    pdi.keyDown(key)
    time.sleep(hold)
    pdi.keyUp(key)
    time.sleep(gap)


# Send a sequence of GBA buttons through the keyboard
def send_gba_sequence(
    gba_buttons: list[str],
    hold: float = 0.05,
    gap: float = 0.08,
    initial_wait: float = 0.0,
    extra_waits_after_index: Optional[dict[int, float]] = None,
) -> None:
    if initial_wait > 0:
        time.sleep(initial_wait)

    extra_waits_after_index = extra_waits_after_index or {}

    for i, btn in enumerate(gba_buttons):
        press_key(GBA_TO_KEY[btn], hold=hold, gap=gap)
        extra_wait = extra_waits_after_index.get(i, 0.0)
        if extra_wait > 0:
            time.sleep(extra_wait)


# Wait until the scraped state file exists
def wait_for_state_file(timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while not STATE_PATH.exists():
        if time.time() > deadline:
            print("[WAIT] Timed out waiting for state.json")
            return False
        time.sleep(0.3)
    print("[WAIT] state.json found.")
    return True


# Resolve the target move name from a move index
def _target_move_name_from_action(state: dict, move_index: int) -> Optional[str]:
    own = state.get("own_active") or {}
    moves = own.get("moves") or []
    if 0 <= move_index < len(moves):
        name = moves[move_index].get("name")
        return str(name) if name else None
    return None


# Execute a predefined recovery sequence
def execute_recovery(
    kind: str,
    hold: float = 0.05,
    gap: float = 0.08,
    initial_wait: float = 0.0,
) -> bool:
    seq = RECOVERY_SEQUENCES.get(kind)
    if not seq:
        print(f"[RECOVERY] Unknown recovery kind: {kind}")
        return False

    print(f"[RECOVERY] {kind} -> {seq}")
    send_gba_sequence(seq, hold=hold, gap=gap, initial_wait=initial_wait)
    return True


# Resolve a Pokémon name from a party position
def _pokemon_name_at_position(
    state: dict,
    party_position: int,
    team_order: Optional[list[str]] = None,
) -> Optional[str]:
    if team_order is not None:
        if 1 <= int(party_position) <= len(team_order):
            return str(team_order[int(party_position) - 1])
        return None

    team = state.get("team", [])
    for mon in team:
        if int(mon.get("position", -1) or -1) == int(party_position):
            name = mon.get("name")
            return str(name) if name else None
    return None


# Fixed sequence used to normalize the main menu cursor before opening fight
FIGHT_OPEN_RESET = ["B", "B", "UP", "UP"]

# Recovery sequence used when fight menu opening gets stuck
FIGHT_MENU_RECOVERY = ["B", "B", "B", "B", "B", "B", "UP", "A"]


# Try to open the fight menu from the main menu
def _try_open_fight_menu(
    hold: float,
    gap: float,
    fight_menu_timeout: float,
) -> Optional[dict]:
    send_gba_sequence(FIGHT_OPEN_RESET, hold=hold, gap=gap, initial_wait=0.0)
    press_key(GBA_TO_KEY["A"], hold=hold, gap=gap)
    return _wait_for_ui_state("FIGHT_MENU", timeout=fight_menu_timeout)


# Recover a stuck fight menu and try reopening it
def _recover_fight_menu_and_reopen(
    hold: float,
    gap: float,
    fight_menu_timeout: float,
    recovery_attempts: int,
    main_menu_timeout: float,
) -> tuple[Optional[dict], bool]:
    
    for attempt in range(recovery_attempts):
        print(
            f"[FIGHT_RECOVERY] attempt {attempt + 1}/{recovery_attempts} "
            f"-> {FIGHT_MENU_RECOVERY}"
        )

        send_gba_sequence(FIGHT_MENU_RECOVERY, hold=hold, gap=gap, initial_wait=0.0)

        fight_state = _wait_for_ui_state("FIGHT_MENU", timeout=fight_menu_timeout)
        if fight_state is None:
            print("[FIGHT_RECOVERY] FIGHT_MENU not reached after recovery sequence.")
            continue

        print("[FIGHT_RECOVERY] FIGHT_MENU reached. Pressing B to return to MAIN_MENU.")
        press_key(GBA_TO_KEY["B"], hold=hold, gap=gap)

        main_state = _wait_for_ui_state("MAIN_MENU", timeout=main_menu_timeout)
        if main_state is None:
            print("[FIGHT_RECOVERY] Could not confirm MAIN_MENU after pressing B.")
            continue

        fight_state = _try_open_fight_menu(
            hold=hold,
            gap=gap,
            fight_menu_timeout=fight_menu_timeout,
        )
        if fight_state is not None:
            return fight_state, False

        print("[FIGHT_RECOVERY] Re-open attempt from MAIN_MENU failed.")

    return None, True


# Execute a fight action by selecting a move in the fight menu
def execute_fight(
    move_index: int,
    state: dict,
    hold: float = 0.05,
    gap: float = 0.08,
    initial_wait: float = 0.0,
    fight_menu_timeout: float = 2.5,
    cursor_timeout: float = 1.5,
    recovery_attempts: int = 3,
    main_menu_timeout: float = 1.5,
) -> tuple[bool, Optional[str], bool]:
    """
    Returns:
      (action_ok, last_cursor_or_target_name, must_truncate_episode)
    """
    available = get_available_moves(state)
    if move_index not in available:
        print(f"[FIGHT] Move {move_index} unavailable (PP=0 or missing).")
        return False, None, False

    target_name = _target_move_name_from_action(state, move_index)
    if not target_name:
        print(f"[FIGHT] Could not resolve target move name for index {move_index}.")
        return False, None, False

    print(f"[FIGHT] target_index={move_index} target_name={target_name}")

    if initial_wait > 0:
        time.sleep(initial_wait)

    # Always start by normalizing the menu before opening FIGHT.
    fight_state = _try_open_fight_menu(
        hold=hold,
        gap=gap,
        fight_menu_timeout=fight_menu_timeout,
    )

    if fight_state is None:
        print("[FIGHT] FIGHT_MENU not reached after B B UP UP + A. Starting recovery.")
        fight_state, must_truncate = _recover_fight_menu_and_reopen(
            hold=hold,
            gap=gap,
            fight_menu_timeout=fight_menu_timeout,
            recovery_attempts=recovery_attempts,
            main_menu_timeout=main_menu_timeout,
        )
        if fight_state is None:
            print("[FIGHT] Could not safely reach FIGHT_MENU after recovery attempts.")
            return False, None, must_truncate

    current_cursor = _wait_for_fight_cursor(timeout=cursor_timeout)
    if not current_cursor:
        print("[FIGHT] Cursor move name not detected in FIGHT_MENU. Backing out with B.")
        press_key(GBA_TO_KEY["B"], hold=hold, gap=gap)
        return False, None, False

    print(f"[FIGHT] current_cursor={current_cursor}")

    # Confirm immediately if the cursor is already on the target move
    if current_cursor == target_name:
        time.sleep(0.10)
        press_key(GBA_TO_KEY["A"], hold=hold, gap=gap)
        return True, target_name, False

    # Search the target move by moving the fight cursor
    for attempt in range(2):
        for direction in FIGHT_SEARCH_STEPS:
            previous_cursor = current_cursor

            press_key(GBA_TO_KEY[direction], hold=hold, gap=gap)
            new_cursor = _wait_for_fight_cursor(
                timeout=cursor_timeout,
                previous_cursor=previous_cursor,
            )

            if new_cursor is not None:
                current_cursor = new_cursor
                print(f"[FIGHT] moved {direction} -> cursor={current_cursor}")
            else:
                print(f"[FIGHT] moved {direction} but no cursor update detected.")

            if current_cursor == target_name:
                time.sleep(0.10)
                press_key(GBA_TO_KEY["A"], hold=hold, gap=gap)
                return True, target_name, False

    # Exit the fight menu if the target move was not found
    print(f"[FIGHT] Failed to find cursor on target move {target_name}. Backing out with B.")
    press_key(GBA_TO_KEY["B"], hold=hold, gap=gap)
    return False, current_cursor, False


# Execute a normal switch action
def execute_switch(
    party_position: int,
    state: dict,
    hold: float = 0.05,
    gap: float = 0.08,
    initial_wait: float = 0.0,
    team_order: Optional[list[str]] = None,
    available_positions: Optional[list[int]] = None,
) -> bool:
    party_position = int(party_position)
    allowed_positions = _validated_available_positions(available_positions)

    # Validate the requested position
    if allowed_positions is not None:
        if party_position not in allowed_positions:
            print(f"[SWITCH] Position {party_position} unavailable.")
            return False
    else:
        available = get_available_switches(state, team_order=team_order)
        if party_position not in available:
            print(f"[SWITCH] Position {party_position} unavailable (fainted or active).")
            return False

    # Resolve the target Pokémon name
    chosen_name = _name_at_position(team_order, party_position)
    if not chosen_name:
        chosen_name = _pokemon_name_at_position(state, party_position, team_order=team_order)

    # Resolve the input sequence
    action_key = f"switch_{party_position}"
    seq = ACTIONS_SWITCH.get(action_key)
    if not seq:
        print(f"[SWITCH] No sequence for {action_key}.")
        return False

    print(
        f"[SWITCH] {action_key} "
        f"target_position={party_position} "
        f"target_name={chosen_name} -> {seq}"
    )
    # Send the switch sequence
    send_gba_sequence(
        seq,
        hold=hold,
        gap=gap,
        initial_wait=initial_wait,
        extra_waits_after_index={1: 0.75},   # after the A, before RIGHT
    )
    return True


# Execute a replacement after our Pokémon faints
def execute_faint_replace(
    party_position: int,
    state: dict,
    hold: float = 0.05,
    gap: float = 0.08,
    initial_wait: float = 0.0,
    team_order: Optional[list[str]] = None,
    available_positions: Optional[list[int]] = None,
) -> bool:
    party_position = int(party_position)
    allowed_positions = _validated_available_positions(available_positions)

    # Validate the requested position
    if allowed_positions is not None:
        if party_position not in allowed_positions:
            print(f"[FAINT] Position {party_position} unavailable.")
            return False
    else:
        available = get_available_switches(state, team_order=team_order)
        if party_position not in available:
            print(f"[FAINT] Position {party_position} unavailable.")
            return False

    # Resolve the target Pokémon name
    chosen_name = _name_at_position(team_order, party_position)
    if not chosen_name:
        chosen_name = _pokemon_name_at_position(state, party_position, team_order=team_order)

    # Resolve the input sequence
    action_key = f"send_{party_position}"
    seq = FAINT_REPLACE.get(action_key)
    if not seq:
        print(f"[FAINT] No sequence for {action_key}.")
        return False

    print(
        f"[FAINT] {action_key} "
        f"target_position={party_position} "
        f"target_name={chosen_name} -> {seq}"
    )
    # Send the faint replacement sequence
    send_gba_sequence(
        seq,
        hold=hold,
        gap=gap,
        initial_wait=initial_wait,
        extra_waits_after_index={0: 0.75},   # after first A, before RIGHT
    )
    return True


# Execute the prompt shown after the opponent faints
def execute_opp_faint_prompt(
    action: int,
    state: dict,
    hold: float = 0.05,
    gap: float = 0.08,
    initial_wait: float = 0.0,
    team_order: Optional[list[str]] = None,
    available_positions: Optional[list[int]] = None,
) -> bool:
    # Keep the current active Pokémon
    if action == 9:
        own_name = ((state.get("own_active") or {}).get("name") or None)
        seq = OPP_FAINT_PROMPT["keep"]
        print(f"[OPP_FAINT] keep target_position=1 target_name={own_name} -> {seq}")
        send_gba_sequence(seq, hold=hold, gap=gap, initial_wait=initial_wait)
        return True

    # Convert action index into battle position
    party_position = int(action) - 2   # action4->pos2, ..., action8->pos6
    allowed_positions = _validated_available_positions(available_positions)

    # Validate the requested position
    if allowed_positions is not None:
        if party_position not in allowed_positions:
            print(f"[OPP_FAINT] Position {party_position} unavailable for action={action}.")
            return False
    else:
        available = get_available_switches(state, team_order=team_order)
        if party_position not in available:
            print(f"[OPP_FAINT] Position {party_position} unavailable for action={action}.")
            return False
    
    # Resolve the target Pokémon name
    chosen_name = _name_at_position(team_order, party_position)
    if not chosen_name:
        chosen_name = _pokemon_name_at_position(state, party_position, team_order=team_order)

    # Resolve the input sequence
    action_key = f"yes_send_{party_position}"
    seq = OPP_FAINT_PROMPT.get(action_key)
    if not seq:
        print(f"[OPP_FAINT] No sequence for {action_key}.")
        return False

    print(
        f"[OPP_FAINT] {action_key} "
        f"target_position={party_position} "
        f"target_name={chosen_name} -> {seq}"
    )
    # Send the opponent faint prompt sequence
    send_gba_sequence(
        seq,
        hold=hold,
        gap=gap,
        initial_wait=initial_wait,
        extra_waits_after_index={1: 0.75},   # after second A, before RIGHT
    )
    return True