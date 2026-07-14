import time
import json
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Union

import numpy as np
import gymnasium as gym
import pydirectinput as pdi

from . import action_executor as ae
from .paths import STATE_PATH


# Define the FireRed battle environment
class FireRedBattleEnv(gym.Env):
    # Define Gym metadata
    metadata = {"render_modes": []}

    # Initialize the environment and all runtime parameters
    def __init__(
        self,
        state_path: Union[str, Path] = STATE_PATH,
        load_state_hotkey: str = "f1",
        cooldown_frames: int = 200,
        fps: int = 60,
        input_hold: float = 0.05,
        input_gap: float = 1.50,          # 90 frames at 60 fps
        poll: float = 0.05,
        turn_timeout: float = 30.0,
        shaped_reward: bool = True,
        auto_skip_dialogues: bool = True,
        skip_key: str = "j",
        skip_interval: float = 0.25,
        enable_input: bool = True,
        end_battle_timeout: float = 2.0,
        menu_delay_frames: int = 1,
        menu_delay_fps: int = 60,
        input_delay_frames: int = 90,
        prompt_ignore_seconds: float = 10.0,
        substitute_skip_delay: float = 1.0,
        faint_replace_delay_seconds: float = 7.0,
        repeated_action_threshold: int = 3,
        recovery_penalty: float = 0.10,
        fight_menu_stall_seconds: float = 15.0,
        faint_no_progress_timeout_seconds: float = 20.0,
        recovery_attempts: int = 5,
    ):
        super().__init__()

        # Store the fixed initial team order
        self._initial_team_order = ["PIKACHU", "BLASTOISE", "CHARIZARD", "VENUSAUR", "GENGAR", "MACHAMP"]
        self._team_order = list(self._initial_team_order)

        # Store file and timing settings
        self.state_path = Path(state_path)
        self.load_state_hotkey = load_state_hotkey
        self.cooldown_sec = cooldown_frames / fps
        self.fps = fps

        # Store input timing settings
        self.input_hold = input_hold
        self.input_gap = input_gap
        self.input_delay_sec = float(input_delay_frames) / float(fps)

        # Store general environment settings
        self.poll = poll
        self.turn_timeout = turn_timeout
        self.shaped_reward = shaped_reward

        # Store dialogue skipping settings
        self.auto_skip_dialogues = auto_skip_dialogues
        self.skip_key = skip_key
        self.skip_interval = skip_interval
        self._last_skip_time = 0.0

        # Store battle flow timing settings
        self.enable_input = enable_input
        self.end_battle_timeout = end_battle_timeout
        self.menu_delay_sec = float(menu_delay_frames) / float(menu_delay_fps)

        # Store extra prompt and substitute handling settings
        self.prompt_ignore_seconds = prompt_ignore_seconds
        self.substitute_skip_delay = substitute_skip_delay

        # Define action and observation spaces
        self.action_space = gym.spaces.Discrete(11)
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(6 + 4 + 5,), dtype=np.float32)

        # Store state tracking variables
        self._prev_state: Optional[dict] = None
        self._last_mtime: float = 0.0

        # Store temporary ignore windows for noisy prompts
        self._ignore_switch_prompt_until: float = 0.0
        self._ignore_own_faint_until: float = 0.0

        # Store the last reliable team snapshot
        # We use it when state.team becomes transiently wrong during
        # OWN_FAINT_TEXT / SWITCH_PROMPT.
        self._stable_team_snapshot: dict[str, dict[str, Any]] = {}

        # Store recovery and repetition control settings
        self.faint_replace_delay_seconds = float(faint_replace_delay_seconds)
        self.faint_no_progress_timeout_seconds = float(faint_no_progress_timeout_seconds)
        self.repeated_action_threshold = int(repeated_action_threshold)
        self.recovery_penalty = float(recovery_penalty)
        self.recovery_attempts = int(recovery_attempts)
        self._last_repeat_signature = None
        self._repeat_count = 0

        # Store fight menu stall watchdog state
        self.fight_menu_stall_seconds = float(fight_menu_stall_seconds)
        self._fight_menu_stall_cursor = None
        self._fight_menu_stall_since = None

    # Normalize a Pokémon name
    @staticmethod
    def _norm_name(name: Optional[str]) -> str:
        return str(name or "").strip().upper()

    # Reset the dynamic team order to the initial order
    def _reset_team_order(self) -> None:
        self._team_order = list(self._initial_team_order)
        self._stable_team_snapshot = {}

    # Copy a team Pokémon entry into a normalized dictionary
    def _copy_team_mon(self, mon: dict) -> dict:
        return {
            "name": self._norm_name(mon.get("name")),
            "position": int(mon.get("position", 0) or 0),
            "hp_percent": int(mon.get("hp_percent", 0) or 0),
            "status": mon.get("status", "OTHER"),
            "moves": list(mon.get("moves") or []),
        }

    # Format the current battle order for debugging
    def _format_battle_order(self, s: dict) -> str:
        own = s.get("own_active") or {}
        own_name = self._norm_name(own.get("name"))
        own_hp = int(own.get("hp_percent", 0) or 0)

        parts = []
        for pos, name in enumerate(self._team_order, start=1):
            norm_name = self._norm_name(name)
            mon = self._find_team_mon_by_name(s, norm_name)

            hp = 0
            if mon is not None:
                hp = int(mon.get("hp_percent", 0) or 0)

            # Always trust own_active for the currently shown active Pokémon
            if norm_name == own_name:
                hp = own_hp

            tags = []
            if norm_name == own_name:
                tags.append("ACTIVE")

            if hp <= 0:
                tags.append("K.O.")
            else:
                tags.append(f"{hp}%")

            parts.append(f"{pos}:{norm_name} [{' | '.join(tags)}]")

        return " || ".join(parts)

    # Follow state transitions after an action and collect a trace
    def _follow_action_transitions(
        self,
        first_state: Optional[dict],
        prev_active_name: Optional[str],
        executed_switch_like_action: bool,
        max_seconds: float = 8.0,
    ):
        trace: list[dict] = []
        seen: set[tuple] = set()
        deadline = time.time() + max_seconds

        current = first_state or self._read_state() or {}
        previous_active = self._norm_name(prev_active_name)
        switched_order_once = False

        # Define the UI states that reliably confirm a switch
        # UNKNOWN / OWN_FAINT_TEXT / SWITCH_PROMPT are too noisy.
        reliable_switch_ui = {
            "GO_POKEMON",
            "MAIN_MENU",
            "FIGHT_MENU",
            "ATTACK_TEXT",
            "DIALOGUE",
            "SUPER_EFFECTIVE",
            "OPP_KO_TEXT_1",
            "OPP_KO_TEXT_2",
        }

        # Track candidate switch confirmations
        # GO_POKEMON and MAIN_MENU are strong confirmations.
        switch_scores: dict[str, int] = {}

        # Update team order if a real switch is confirmed
        def maybe_update_order_from_state(s: dict) -> None:
            nonlocal previous_active, switched_order_once

            if not executed_switch_like_action or switched_order_once or not s:
                return

            ui = str(s.get("ui_state") or "UNKNOWN")
            if ui not in reliable_switch_ui:
                return

            own = s.get("own_active") or {}
            own_name = self._norm_name(own.get("name"))
            own_hp = int(own.get("hp_percent", 0) or 0)

            if not self._is_known_team_name(previous_active):
                return
            if not self._is_known_team_name(own_name):
                return
            if own_name == previous_active:
                return
            if own_hp <= 0:
                return

            # Increase confirmation score for the observed switched Pokémon
            weight = 2 if ui in ("GO_POKEMON", "MAIN_MENU") else 1
            switch_scores[own_name] = switch_scores.get(own_name, 0) + weight

            # Threshold 2 means:
            # - one GO_POKEMON is enough
            # - one MAIN_MENU is enough
            # - or two weaker reliable observations
            if switch_scores[own_name] >= 2:
                self._swap_team_order(previous_active, own_name)
                previous_active = own_name
                switched_order_once = True

        # Add a new state to the trace if it is distinct enough
        def push_state(s: dict) -> None:
            if not s:
                return

            self._maybe_refresh_team_snapshot(s)
            maybe_update_order_from_state(s)

            ui = str(s.get("ui_state") or "UNKNOWN")
            own_name = self._norm_name((s.get("own_active") or {}).get("name"))
            opp_name = self._norm_name((s.get("opponent_active") or {}).get("name"))
            tc = s.get("turn_context") or {}

            sig = (
                ui,
                own_name,
                opp_name,
                str(tc.get("cursor_move_name") or ""),
                str(tc.get("last_move_name") or ""),
                int((s.get("own_active") or {}).get("hp_percent", -1) or -1),
                int((s.get("opponent_active") or {}).get("hp_percent", -1) or -1),
            )

            if sig not in seen:
                trace.append(s)
                seen.add(sig)

        # Keep consuming states until a decision point, terminal state, or timeout
        while True:
            if current:
                push_state(current)

                if self._is_done(current):
                    return current, trace

                if self._should_force_advance_post_win(current):
                    self._maybe_skip_dialogue(current)
                else:
                    if self._maybe_back_out_of_stuck_fight_menu(current):
                        time.sleep(self.poll)
                        continue

                    ui = str(current.get("ui_state") or "UNKNOWN")
                    if ui in ("MAIN_MENU", "OWN_FAINT_TEXT", "SWITCH_PROMPT"):
                        return current, trace

            if time.time() >= deadline:
                break

            nxt = self._wait_for_new_state(timeout=self.poll * 4)
            if not nxt:
                nxt = self._read_state()
                if not nxt:
                    break

            current = nxt

        final_state = current or self._read_state() or {}
        if final_state:
            push_state(final_state)

        return final_state, trace

    # Reset repeat-action tracking
    def _clear_repeat_guard(self) -> None:
        self._last_repeat_signature = None
        self._repeat_count = 0

    # Build a signature used to detect repeated stuck situations
    def _make_repeat_signature(self, mode: str, action: int, s: dict):

        if mode == "FORCED_REPLACE" and 4 <= action <= 8:
            return ("FAINT",)

        if mode == "OPP_FAINT_PROMPT" and 4 <= action <= 8:
            dynamic_pos = action - 2
            target_name = self._norm_name(self._get_name_at_dynamic_position(dynamic_pos))
            return ("OPP_FAINT", dynamic_pos, target_name)

        if mode == "NORMAL" and 4 <= action <= 8:
            dynamic_pos = action - 2
            target_name = self._norm_name(self._get_name_at_dynamic_position(dynamic_pos))
            return ("SWITCH", dynamic_pos, target_name)

        return None

    # Update the repeat-action counter
    def _update_repeat_guard(self, signature) -> int:
        if signature is None:
            self._clear_repeat_guard()
            return 0

        if signature == self._last_repeat_signature:
            self._repeat_count += 1
        else:
            self._last_repeat_signature = signature
            self._repeat_count = 1

        return self._repeat_count

    # Wait until a forced replacement leads back to MAIN_MENU or battle end
    def _wait_for_forced_replace_progress(
        self,
        timeout: float,
        prev_active_name: Optional[str],
    ) -> tuple[dict, bool]:

        deadline = time.time() + timeout
        last = self._read_state() or {}

        while time.time() < deadline:
            s = self._wait_for_new_state(timeout=self.poll * 4)
            if not s:
                s = self._read_state() or {}

            if not s:
                time.sleep(self.poll)
                continue

            last = s
            self._maybe_refresh_team_snapshot(s)

            if self._is_done(s):
                return s, True

            ui = str(s.get("ui_state") or "UNKNOWN")
            if ui == "MAIN_MENU":
                return s, True

            time.sleep(self.poll)

        return last, False

    # Wait until faint recovery reaches MAIN_MENU or battle end
    def _wait_for_faint_recovery_result(
        self,
        timeout: float,
        prev_active_name: Optional[str],
    ) -> tuple[dict, bool]:

        deadline = time.time() + timeout
        last = self._read_state() or {}

        while time.time() < deadline:
            s = self._wait_for_new_state(timeout=self.poll * 4)
            if not s:
                s = self._read_state() or {}

            if not s:
                time.sleep(self.poll)
                continue

            last = s
            self._maybe_refresh_team_snapshot(s)

            if self._is_done(s):
                return s, True

            ui = str(s.get("ui_state") or "UNKNOWN")
            if ui == "MAIN_MENU":
                return s, True

            time.sleep(self.poll)

        return last, False

    # Run faint recovery multiple times if needed
    def _execute_faint_recovery_with_retry(self, prev_active_name: Optional[str]) -> tuple[dict, bool]:
   
        state_after = self._read_state() or {}

        for attempt in range(self.recovery_attempts):
            print(f"[RECOVERY] FAINT_STUCK attempt {attempt + 1}/{self.recovery_attempts}")

            ae.execute_recovery(
                "FAINT_STUCK",
                hold=self.input_hold,
                gap=self.input_gap,
                initial_wait=0.0,
            )
            self._ignore_own_faint_until = time.time() + self.prompt_ignore_seconds
            self._clear_repeat_guard()

            state_after, recovered = self._wait_for_faint_recovery_result(
                timeout=self.faint_no_progress_timeout_seconds,
                prev_active_name=prev_active_name,
            )

            if recovered:
                return state_after, True

            print(
                f"[RECOVERY] FAINT_STUCK attempt {attempt + 1} did not recover "
                f"within {self.faint_no_progress_timeout_seconds:.1f}s."
            )

        return state_after, False

    # Run a generic recovery multiple times if needed
    def _execute_recovery_with_retry(self, kind: str, timeout: float) -> tuple[dict, bool]:

        state_after = self._read_state() or {}

        for attempt in range(self.recovery_attempts):
            print(f"[RECOVERY] {kind} attempt {attempt + 1}/{self.recovery_attempts}")

            ae.execute_recovery(
                kind,
                hold=self.input_hold,
                gap=self.input_gap,
                initial_wait=0.0,
            )

            if kind == "OPP_FAINT_STUCK":
                self._ignore_switch_prompt_until = time.time() + self.prompt_ignore_seconds

            self._clear_repeat_guard()

            deadline = time.time() + timeout
            while time.time() < deadline:
                s = self._wait_for_new_state(timeout=self.poll * 4)
                if not s:
                    s = self._read_state() or {}

                if not s:
                    time.sleep(self.poll)
                    continue

                state_after = s
                self._maybe_refresh_team_snapshot(s)

                if self._is_done(s):
                    return s, True

                ui = str(s.get("ui_state") or "UNKNOWN")
                if ui == "MAIN_MENU":
                    return s, True

                time.sleep(self.poll)

            print(f"[RECOVERY] {kind} attempt {attempt + 1} did not recover within {timeout:.1f}s.")

        return state_after, False

    # Reset the fight menu stall watchdog
    def _reset_fight_menu_stall_watchdog(self) -> None:
        self._fight_menu_stall_cursor = None
        self._fight_menu_stall_since = None

    # Back out of the fight menu if the cursor is stuck too long
    def _maybe_back_out_of_stuck_fight_menu(self, s: dict) -> bool:

        if not self.enable_input:
            return False
        if not s:
            self._reset_fight_menu_stall_watchdog()
            return False
        if not s.get("in_battle", False):
            self._reset_fight_menu_stall_watchdog()
            return False
        if self._is_done(s):
            self._reset_fight_menu_stall_watchdog()
            return False

        ui = str(s.get("ui_state") or "UNKNOWN")
        if ui != "FIGHT_MENU":
            self._reset_fight_menu_stall_watchdog()
            return False

        cursor = str(((s.get("turn_context") or {}).get("cursor_move_name")) or "")
        if not cursor:
            self._reset_fight_menu_stall_watchdog()
            return False

        now = time.time()

        if cursor != self._fight_menu_stall_cursor:
            self._fight_menu_stall_cursor = cursor
            self._fight_menu_stall_since = now
            return False

        if self._fight_menu_stall_since is None:
            self._fight_menu_stall_since = now
            return False

        if (now - self._fight_menu_stall_since) >= self.fight_menu_stall_seconds:
            print(f"[FIGHT_STALL] Cursor '{cursor}' stuck for {self.fight_menu_stall_seconds:.1f}s -> pressing B")
            ae.press_key(ae.GBA_TO_KEY["B"], hold=self.input_hold, gap=self.input_gap)
            self._reset_fight_menu_stall_watchdog()
            return True

        return False

    # Check whether a state is reliable enough to refresh the team snapshot
    def _snapshot_source_is_reliable(self, s: dict) -> bool:
        if not s:
            return False
        if not s.get("in_battle", False):
            return False

        ui = str(s.get("ui_state") or "UNKNOWN")

        # Never trust prompt / transient states for rebuilding the whole team snapshot.
        if ui in ("OWN_FAINT_TEXT", "SWITCH_PROMPT", "UNKNOWN"):
            return False

        team = s.get("team") or []
        if not team:
            return False

        seen = set()
        for mon in team:
            name = self._norm_name(mon.get("name"))
            if not name:
                return False
            if name in seen:
                return False
            seen.add(name)

        # If we know the active mon, the team snapshot must agree with own_active.
        own = s.get("own_active") or {}
        own_name = self._norm_name(own.get("name"))
        if own_name:
            team_by_name = {
                self._norm_name(mon.get("name")): mon
                for mon in team
                if self._norm_name(mon.get("name"))
            }
            mon = team_by_name.get(own_name)
            if mon is None:
                return False

            own_hp = int(own.get("hp_percent", 0) or 0)
            team_hp = int(mon.get("hp_percent", 0) or 0)

            # If own_active says the current mon is alive, but team says K.O.,
            # this state is corrupted and must not refresh the stable snapshot.
            if own_hp > 0 and team_hp <= 0:
                return False

        return True

    # Refresh the stable team snapshot from a reliable state
    def _maybe_refresh_team_snapshot(self, s: dict) -> None:
        if not self._snapshot_source_is_reliable(s):
            return

        snap: dict[str, dict[str, Any]] = {}

        for mon in (s.get("team") or []):
            name = self._norm_name(mon.get("name"))
            if not name:
                continue
            snap[name] = self._copy_team_mon(mon)

        # own_active is usually the most reliable source for the currently active mon
        own = s.get("own_active") or {}
        own_name = self._norm_name(own.get("name"))
        if own_name:
            cur = dict(snap.get(own_name, {}))
            cur["name"] = own_name
            cur["hp_percent"] = int(own.get("hp_percent", cur.get("hp_percent", 0)) or 0)
            cur["status"] = own.get("status", cur.get("status", "OTHER"))
            cur["moves"] = list(own.get("moves") or cur.get("moves") or [])
            snap[own_name] = cur

        if snap:
            self._stable_team_snapshot = snap

    # Find a team Pokémon by name using live state or cached snapshot
    def _find_team_mon_by_name(self, s: dict, name: str) -> Optional[dict]:
        want = self._norm_name(name)
        if not want:
            return None

        own = (s.get("own_active") or {})
        own_name = self._norm_name(own.get("name"))

        # Read the Pokémon entry from the stable snapshot cache
        def _from_cache() -> Optional[dict]:
            cached = self._stable_team_snapshot.get(want)
            if cached is None:
                return None

            out = dict(cached)

            # If this mon is the currently shown active one,
            # own_active overrides HP / status / moves.
            if own_name == want:
                out["hp_percent"] = int(own.get("hp_percent", out.get("hp_percent", 0)) or 0)
                out["status"] = own.get("status", out.get("status", "OTHER"))
                out["moves"] = list(own.get("moves") or out.get("moves") or [])

            return out

        # If this state is not reliable, prefer the stable snapshot.
        if not self._snapshot_source_is_reliable(s):
            cached = _from_cache()
            if cached is not None:
                return cached

        # Reliable state: use live team first.
        for mon in (s.get("team") or []):
            if self._norm_name(mon.get("name")) == want:
                out = dict(mon)

                # Keep active mon aligned with own_active.
                if own_name == want:
                    out["hp_percent"] = int(own.get("hp_percent", out.get("hp_percent", 0)) or 0)
                    out["status"] = own.get("status", out.get("status", "OTHER"))
                    out["moves"] = list(own.get("moves") or out.get("moves") or [])

                return out

        # Final fallback
        return _from_cache()

    # Get all currently valid dynamic switch positions
    def _get_dynamic_switch_positions(self, s: dict) -> list[int]:
        own_name = self._norm_name((s.get("own_active") or {}).get("name"))
        out: list[int] = []

        for idx, name in enumerate(self._team_order, start=1):
            if idx == 1:
                continue

            norm_name = self._norm_name(name)
            if not norm_name or norm_name == own_name:
                continue

            mon = self._find_team_mon_by_name(s, norm_name)
            if mon is None:
                continue
            if int(mon.get("hp_percent", 0) or 0) <= 0:
                continue

            out.append(idx)

        return out

    # Get the Pokémon name at a dynamic battle position
    def _get_name_at_dynamic_position(self, position: int) -> Optional[str]:
        if 1 <= int(position) <= len(self._team_order):
            return self._team_order[int(position) - 1]
        return None

    # Swap two Pokémon in the dynamic team order
    def _swap_team_order(self, active_name: Optional[str], chosen_name: Optional[str]) -> None:
        a = self._norm_name(active_name)
        b = self._norm_name(chosen_name)

        if not a or not b or a == b:
            return
        if a not in self._team_order or b not in self._team_order:
            return

        ia = self._team_order.index(a)
        ib = self._team_order.index(b)
        self._team_order[ia], self._team_order[ib] = self._team_order[ib], self._team_order[ia]

    # Check whether a name belongs to the known player team
    def _is_known_team_name(self, name: Optional[str]) -> bool:
        return self._norm_name(name) in self._initial_team_order

    # File and state helpers
    def _read_state(self) -> dict:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    # Wait until the state file changes and a new state is available
    def _wait_for_new_state(self, timeout: float = 5.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.state_path.exists():
                mtime = self.state_path.stat().st_mtime
                if mtime > self._last_mtime:
                    self._last_mtime = mtime
                    s = self._read_state()
                    if s and ("in_battle" in s):
                        self._maybe_refresh_team_snapshot(s)
                        return s
            time.sleep(self.poll)

        s = self._read_state()
        if s and ("in_battle" in s):
            self._maybe_refresh_team_snapshot(s)
            return s
        return {}

    # Terminal state helpers
    def _is_done(self, s: dict) -> bool:
        if not s:
            return False

        ui = str(s.get("ui_state") or "UNKNOWN")

        # Immediate terminal on explicit end texts
        if ui in ("END_WIN_TEXT", "END_LOSS_TEXT"):
            return True

        if bool(s.get("win", False)) or bool(s.get("loss", False)):
            return True

        if int(s.get("battle_outcome_code", 0) or 0) != 0:
            return True

        in_battle = s.get("in_battle", None)
        now = time.time()
        if in_battle is False:
            if not hasattr(self, "_out_of_battle_since") or self._out_of_battle_since is None:
                self._out_of_battle_since = now
            return (now - self._out_of_battle_since) >= self.end_battle_timeout

        self._out_of_battle_since = None
        return False

    # Infer the terminal reward from the final state
    def _infer_terminal_reward(self, s: dict) -> float:
        ui = str(s.get("ui_state") or "UNKNOWN")

        if ui == "END_WIN_TEXT" or bool(s.get("win", False)):
            return 100.0
        if ui == "END_LOSS_TEXT" or bool(s.get("loss", False)):
            return -100.0
        return 0.0

    # Mode detection helpers
    def _detect_mode(self, s: dict) -> str:
        if not s.get("in_battle", False) or self._is_done(s):
            return "NORMAL"

        ui = str(s.get("ui_state") or "UNKNOWN")

        if ui == "OWN_FAINT_TEXT":
            return "FORCED_REPLACE"

        if ui == "SWITCH_PROMPT":
            own_hp = int(((s.get("own_active") or {}).get("hp_percent", 0) or 0))
            if own_hp <= 0:
                return "FORCED_REPLACE"
            return "OPP_FAINT_PROMPT"

        if ui == "MAIN_MENU":
            return "NORMAL"

        return "WAIT"

    # Check whether the current state is a decision point
    def _is_decision_state(self, s: dict) -> bool:
        ui = str(s.get("ui_state") or "UNKNOWN")
        return ui in ("MAIN_MENU", "OWN_FAINT_TEXT", "SWITCH_PROMPT")

    # Check whether the battle should be auto-advanced after a win
    def _should_force_advance_post_win(self, s: dict) -> bool:
        return bool((s or {}).get("opponent_all_fainted", False)) and not self._is_done(s)

    # Special dialogue skipping helpers
    def _skip_substitute_text_if_needed(self, s: dict) -> bool:
        if not self.enable_input or not self.auto_skip_dialogues:
            return False
        if not s.get("in_battle", False) or self._is_done(s):
            return False

        ui = str(s.get("ui_state") or "UNKNOWN")
        if ui not in ("SUBSTITUTE_DAMAGE_TEXT_1", "SUBSTITUTE_DAMAGE_TEXT_2"):
            return False

        now = time.time()
        if now - self._last_skip_time < self.skip_interval:
            return False

        time.sleep(self.substitute_skip_delay)
        ae.press_key(ae.GBA_TO_KEY["A"], hold=self.input_hold, gap=self.input_gap)
        self._last_skip_time = time.time()
        return True

    # Skip non-decision dialogues automatically when allowed
    def _maybe_skip_dialogue(self, s: dict) -> None:
        if not self.enable_input or not self.auto_skip_dialogues:
            return
        if not s.get("in_battle", False) or self._is_done(s):
            return

        ui = str(s.get("ui_state") or "UNKNOWN")
        now = time.time()

        # After all opponent Pokémon are fainted, just mash A until battle ends.
        if self._should_force_advance_post_win(s):
            if now - self._last_skip_time >= self.skip_interval:
                ae.press_key(ae.GBA_TO_KEY["A"], hold=self.input_hold, gap=self.input_gap)
                self._last_skip_time = time.time()
            return

        # Do not auto-skip these: they are decision states handled by the agent
        if ui in ("MAIN_MENU", "FIGHT_MENU", "OWN_FAINT_TEXT", "SWITCH_PROMPT", "SUPER_EFFECTIVE"):
            return

        if self._skip_substitute_text_if_needed(s):
            return

        if now - self._last_skip_time < self.skip_interval:
            return

        if ui in (
            "GO_POKEMON",
            "OPP_KO_TEXT_1",
            "OPP_KO_TEXT_2",
            "ATTACK_TEXT",
            "DIALOGUE",
            "PIKACHU_PARALYZED_FOE",
        ):
            ae.press_key(ae.GBA_TO_KEY["A"], hold=self.input_hold, gap=self.input_gap)
            self._last_skip_time = time.time()

    # Wait until the next decision point or terminal state
    def _wait_for_decision_or_end(self) -> dict:
        deadline = time.time() + self.turn_timeout
        last = {}

        while time.time() < deadline:
            s = self._wait_for_new_state(timeout=self.poll * 4)
            if s:
                last = s

            if not s:
                time.sleep(self.poll)
                continue

            if self._is_done(s):
                self._maybe_refresh_team_snapshot(s)
                return s

            if self._should_force_advance_post_win(s):
                self._maybe_skip_dialogue(s)
                time.sleep(self.poll)
                continue

            ui = str(s.get("ui_state") or "UNKNOWN")
            now = time.time()

            if self._maybe_back_out_of_stuck_fight_menu(s):
                time.sleep(self.poll)
                continue

            if ui == "MAIN_MENU":
                time.sleep(self.menu_delay_sec)
                out = self._read_state() or s
                self._maybe_refresh_team_snapshot(out)
                return out

            if ui == "OWN_FAINT_TEXT":
                if now >= self._ignore_own_faint_until:
                    time.sleep(self.menu_delay_sec)
                    out = self._read_state() or s
                    self._maybe_refresh_team_snapshot(out)
                    return out

            if ui == "SWITCH_PROMPT":
                if now >= self._ignore_switch_prompt_until:
                    time.sleep(self.menu_delay_sec)
                    out = self._read_state() or s
                    self._maybe_refresh_team_snapshot(out)
                    return out

            self._maybe_skip_dialogue(s)
            time.sleep(self.poll)

        out = last or self._read_state()
        self._maybe_refresh_team_snapshot(out)
        return out

    # Observation helpers
    @staticmethod
    def _status_to_id(status: str) -> float:
        mapping = {"OK": 0, "SLP": 1, "PSN": 2, "TOX": 3, "BRN": 4, "FRZ": 5, "PAR": 6, "OTHER": 7}
        return float(mapping.get(status or "OTHER", 7))

    # Convert a full state dictionary into a numeric observation vector
    def _obs_from_state(self, s: dict) -> np.ndarray:
        own = s.get("own_active") or {}
        opp = s.get("opponent_active") or {}
        ui = str(s.get("ui_state") or "UNKNOWN")

        own_hp = (own.get("hp_percent", 0) / 100.0)
        opp_hp = (opp.get("hp_percent", 0) / 100.0)
        own_status = self._status_to_id(own.get("status", "OTHER")) / 7.0
        opp_status = self._status_to_id(opp.get("status", "OTHER")) / 7.0

        our_turn = 1.0 if ui in ("MAIN_MENU", "OWN_FAINT_TEXT", "SWITCH_PROMPT") else 0.0
        in_battle = 1.0 if s.get("in_battle", False) else 0.0

        moves = own.get("moves") or []
        pp = [(m.get("pp", 0) / max(m.get("max_pp", 1), 1)) for m in moves[:4]]
        pp += [0.0] * (4 - len(pp))

        bench = [0.0] * 5
        for dynamic_pos in range(2, 7):
            name = self._get_name_at_dynamic_position(dynamic_pos)
            mon = self._find_team_mon_by_name(s, name or "")
            bench[dynamic_pos - 2] = (int(mon.get("hp_percent", 0) or 0) / 100.0) if mon else 0.0

        return np.array([own_hp, opp_hp, own_status, opp_status, our_turn, in_battle] + pp + bench, dtype=np.float32)

    # Action mask helpers
    def valid_action_mask(self, s: dict) -> np.ndarray:
        mask = np.zeros(self.action_space.n, dtype=np.int8)
        if not s.get("in_battle", False) or self._is_done(s):
            return mask

        if self._should_force_advance_post_win(s):
            return mask

        if not self._is_decision_state(s):
            return mask

        mode = self._detect_mode(s)
        available_switch_positions = self._get_dynamic_switch_positions(s)

        if mode == "FORCED_REPLACE":
            has_replacement = False
            for pos in available_switch_positions:
                if 2 <= pos <= 6:
                    mask[pos + 2] = 1   # pos2->action4, ..., pos6->action8
                    has_replacement = True

            # No valid replacement left: just advance the faint text
            if not has_replacement:
                mask[10] = 1   # ADVANCE_TEXT

            return mask

        if mode == "OPP_FAINT_PROMPT":
            mask[9] = 1   # KEEP_ACTIVE
            for pos in available_switch_positions:
                if 2 <= pos <= 6:
                    mask[pos + 2] = 1
            return mask

        available_moves = ae.get_available_moves(s)
        for i in range(4):
            mask[i] = 1 if i in available_moves else 0

        for pos in available_switch_positions:
            if 2 <= pos <= 6:
                mask[pos + 2] = 1

        return mask

    # Reward helpers
    def _compute_reward(self, prev: dict, cur: dict) -> float:
        if self._is_done(cur):
            return self._infer_terminal_reward(cur)

        if not self.shaped_reward or not prev:
            return 0.0

        prev_own = (prev.get("own_active") or {}).get("hp_percent", 0)
        prev_opp = (prev.get("opponent_active") or {}).get("hp_percent", 0)
        cur_own = (cur.get("own_active") or {}).get("hp_percent", 0)
        cur_opp = (cur.get("opponent_active") or {}).get("hp_percent", 0)

        prev_ui = str(prev.get("ui_state") or "UNKNOWN")
        cur_ui = str(cur.get("ui_state") or "UNKNOWN")

        opp_faint = (
            (prev_ui not in ("OPP_KO_TEXT_1", "OPP_KO_TEXT_2", "SWITCH_PROMPT"))
            and (cur_ui in ("OPP_KO_TEXT_1", "OPP_KO_TEXT_2", "SWITCH_PROMPT"))
        ) or (prev_opp > 0 and cur_opp == 0)

        own_faint = (
            (prev_ui != "OWN_FAINT_TEXT") and (cur_ui == "OWN_FAINT_TEXT")
        )

        r = (
            0.5 * ((prev_opp - cur_opp) / 100.0)
            - 0.5 * ((prev_own - cur_own) / 100.0)
            + 20.0 * (1.0 if opp_faint else 0.0)
            - 20.0 * (1.0 if own_faint else 0.0)
            - 0.01
        )
        return float(r)

    # Reset the environment at the beginning of an episode
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        self._reset_team_order()
        self._last_skip_time = 0.0
        self._ignore_switch_prompt_until = 0.0
        self._ignore_own_faint_until = 0.0
        self._clear_repeat_guard()
        self._reset_fight_menu_stall_watchdog()

        if self.enable_input:
            pdi.press(self.load_state_hotkey)
            time.sleep(self.cooldown_sec)

        s = self._wait_for_new_state(timeout=3.0)
        self._maybe_refresh_team_snapshot(s)
        self._prev_state = s
        return self._obs_from_state(s), {"state": s}

    # Execute one environment step
    def step(self, action: int, s_decision: Optional[dict] = None):
        if s_decision is None or not self._is_decision_state(s_decision):
            s_decision = self._wait_for_decision_or_end()

        # Handle already terminal states immediately
        if self._is_done(s_decision):
            obs = self._obs_from_state(s_decision)
            reward = self._compute_reward(self._prev_state or {}, s_decision)
            self._prev_state = s_decision
            return obs, reward, True, False, {
                "state": s_decision,
                "mode": "TERMINAL",
                "trace": [s_decision],
            }

        mode = self._detect_mode(s_decision)
        prev_active_name = self._norm_name((s_decision.get("own_active") or {}).get("name"))

        # Update repeated-action guard
        repeat_signature = self._make_repeat_signature(mode, action, s_decision)
        repeat_count = self._update_repeat_guard(repeat_signature)

        # Trigger recovery if too many repeated stuck actions are detected
        if repeat_signature is not None and repeat_count >= self.repeated_action_threshold:
            repeat_kind = repeat_signature[0]

            if repeat_kind == "FAINT":
                s_next, recovered = self._execute_faint_recovery_with_retry(prev_active_name)
                obs = self._obs_from_state(s_next)
                reward = -self.recovery_penalty + self._compute_reward(self._prev_state or {}, s_next)
                self._prev_state = s_next

                if not recovered:
                    return obs, reward, False, True, {
                        "state": s_next,
                        "mode": mode,
                        "trace": [s_next],
                        "recovery_triggered": True,
                        "recovery_kind": "FAINT",
                        "recovery_recovered": False,
                        "recovery_failed": True,
                        "repeat_guard_count": repeat_count,
                    }

                done = self._is_done(s_next)
                return obs, reward, done, False, {
                    "state": s_next,
                    "mode": mode,
                    "trace": [s_next],
                    "recovery_triggered": True,
                    "recovery_kind": "FAINT",
                    "recovery_recovered": True,
                    "repeat_guard_count": repeat_count,
                }

            elif repeat_kind == "SWITCH":
                s_next, recovered = self._execute_recovery_with_retry(
                    "SWITCH_STUCK",
                    timeout=10.0,
                )
                obs = self._obs_from_state(s_next)
                reward = -self.recovery_penalty + self._compute_reward(self._prev_state or {}, s_next)
                self._prev_state = s_next

                if not recovered:
                    return obs, reward, False, True, {
                        "state": s_next,
                        "mode": mode,
                        "trace": [s_next],
                        "recovery_triggered": True,
                        "recovery_kind": "SWITCH",
                        "recovery_recovered": False,
                        "recovery_failed": True,
                        "repeat_guard_count": repeat_count,
                    }

                done = self._is_done(s_next)
                return obs, reward, done, False, {
                    "state": s_next,
                    "mode": mode,
                    "trace": [s_next],
                    "recovery_triggered": True,
                    "recovery_kind": "SWITCH",
                    "recovery_recovered": True,
                    "repeat_guard_count": repeat_count,
                }

            elif repeat_kind == "OPP_FAINT":
                s_next, recovered = self._execute_recovery_with_retry(
                    "OPP_FAINT_STUCK",
                    timeout=10.0,
                )
                obs = self._obs_from_state(s_next)
                reward = -self.recovery_penalty + self._compute_reward(self._prev_state or {}, s_next)
                self._prev_state = s_next

                if not recovered:
                    return obs, reward, False, True, {
                        "state": s_next,
                        "mode": mode,
                        "trace": [s_next],
                        "recovery_triggered": True,
                        "recovery_kind": "OPP_FAINT",
                        "recovery_recovered": False,
                        "recovery_failed": True,
                        "repeat_guard_count": repeat_count,
                    }

                done = self._is_done(s_next)
                return obs, reward, done, False, {
                    "state": s_next,
                    "mode": mode,
                    "trace": [s_next],
                    "recovery_triggered": True,
                    "recovery_kind": "OPP_FAINT",
                    "recovery_recovered": True,
                    "repeat_guard_count": repeat_count,
                }

        # Spectator mode: wait without sending inputs
        if not self.enable_input:
            s_next = self._wait_for_decision_or_end()
            obs = self._obs_from_state(s_next)
            reward = self._compute_reward(self._prev_state or {}, s_next)
            done = self._is_done(s_next)
            self._prev_state = s_next
            return obs, reward, done, False, {
                "state": s_next,
                "mode": mode,
                "spectator": True,
                "trace": [s_next],
            }

        # Penalize invalid actions
        mask = self.valid_action_mask(s_decision)
        if mask[action] == 0:
            s_next = self._wait_for_decision_or_end()
            obs = self._obs_from_state(s_next)
            reward = -0.05 + self._compute_reward(self._prev_state or {}, s_next)
            done = self._is_done(s_next)
            self._prev_state = s_next
            return obs, reward, done, False, {
                "state": s_next,
                "invalid_action": True,
                "mode": mode,
                "trace": [s_next],
            }

        executed_switch_like_action = False
        action_ok = False
        prefetched_state = None

        # Handle forced replacements
        if mode == "FORCED_REPLACE":
            # ADVANCE_TEXT: used when all our Pokémon are K.O.
            if action == 10:
                ae.press_key(ae.GBA_TO_KEY["A"], hold=self.input_hold, gap=self.input_gap)
                action_ok = True
                executed_switch_like_action = False
                self._ignore_own_faint_until = time.time() + self.prompt_ignore_seconds
            else:
                party_position = action - 2   # action4->pos2, ..., action8->pos6

                confirmed_positions = self._get_dynamic_switch_positions(s_decision)

                action_ok = ae.execute_faint_replace(
                    party_position,
                    s_decision,
                    hold=self.input_hold,
                    gap=self.input_gap,
                    initial_wait=self.faint_replace_delay_seconds,
                    team_order=self._team_order,
                    available_positions=confirmed_positions,
                )
                if action_ok:
                    executed_switch_like_action = True
                    self._ignore_own_faint_until = time.time() + self.prompt_ignore_seconds

                    prefetched_state, faint_progressed = self._wait_for_forced_replace_progress(
                        timeout=self.faint_no_progress_timeout_seconds,
                        prev_active_name=prev_active_name,
                    )

                    if not faint_progressed:
                        s_next, recovered = self._execute_faint_recovery_with_retry(prev_active_name)
                        obs = self._obs_from_state(s_next)
                        reward = -self.recovery_penalty + self._compute_reward(self._prev_state or {}, s_next)
                        self._prev_state = s_next

                        if not recovered:
                            return obs, reward, False, True, {
                                "state": s_next,
                                "mode": mode,
                                "trace": [s_next],
                                "recovery_triggered": True,
                                "recovery_kind": "FAINT_TIMEOUT",
                                "recovery_recovered": False,
                                "recovery_failed": True,
                            }

                        done = self._is_done(s_next)
                        return obs, reward, done, False, {
                            "state": s_next,
                            "mode": mode,
                            "trace": [s_next],
                            "recovery_triggered": True,
                            "recovery_kind": "FAINT_TIMEOUT",
                            "recovery_recovered": True,
                        }

        # Handle the prompt after the opponent faints
        elif mode == "OPP_FAINT_PROMPT":
            confirmed_positions = self._get_dynamic_switch_positions(s_decision)

            action_ok = ae.execute_opp_faint_prompt(
                action,
                s_decision,
                hold=self.input_hold,
                gap=self.input_gap,
                initial_wait=self.input_delay_sec,
                team_order=self._team_order,
                available_positions=confirmed_positions,
            )
            if action_ok and action != 9:
                executed_switch_like_action = True
            if action_ok:
                self._ignore_switch_prompt_until = time.time() + self.prompt_ignore_seconds

        # Handle normal actions
        else:
            if action <= 3:
                fight_ok, _, fight_must_truncate = ae.execute_fight(
                    action,
                    s_decision,
                    hold=self.input_hold,
                    gap=0.20,
                    initial_wait=self.input_delay_sec,
                    recovery_attempts=3,
                )

                if fight_must_truncate:
                    s_next = self._read_state() or s_decision
                    obs = self._obs_from_state(s_next)
                    reward = -self.recovery_penalty + self._compute_reward(self._prev_state or {}, s_next)
                    done = self._is_done(s_next)
                    self._prev_state = s_next

                    return obs, reward, done, True, {
                        "state": s_next,
                        "mode": mode,
                        "trace": [s_next],
                        "recovery_triggered": True,
                        "recovery_kind": "FIGHT_MENU_STUCK",
                        "truncated_by_recovery_failure": True,
                    }

                action_ok = fight_ok
            else:
                party_position = action - 2   # action4->pos2, ..., action8->pos6

                confirmed_positions = self._get_dynamic_switch_positions(s_decision)

                action_ok = ae.execute_switch(
                    party_position,
                    s_decision,
                    hold=self.input_hold,
                    gap=self.input_gap,
                    initial_wait=self.input_delay_sec,
                    team_order=self._team_order,
                    available_positions=confirmed_positions,
                )
                if action_ok:
                    executed_switch_like_action = True

        # Penalize failed but valid-looking actions
        if not action_ok:
            time.sleep(0.10)
            s_next = self._wait_for_decision_or_end()
            obs = self._obs_from_state(s_next)
            reward = -0.02 + self._compute_reward(self._prev_state or {}, s_next)
            done = self._is_done(s_next)
            self._prev_state = s_next
            return obs, reward, done, False, {
                "state": s_next,
                "mask": mask,
                "mode": mode,
                "trace": [s_next],
                "action_failed": True,
            }

        # Wait for the battle to advance after the action
        time.sleep(0.10)

        s_first = prefetched_state
        if not s_first:
            s_first = self._wait_for_new_state(timeout=max(1.0, self.turn_timeout / 4.0))
        if not s_first:
            s_first = self._read_state()

        s_next, trace = self._follow_action_transitions(
            first_state=s_first,
            prev_active_name=prev_active_name,
            executed_switch_like_action=executed_switch_like_action,
            max_seconds=8.0,
        )

        obs = self._obs_from_state(s_next)
        reward = self._compute_reward(self._prev_state or {}, s_next)
        done = self._is_done(s_next)
        self._prev_state = s_next
        return obs, reward, done, False, {
            "state": s_next,
            "mask": mask,
            "mode": mode,
            "trace": trace,
        }