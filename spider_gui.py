"""Interactive Tk GUI for the four-suit Spider undo assistant.

Launch:  python3 spider_gui.py            (needs a Python built with Tk)
         python3 spider_gui.py --smoke    (open, load a sample deal, advise, exit)
"""

import argparse
import queue
import threading
import tkinter as tk
from copy import deepcopy
from dataclasses import replace
from tkinter import filedialog, messagebox, ttk

from spider_gui_core import (
    DEEP_NODES, DEEP_SECONDS, QUICK_NODES, QUICK_SECONDS, RANK_TEXT, SUIT_NAMES, SUIT_SYMBOLS, TOTAL_RUNS,
    Card, Game, Recommendation, SearchProgress, SetupError, describe,
)

# Distinct fill/ink per suit so Clubs and Spades cannot be mixed up.
SUIT_STYLE = (
    {"bg": "#d7f5d0", "fg": "#14702a"},  # Clubs    green
    {"bg": "#ffe2c2", "fg": "#c75b00"},  # Diamonds orange
    {"bg": "#cfe0ff", "fg": "#0b2f9e"},  # Spades   blue
    {"bg": "#ffd0d6", "fg": "#c4122f"},  # Hearts   red
)
SAMPLE_SETUP = """0 - AD10DKCAH7DAS8CKDJD3D
1 - QH8D8C5C2HJS2D6CAS9S
2 - 3S10H5H10H7S7C7C7D4S10D
3 - 4C10SJC6D5D3D10SQD8D3H
4 - 5H3C9HAH8HKH6H4SAD3C
5 - 6HJD6S4DQDKS9CQSQC5S"""
CARD_W, CARD_H, CARD_STEP, COL_GAP = 74, 54, 26, 10
HID_TOP, HID_STEP, HID_H = 28, 14, 13   # hidden-slot stack geometry
EXPOSED_TOP = HID_TOP + 5 * HID_STEP + 6
CLEAR = object()  # picker result meaning "forget the recorded card"


def rank_label(rank: int) -> str:
    return RANK_TEXT.get(rank, str(rank))


class SpiderApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Spider Solitaire Undo Assistant")
        self.game: Game | None = None
        self.recommendation = Recommendation()
        self.plan_lines: list[str] = []
        self._advice_id = 0
        self._results: queue.Queue = queue.Queue()
        self._cancel_event: threading.Event | None = None
        self.strict_var = tk.BooleanVar(value=False)
        # Replaceable in tests: both return without opening native windows.
        self.picker = self._default_picker
        self.confirm = lambda text: messagebox.askyesno("Confirm revealed card", text, parent=self.root)
        self.show_error = lambda title, text: messagebox.showerror(title, text, parent=self.root)
        self._build()
        self._poll_job = self.root.after(100, self._poll)
        self.root.bind("<Destroy>", self._cancel_poll, add="+")

    # ---- layout -------------------------------------------------------
    def _build(self):
        self.setup_frame = ttk.Frame(self.root, padding=8)
        ttk.Label(
            self.setup_frame,
            text="Paste the opening: rows 0 (visible cards) to 5 (last stock row), 10 cards each.\n"
                 "Example row:  0 - AD10DKCAH7DAS8CKDJD3D     (C D S H, A 2-10 J Q K)",
            justify="left",
        ).pack(anchor="w")
        self.setup_text = tk.Text(self.setup_frame, width=60, height=8, font=("monospace", 11))
        self.setup_text.pack(fill="both", expand=True, pady=4)
        buttons = ttk.Frame(self.setup_frame)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Start", command=self.start).pack(side="left")
        ttk.Button(buttons, text="Load sample", command=self.load_sample).pack(side="left", padx=4)
        ttk.Button(buttons, text="Load", command=self.load_game).pack(side="left")
        ttk.Checkbutton(
            buttons, text="Strict stock (no deal with an empty column)", variable=self.strict_var,
        ).pack(side="left", padx=8)
        self.setup_error = ttk.Label(self.setup_frame, foreground="#b00020", wraplength=520, justify="left")
        self.setup_error.pack(anchor="w", pady=4)

        self.play_frame = ttk.Frame(self.root, padding=6)
        width = 10 * (CARD_W + COL_GAP) + COL_GAP
        self.canvas = tk.Canvas(self.play_frame, width=width, height=560, bg="#1e5b3a", highlightthickness=0)
        self.canvas.grid(row=0, column=0, rowspan=2, sticky="nsew")
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self._picker_context = {"text": None, "allow_clear": False}
        side = ttk.Frame(self.play_frame, padding=(8, 0))
        side.grid(row=0, column=1, sticky="nsew")
        self.status_var = tk.StringVar()
        ttk.Label(side, textvariable=self.status_var, justify="left").pack(anchor="w")
        ttk.Label(side, text="Recommended move", font=("sans", 11, "bold")).pack(anchor="w", pady=(8, 0))
        self.advice_var = tk.StringVar()
        self.advice_label = ttk.Label(side, textvariable=self.advice_var, font=("monospace", 14, "bold"),
                                      foreground="#0b5", cursor="hand2", wraplength=300)
        self.advice_label.pack(anchor="w")
        self.advice_label.bind("<Button-1>", lambda _e: self.apply_recommended())
        self.note_var = tk.StringVar()
        ttk.Label(side, textvariable=self.note_var, wraplength=300, justify="left").pack(anchor="w")
        row = ttk.Frame(side)
        row.pack(fill="x", pady=6)
        self.apply_button = ttk.Button(row, text="Apply Move", command=self.apply_recommended)
        self.apply_button.pack(side="left")
        self.undo_button = ttk.Button(row, text="Undo", command=self.undo)
        self.undo_button.pack(side="left", padx=4)
        self.advise_button = ttk.Button(row, text="Re-advise", command=self.advise)
        self.advise_button.pack(side="left")
        search_buttons = ttk.Frame(side)
        search_buttons.pack(fill="x", pady=(0, 6))
        self.deep_button = ttk.Button(search_buttons, text="Deep Search", command=self.deep_search)
        self.deep_button.pack(side="left")
        self.unlimited_button = ttk.Button(search_buttons, text="Unlimited", command=self.unlimited_search)
        self.unlimited_button.pack(side="left", padx=4)
        self.stop_button = ttk.Button(search_buttons, text="Stop", command=self.stop_search, state="disabled")
        self.stop_button.pack(side="left")
        files = ttk.Frame(side)
        files.pack(fill="x", pady=(0, 6))
        ttk.Button(files, text="Save", command=self.save_game).pack(side="left")
        ttk.Button(files, text="Load", command=self.load_game).pack(side="left", padx=4)
        ttk.Button(files, text="New setup", command=self.new_setup).pack(side="left")
        ttk.Label(side, text="Planned moveset (double-click applies the first)").pack(anchor="w")
        self.plan_list = tk.Listbox(side, height=6, width=38, font=("monospace", 10), exportselection=False)
        self.plan_list.pack(fill="x")
        self.plan_list.bind("<Double-Button-1>", lambda _e: self.apply_recommended())
        ttk.Label(side, text="All legal moves (double-click to play)").pack(anchor="w", pady=(8, 0))
        self.legal_list = tk.Listbox(side, height=12, width=38, font=("monospace", 10), exportselection=False)
        self.legal_list.pack(fill="both", expand=True)
        self.legal_list.bind("<Double-Button-1>", lambda _e: self.apply_selected_legal())
        self.legal_actions: list = []
        self.play_frame.columnconfigure(0, weight=1)
        self.play_frame.rowconfigure(0, weight=1)
        self.setup_frame.pack(fill="both", expand=True)

    # ---- setup --------------------------------------------------------
    def load_sample(self):
        self.setup_text.delete("1.0", "end")
        self.setup_text.insert("1.0", SAMPLE_SETUP)

    def start(self, text: str | None = None):
        text = self.setup_text.get("1.0", "end") if text is None else text
        try:
            game = Game.from_setup(text, strict_stock=self.strict_var.get())
        except SetupError as error:
            self.setup_error.config(text=str(error))
            return False
        self.setup_error.config(text="")
        self._show_game(game)
        return True

    def _show_game(self, game: Game):
        self._invalidate_advice()
        self.game = game
        self.recommendation = Recommendation()
        self.strict_var.set(game.strict_stock)
        self.setup_frame.pack_forget()
        self.play_frame.pack(fill="both", expand=True)
        self.redraw()
        while game.pending:
            if not self.ask_reveal(game.pending[0]):
                game.undo()
                break
        self.advise()

    def save_game(self):
        if self.game is None:
            return False
        path = filedialog.asksaveasfilename(
            parent=self.root, defaultextension=".json", filetypes=[("Spider save", "*.json")],
        )
        if not path:
            return False
        try:
            self.game.save(path)
        except OSError as error:
            self.show_error("Cannot save game", str(error))
            return False
        return True

    def load_game(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("Spider save", "*.json")])
        if not path:
            return False
        try:
            game = Game.load(path)
        except (OSError, ValueError) as error:
            self.show_error("Cannot load game", str(error))
            return False
        self._show_game(game)
        return True

    def new_setup(self):
        self._invalidate_advice()
        self.game = None
        self.play_frame.pack_forget()
        self.setup_frame.pack(fill="both", expand=True)

    # ---- drawing ------------------------------------------------------
    def redraw(self):
        game, canvas = self.game, self.canvas
        canvas.delete("all")
        first = self.recommendation.first
        src = tgt = length = None
        if first is not None and first.kind == "move" and not game.pending:
            src, tgt, length = first.source, first.target, first.length
        for column in range(10):
            x = COL_GAP + column * (CARD_W + COL_GAP)
            highlight = "#ffd400" if column == src else "#00e5ff" if column == tgt else None
            if highlight:
                canvas.create_rectangle(x - 5, 2, x + CARD_W + 5, 556, outline=highlight, width=3)
            canvas.create_text(x + CARD_W // 2, 14, text=f"Column {column + 1}", fill="white", font=("sans", 10, "bold"))
            hidden = game.hidden_count(column)
            for idx in range(hidden):
                self._draw_hidden(x, HID_TOP + idx * HID_STEP, game.covered_card(column, idx))
            cards = game.exposed(column)
            y = EXPOSED_TOP
            if not cards:
                canvas.create_rectangle(x, y, x + CARD_W, y + CARD_H, outline="#9fb3c8", dash=(3, 3))
                canvas.create_text(x + CARD_W // 2, y + CARD_H // 2, text="empty", fill="#9fb3c8")
            for index, card in enumerate(cards):
                moving = length is not None and column == src and index >= len(cards) - length
                self._draw_card(x, y, card, moving)
                y += CARD_STEP
        canvas.update_idletasks()
        self._show_status()
        self.undo_button.state(["!disabled"] if game.can_undo() else ["disabled"])
        self.legal_list.delete(0, "end")
        self.legal_actions = []
        for action, _ in game.legal():
            self.legal_actions.append(action)
            self.legal_list.insert("end", describe(game.position, action))

    def _show_status(self, progress: SearchProgress | None = None):
        game = self.game
        status = (
            f"Stock rows remaining: {game.stocks_remaining}\n"
            f"Completed runs: {game.completed_runs} / {TOTAL_RUNS}\n"
            f"Hidden cards: {game.hidden_total}   Moves to undo: {len(game.history)}"
        )
        if progress is not None:
            status += (f"\nSearching... {progress.expanded:,} nodes · "
                       f"max runs: {progress.max_runs} · {progress.elapsed:.1f}s")
        self.status_var.set(status)

    def _draw_hidden(self, x, y, known: Card | None):
        if known is None:
            self.canvas.create_rectangle(x, y, x + CARD_W, y + HID_H, fill="#34495e", outline="#9fb3c8")
            return
        style = SUIT_STYLE[known.suit]
        # Peeked: still a blue card back, with the recorded value on a light plate in its suit colour.
        self.canvas.create_rectangle(x, y, x + CARD_W, y + HID_H, fill="#34495e", outline="#9fb3c8")
        cx, cy = x + CARD_W // 2, y + HID_H // 2
        self.canvas.create_rectangle(cx - 17, y + 1, cx + 17, y + HID_H - 1, fill="#f4f8ff", outline="")
        self.canvas.create_text(cx, cy, fill=style["fg"], font=("sans", 8, "bold"),
                                text=f"{rank_label(known.rank)}{SUIT_SYMBOLS[known.suit]}")

    def hidden_slot_at(self, px, py):
        """(column, index) of the hidden slot under a canvas point, or None."""
        if self.game is None:
            return None
        column, rem = divmod(px - COL_GAP, CARD_W + COL_GAP)
        if not 0 <= column < 10 or rem > CARD_W:
            return None
        index, rem = divmod(py - HID_TOP, HID_STEP)
        if py < HID_TOP or rem >= HID_H or index >= self.game.hidden_count(column):
            return None
        return column, index

    def _on_canvas_click(self, event):
        slot = self.hidden_slot_at(event.x, event.y)
        if slot is not None:
            self.annotate_hidden(*slot)

    def annotate_hidden(self, column: int, index: int) -> bool:
        """Record, update or clear the known value of a hidden slot. False if nothing changed."""
        game = self.game
        if game is None or not 0 <= index < game.hidden_count(column):
            return False
        existing = game.covered_card(column, index)
        self._picker_context = {
            "text": f"Hidden card {index + 1} in column {column + 1}. Which card is it?",
            "allow_clear": existing is not None,
        }
        try:
            while True:
                card = self.picker(column)
                if card is None:
                    return False
                if card is CLEAR:
                    game.set_covered_card(column, index, None)
                    break
                if not self.confirm(f"Confirm hidden card: {card.text()} ({SUIT_NAMES[card.suit]}) "
                                    f"at slot {index + 1} of column {column + 1}?"):
                    continue
                try:
                    game.set_covered_card(column, index, card)
                except ValueError as error:
                    self.show_error("Impossible card", str(error))
                    continue
                break
        finally:
            self._picker_context = {"text": None, "allow_clear": False}
        self.redraw()
        self.advise()
        return True

    def _draw_card(self, x, y, card: Card, moving: bool):
        style = SUIT_STYLE[card.suit]
        self.canvas.create_rectangle(
            x, y, x + CARD_W, y + CARD_H, fill=style["bg"], outline="#ffd400" if moving else style["fg"],
            width=4 if moving else 2,
        )
        self.canvas.create_text(
            x + 8, y + 12, anchor="w", fill=style["fg"], font=("sans", 12, "bold"),
            text=f"{rank_label(card.rank)}{SUIT_SYMBOLS[card.suit]}",
        )
        self.canvas.create_text(
            x + CARD_W - 6, y + 12, anchor="e", fill=style["fg"], font=("sans", 8), text=SUIT_NAMES[card.suit][:3],
        )

    # ---- advice -------------------------------------------------------
    def deep_search(self):
        self.advise(deep=True)

    def unlimited_search(self):
        self.advise(unlimited=True)

    def stop_search(self):
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.stop_button.state(["disabled"])
            self.advice_var.set("Stopping...")

    def _invalidate_advice(self):
        if self._cancel_event is not None:
            self._cancel_event.set()
            self._cancel_event = None
        self._advice_id += 1

    def advise(self, sync: bool = False, *, deep: bool = False, unlimited: bool = False):
        game = self.game
        if game is None:
            return
        self._invalidate_advice()
        ticket = self._advice_id
        cancel_event = self._cancel_event = threading.Event()
        extended = deep or unlimited
        self.recommendation = Recommendation()
        self.advice_var.set("Searching..." if extended else "Thinking...")
        self.note_var.set("")
        self.plan_list.delete(0, "end")
        self.plan_lines = []
        self.apply_button.state(["disabled"])
        self.advise_button.state(["disabled"])
        can_start_extended = not extended and not game.pending and not game.won
        self.deep_button.state(["!disabled"] if can_start_extended else ["disabled"])
        self.unlimited_button.state(["!disabled"] if can_start_extended else ["disabled"])
        self.stop_button.state(["disabled"] if sync else ["!disabled"])
        self.redraw()
        self._show_status(SearchProgress(0, game.completed_runs, 0))
        # The search owns its ledger while Tk can edit or replace the live board.
        snapshot = Game(game.position, deepcopy(game.ledger), game.strict_stock, pending=list(game.pending))
        results = self._results
        node_cap = None if unlimited else (DEEP_NODES if deep else QUICK_NODES)
        seconds = None if unlimited else (DEEP_SECONDS if deep else QUICK_SECONDS)

        def report_progress(progress):
            results.put((ticket, progress))

        def search():
            return snapshot.recommend(
                node_cap, seconds, cancel_event=cancel_event,
                progress_callback=None if sync else report_progress, stop_at_reveal=not extended,
            )

        if sync:
            self._finish_advice(ticket, search())
            return

        def work():
            try:
                result = search()
            except Exception as error:
                result = Recommendation(note=f"Search failed: {error}")
            results.put((ticket, result))

        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                ticket, result = self._results.get_nowait()
                if isinstance(result, SearchProgress):
                    if ticket == self._advice_id and self.game is not None:
                        self._show_status(result)
                else:
                    self._finish_advice(ticket, result)
        except queue.Empty:
            pass
        self._poll_job = self.root.after(100, self._poll)

    def _cancel_poll(self, event):
        if event.widget is self.root:
            self._invalidate_advice()
            self.root.after_cancel(self._poll_job)

    def _finish_advice(self, ticket, result: Recommendation):
        if ticket != self._advice_id or self.game is None:
            return
        game = self.game
        self._cancel_event = None
        self.stop_button.state(["disabled"])
        self.advise_button.state(["!disabled"])
        search_state = ["!disabled"] if not game.pending and not game.won else ["disabled"]
        self.deep_button.state(search_state)
        self.unlimited_button.state(search_state)
        self.recommendation = result
        self.plan_list.delete(0, "end")
        self.plan_lines = game.plan_descriptions(result.plan) if result.plan else []
        for number, line in enumerate(self.plan_lines, 1):
            self.plan_list.insert("end", f"{number}. {line}")
        if result.first is not None:
            self.advice_var.set(self.plan_lines[0])
            self.apply_button.state(["!disabled"])
        else:
            self.apply_button.state(["disabled"])
            self.advice_var.set({"won": "Game won!", "deadlock": "Deadlock - press Undo"}.get(result.status, "-"))
        self.note_var.set(result.note)
        self.redraw()

    # ---- actions ------------------------------------------------------
    def apply_recommended(self):
        if self.game and self.recommendation.first is not None:
            self.play(self.recommendation.first)

    def apply_selected_legal(self):
        selection = self.legal_list.curselection()
        if self.game and selection:
            self.play(self.legal_actions[selection[0]])

    def play(self, action):
        game = self.game
        if game is None:
            return
        recommendation = self.recommendation
        try:
            pending = game.apply(action)
        except ValueError as error:
            self.show_error("Cannot move", str(error))
            return
        self._invalidate_advice()
        while game.pending:
            if not self.ask_reveal(game.pending[0]):
                game.undo()  # cancelled: roll the move back
                self.advise()
                return
        remaining = recommendation.plan[1:] if action == recommendation.first and not pending else ()
        if remaining:
            note = (f"{len(remaining)} steps remaining in the best line found."
                    if recommendation.status == "limit" else game.plan_note(remaining))
            result = replace(recommendation, plan=remaining, note=note)
            self._finish_advice(self._advice_id, result)
        elif game.won:
            self._finish_advice(self._advice_id, Recommendation(status="won", note="All eight runs completed."))
        else:
            self.advise()

    def ask_reveal(self, column: int) -> bool:
        """Pick then confirm the card revealed in a column. False if cancelled."""
        while True:
            card = self.picker(column)
            if card is None:
                return False
            if not self.confirm(f"Confirm revealed card: {card.text()} ({SUIT_NAMES[card.suit]}) in column {column + 1}?"):
                continue
            try:
                self.game.reveal_card(column, card)
            except ValueError as error:
                self.show_error("Impossible card", str(error))
                continue
            return True

    def undo(self):
        if self.game and self.game.can_undo():
            self.game.undo()
            self.advise()

    # ---- card picker --------------------------------------------------
    def _default_picker(self, column: int):
        dialog = tk.Toplevel(self.root)
        context = self._picker_context
        dialog.title(f"Card in column {column + 1}")
        dialog.transient(self.root)
        chosen = {"rank": None, "suit": None, "result": None}
        label = tk.StringVar(value="Pick rank and suit")
        ttk.Label(dialog, text=context["text"] or f"Column {column + 1} flipped a hidden card. Which card is it?",
                  padding=6).pack()
        ranks = ttk.Frame(dialog, padding=4)
        ranks.pack()
        suits = ttk.Frame(dialog, padding=4)
        suits.pack()

        def refresh():
            card = None
            if chosen["rank"] and chosen["suit"] is not None:
                card = Card(chosen["rank"], chosen["suit"])
                label.set(f"Selected: {card.text()} ({SUIT_NAMES[card.suit]})")
                ok.state(["!disabled"])

        def pick_rank(rank):
            chosen["rank"] = rank
            refresh()

        def pick_suit(suit):
            chosen["suit"] = suit
            refresh()

        for rank in range(1, 14):
            tk.Button(ranks, text=rank_label(rank), width=3, command=lambda r=rank: pick_rank(r)).grid(
                row=rank // 8, column=rank % 8)
        for suit in range(4):
            style = SUIT_STYLE[suit]
            tk.Button(suits, text=f"{SUIT_SYMBOLS[suit]} {SUIT_NAMES[suit]}", bg=style["bg"], fg=style["fg"],
                      font=("sans", 11, "bold"), command=lambda s=suit: pick_suit(s)).pack(side="left", padx=3)
        ttk.Label(dialog, textvariable=label, padding=4).pack()
        buttons = ttk.Frame(dialog, padding=4)
        buttons.pack()

        def done():
            chosen["result"] = Card(chosen["rank"], chosen["suit"])
            dialog.destroy()

        ok = ttk.Button(buttons, text="Next: confirm", command=done)
        ok.state(["disabled"])
        ok.pack(side="left")
        ttk.Button(buttons, text="Cancel" if context["text"] else "Cancel move",
                   command=dialog.destroy).pack(side="left", padx=4)
        if context["allow_clear"]:
            def clear():
                chosen["result"] = CLEAR
                dialog.destroy()
            ttk.Button(buttons, text="Clear known card", command=clear).pack(side="left")
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.update_idletasks()
        dialog.wait_visibility()
        dialog.grab_set()
        self.root.wait_window(dialog)
        return chosen["result"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="open the window, load a sample, advise, then exit")
    args = parser.parse_args(argv)
    root = tk.Tk()
    app = SpiderApp(root)
    if args.smoke:
        app.load_sample()
        assert app.start(), "sample setup failed to load"
        app.advise(sync=True)
        root.update()
        print("GUI smoke OK:", app.advice_var.get())
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
