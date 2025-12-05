# game41_logic.py
"""
Game logic untuk permainan '41' sesuai PDF (mode A: mengikuti aturan PDF apa adanya).

Fitur:
- Membuat dan mengacak deck 52 kartu (rank_suit)
- Deal 4 kartu ke player dan bot
- Turn system: 'player' atau 'bot'
- Draw dari deck atau dari discard top
- Discard (memindahkan discard_top ke last_discard, menaruh kartu baru ke discard_top)
- Bot sederhana: ambil dari discard jika nilai >= nilai kartu terkecil di tangan, else draw from deck;
  buang kartu bernilai terendah
- Cek pemenang: jika nilai == 41 -> menang langsung; jika deck habis -> total tertinggi menang
- API yang mudah dihubungkan ke UI
"""

import random

RANKS = ["A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"]
SUITS = ["Spade", "Heart", "Diamond", "Club"]

CARD_VALUE = {
    "A": 11,
    "K": 10,
    "Q": 10,
    "J": 10,
    "10": 10,
    "9": 9,
    "8": 8,
    "7": 7,
    "6": 6,
    "5": 5,
    "4": 4,
    "3": 3,
    "2": 2
}


def make_label(rank, suit):
    return f"{rank}_{suit}"


def get_rank(label):
    return label.split("_")[0]


def value_of(label):
    return CARD_VALUE.get(get_rank(label), 0)


class Game41:
    def __init__(self, shuffle_seed=None):
        self.shuffle_seed = shuffle_seed
        self.reset()

    # -------------------------
    # (Re)initialize state
    # -------------------------
    def reset(self):
        # create & shuffle deck
        self.deck = [make_label(r, s) for r in RANKS for s in SUITS]
        if self.shuffle_seed is not None:
            rnd = random.Random(self.shuffle_seed)
            rnd.shuffle(self.deck)
        else:
            random.shuffle(self.deck)

        # hands & discard
        self.player_cards = []
        self.bot_cards = []
        self.discard_top = None   # current top of discard pile
        self.last_discard = None
        self.turn = "player"      # player starts by default (PDF: player first)
        self.game_over = False
        self.winner = None

    # -------------------------
    # Deal initial cards (4 each)
    # -------------------------
    def deal_initial(self):
        if len(self.deck) < 8:
            raise RuntimeError("Not enough cards to deal initial hands.")
        self.player_cards = [self.deck.pop() for _ in range(4)]
        self.bot_cards = [self.deck.pop() for _ in range(4)]
        # set initial discard_top by drawing one card from deck
        if self.deck:
            self.discard_top = self.deck.pop()
        else:
            self.discard_top = None
        self.game_over = False
        self.winner = None
        self.turn = "player"

    # -------------------------
    # Helpers
    # -------------------------
    def hand_score(self, hand):
        return sum(value_of(c) for c in hand)

    def is_game_over(self):
        return self.game_over

    # -------------------------
    # Draw operations
    # Return drawn label or None
    # -------------------------
    def draw_from_deck(self):
        if not self.deck:
            return None
        return self.deck.pop()

    def draw_from_discard(self):
        # player/bot can draw the top discard (we don't recycle it automatically)
        if self.discard_top is None:
            return None
        top = self.discard_top
        # after drawing top, discard_top becomes None (will be set when someone discards)
        self.discard_top = None
        return top

    # -------------------------
    # Player actions (UI should call these)
    # Each action returns a dict with results for UI to update
    # -------------------------
    def player_draw_deck(self):
        if self.turn != "player" or self.game_over:
            return {"ok": False, "reason": "not player turn or game over"}
        card = self.draw_from_deck()
        if card is None:
            # deck empty -> check end condition
            self._check_deck_empty_end()
            return {"ok": False, "reason": "deck empty"}
        self.player_cards.append(card)
        return {"ok": True, "card": card}

    def player_draw_discard(self):
        if self.turn != "player" or self.game_over:
            return {"ok": False, "reason": "not player turn or game over"}
        card = self.draw_from_discard()
        if card is None:
            return {"ok": False, "reason": "no discard available"}
        self.player_cards.append(card)
        return {"ok": True, "card": card}

    def player_discard(self, label):
        """
        Player must have drawn before discarding (that check is on UI side).
        Removes label from player's hand and places it on discard top.
        Then finalize turn: check win -> switch to bot if not game over.
        """
        if label not in self.player_cards:
            return {"ok": False, "reason": "player does not have that card"}
        # move current discard_top to last_discard
        self.last_discard = self.discard_top
        # set new discard top
        self.player_cards.remove(label)
        self.discard_top = label

        # check win
        if self.hand_score(self.player_cards) == 41:
            self.game_over = True
            self.winner = "player"
            return {"ok": True, "game_over": True, "winner": "player"}

        # if deck empty after player's actions, check end condition
        self._check_deck_empty_end()

        # switch turn to bot if not game over
        if not self.game_over:
            self.turn = "bot"
        return {"ok": True, "game_over": self.game_over}

    # -------------------------
    # Bot behavior
    # Simplified AI:
    # - If there's a discard_top and its value > smallest card in bot hand => pick discard
    # - Else draw from deck
    # - Then discard the smallest-value card from bot hand
    # Returns an object summary for UI
    # -------------------------
    def bot_take_turn(self):
        if self.turn != "bot" or self.game_over:
            return {"ok": False, "reason": "not bot turn or game over"}

        action = {"draw_from": None, "drawn_card": None, "discarded": None, "game_over": False}

        # decide draw
        best_choice = None
        min_hand_val = min((value_of(c) for c in self.bot_cards), default=999)
        if self.discard_top is not None and value_of(self.discard_top) > min_hand_val:
            # take discard
            card = self.draw_from_discard()
            action["draw_from"] = "discard"
            action["drawn_card"] = card
            if card:
                self.bot_cards.append(card)
        else:
            # draw from deck
            card = self.draw_from_deck()
            action["draw_from"] = "deck"
            action["drawn_card"] = card
            if card:
                self.bot_cards.append(card)
            else:
                # deck empty -> handle end condition
                self._check_deck_empty_end()
                action["ok"] = False
                if self.game_over:
                    action["game_over"] = True
                return action

        # now discard the lowest-value card (if multiple, discard first)
        if self.bot_cards:
            min_card = min(self.bot_cards, key=value_of)
            self.last_discard = self.discard_top
            self.bot_cards.remove(min_card)
            self.discard_top = min_card
            action["discarded"] = min_card

        # check win
        if self.hand_score(self.bot_cards) == 41:
            self.game_over = True
            self.winner = "bot"
            action["game_over"] = True
            action["winner"] = "bot"

        # switch turn back to player if not game over
        if not self.game_over:
            self.turn = "player"

        return action

    # -------------------------
    # End of deck handling
    # -------------------------
    def _check_deck_empty_end(self):
        if self.deck:
            return
        # when deck empty, decide winner by highest total
        p_score = self.hand_score(self.player_cards)
        b_score = self.hand_score(self.bot_cards)
        if p_score > b_score:
            self.winner = "player"
        elif b_score > p_score:
            self.winner = "bot"
        else:
            self.winner = "draw"
        self.game_over = True

    # -------------------------
    # Utility getters for UI
    # -------------------------
    def get_player_hand(self):
        return list(self.player_cards)

    def get_bot_hand(self):
        return list(self.bot_cards)

    def get_discard_top(self):
        return self.discard_top

    def get_last_discard(self):
        return self.last_discard

    def get_deck_count(self):
        return len(self.deck)

    def get_turn(self):
        return self.turn

    def get_winner(self):
        return self.winner

    # -------------------------
    # Convenience: start new round (reset + deal)
    # -------------------------
    def start_new_round(self):
        self.reset()
        self.deal_initial()
        return {
            "player_hand": self.get_player_hand(),
            "bot_hand": self.get_bot_hand(),
            "discard_top": self.get_discard_top(),
            "deck_count": self.get_deck_count(),
            "turn": self.get_turn()
        }
