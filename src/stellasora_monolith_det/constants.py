"""UI element category definitions for Stella Sora Monolith detection."""

from enum import IntEnum

__all__ = ["Category"]


class Category(IntEnum):
    """Class IDs emitted by the Monolith UI detector model."""

    POTENTIAL_CARD = 0
    CORE_CARD = 1
    SHOP_ITEM = 2
    SHOP_ITEM_SOLD = 3
    EVENT_PANEL = 4
    EVENT_OPTION = 5
    REFRESH_BTN = 6
    COIN_HUD = 7
