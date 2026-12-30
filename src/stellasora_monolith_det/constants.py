"""UI element category definitions for Stella Sora Monolith detection."""

from enum import Enum, IntEnum

__all__ = ["ImageCategory", "ItemCategory"]


class ItemCategory(IntEnum):
    """Class IDs emitted by the Monolith UI detector model."""

    POTENTIAL_CARD = 0
    CORE_CARD = 1
    SHOP_ITEM = 2
    SHOP_ITEM_SOLD = 3
    EVENT_PANEL = 4
    EVENT_OPTION = 5
    REFRESH_BTN = 6
    COIN_HUD = 7


class ImageCategory(Enum):
    """High-level UI scene categories inferred from detected items."""

    UNKNOWN = ()
    SHOP = (ItemCategory.SHOP_ITEM, ItemCategory.SHOP_ITEM_SOLD)
    EVENT = (ItemCategory.EVENT_PANEL, ItemCategory.EVENT_OPTION)
    POTENTIAL_CHOICE = (ItemCategory.POTENTIAL_CARD,)
    CORE_POTENTIAL_CHOICE = (ItemCategory.CORE_CARD,)
