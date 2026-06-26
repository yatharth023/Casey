"""Browser tool layer — each tool performs one isolated browser action."""

from tools.click import click_on_screen
from tools.click_element import click_element
from tools.double_click import double_click
from tools.navigate import navigate_to_url
from tools.open_browser import open_browser
from tools.press_key import press_key
from tools.screenshot import take_screenshot
from tools.scroll import scroll
from tools.send_keys import send_keys

__all__ = [
    "click_on_screen",
    "click_element",
    "double_click",
    "navigate_to_url",
    "open_browser",
    "press_key",
    "take_screenshot",
    "scroll",
    "send_keys",
]
