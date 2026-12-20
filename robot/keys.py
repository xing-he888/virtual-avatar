"""Map GLFW integer key codes to MuJoCo demo commands."""

_MAP = {
    265: "forward", 87: "forward",   # UP / W
    264: "back",    83: "back",      # DOWN / S
    263: "left",    65: "left",      # LEFT / A
    262: "right",   68: "right",     # RIGHT / D
    32: "stop",                      # SPACE
    82: "reset",                     # R
    80: "demo",                      # P
}


def command(key):
    """Return the command string for a GLFW key code, or None if unmapped."""
    return _MAP.get(key)
