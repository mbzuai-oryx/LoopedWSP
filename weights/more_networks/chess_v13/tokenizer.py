def tokenize(text):
    """(byte, position) for every character, bytes as printable ASCII (byte - 32, clipped to 0..95)."""
    return [(min(max(ord(ch) - 32, 0), 95), i) for i, ch in enumerate(text)]
