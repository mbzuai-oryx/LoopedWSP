def tokenize(text):
    """(byte, position) for every character, bytes as printable ASCII (byte - 32, clipped to 0..95). The prompt is the
    71 position characters and the history (three moves of 4 characters, oldest first), padded with "-" to 83."""
    text = text[:83].ljust(83, "-")
    return [(min(max(ord(ch) - 32, 0), 95), i) for i, ch in enumerate(text)]
